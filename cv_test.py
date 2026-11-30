"""Evaluate saved CV checkpoints on the reserved test split without refitting."""

from pathlib import Path
from tempfile import TemporaryDirectory

import keras
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
from mlflow.entities import Metric, RunTag
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix


TEST_LABELS = [1, 2, 0]
TEST_LABEL_NAMES = ["Present", "Unknown", "Absent"]


def plot_test_confusion_matrix(ax, matrix, config, fold, wa):
    ConfusionMatrixDisplay(matrix.T, display_labels=TEST_LABEL_NAMES).plot(ax=ax, colorbar=False)
    ax.set(title=f"{config}, fold {fold}\nReserved test: WA {wa:.4f}",
           xlabel="True label", ylabel="Predicted label")


def publish_fold_results(client, evaluation_run_id, class_weights):
    """Publish each finished test evaluation's score and matrix on its source fold."""
    evaluation = client.get_run(evaluation_run_id)
    if (evaluation.info.status != "FINISHED"
            or evaluation.data.tags.get("model_stage") != "cv_checkpoint_test"):
        raise ValueError("Expected a finished test evaluation run.")
    rows = pd.read_csv(client.download_artifacts(evaluation_run_id, "cv_checkpoint_test_results.csv"))
    n_patients = int(evaluation.data.params["n_test_patients"])
    with TemporaryDirectory() as directory:
        image = Path(directory) / "test_confusion_matrix.png"
        for row in rows.itertuples(index=False):
            artifact = f"predictions/{row.configuration}/fold_{row.fold}.csv"
            patients = pd.read_csv(client.download_artifacts(evaluation_run_id, artifact))
            if (len(patients) != n_patients or patients["patient_id"].nunique() != n_patients
                    or not patients[["true", "predicted"]].isin(TEST_LABELS).all().all()):
                raise ValueError(f"Invalid test predictions in {evaluation_run_id}/{artifact}.")
            correct = patients["true"].eq(patients["predicted"])
            wa = float(np.average(correct, weights=patients["true"].map(class_weights)))
            if not np.isclose(wa, row.test_patient_wa, rtol=0, atol=1e-12):
                raise ValueError(f"Test weighted accuracy does not match {evaluation_run_id}/{artifact}.")

            matrix = confusion_matrix(patients["true"], patients["predicted"], labels=TEST_LABELS)
            fig, ax = plt.subplots(figsize=(4.5, 4), layout="constrained")
            try:
                plot_test_confusion_matrix(ax, matrix, row.configuration, row.fold, wa)
                fig.savefig(image, dpi=180)
                client.log_artifact(row.source_fold_run_id, str(image))
            finally:
                plt.close(fig)

            source = client.get_run(row.source_fold_run_id)
            if (source.data.tags.get("test_evaluation_run_id") != evaluation_run_id
                    or source.data.metrics.get("test_patient_wa") != wa):
                client.log_batch(
                    row.source_fold_run_id,
                    metrics=[Metric("test_patient_wa", wa, evaluation.info.end_time, 0)],
                    tags=[RunTag("test_evaluation_run_id", evaluation_run_id)],
                )


def verify_test_split(train, test):
    assert test["Patient ID"].nunique() == 189
    assert set(test["fold"]) == {-1}
    assert set(train["Patient ID"]).isdisjoint(test["Patient ID"])
    person_columns = ["Patient ID", "Additional ID"]
    assert set(train[person_columns].min(axis=1)).isdisjoint(
        test[person_columns].min(axis=1)
    )

def checkpoints(client, configs, train_meta):
    rows = []
    for config, (parent_id, _) in configs.items():
        parent = client.get_run(parent_id)
        folds = client.search_runs(
            [parent.info.experiment_id],
            filter_string=f"tags.mlflow.parentRunId = '{parent_id}'",
        )
        if parent.info.status != "FINISHED" or sorted(
            run.info.run_name for run in folds
        ) != [f"fold_{n}" for n in range(1, 6)]:
            raise ValueError(f"Expected a completed five-fold CV run for {config}.")
        for run in sorted(folds, key=lambda fold: fold.info.run_name):
            run_id = run.info.run_id
            fold = int(run.info.run_name.split("_")[-1])
            history = client.get_metric_history(run_id, "val_patient_wa")
            if run.info.status != "FINISHED" or not history:
                raise ValueError(f"Missing completed validation history for {run_id}.")
            best = min(history, key=lambda point: (-point.value, point.step))
            saved = pd.read_csv(client.download_artifacts(run_id, "patient_predictions.csv"))
            expected = train_meta.loc[train_meta["fold"].eq(fold - 1), "Patient ID"]
            if saved["patient_id"].duplicated().any() or set(saved["patient_id"]) != set(expected):
                raise ValueError(f"Validation patients do not match fold {fold} in {run_id}.")
            models = [client.get_logged_model(output.model_id) for output in run.outputs.model_outputs]
            names = ["recording_model", "patient_model"] if config == "hierarchical" else ["model"]
            if sorted(model.name for model in models) != sorted(names):
                raise ValueError(f"Unexpected saved models for {run_id}.")
            uris = {model.name: f"models:/{model.model_id}" for model in models}
            rows.append({
                "configuration": config, "fold": fold, "source_cv_run_id": parent_id,
                "source_fold_run_id": run_id, "best_epoch": best.step + 1,
                "val_patient_wa": best.value, "model_uri": uris[names[0]],
                "patient_model_uri": uris.get("patient_model"),
            })
    return pd.DataFrame(rows)

def evaluate_checkpoints(name, table, configs, truth, class_weights, predict):
    """Predict with each checkpoint and write results to a separate MLflow run."""
    if mlflow.active_run() is not None:
        raise RuntimeError("Finish the active MLflow run before evaluating checkpoints.")
    client = mlflow.MlflowClient()
    truth = truth.sort_index()
    baselines = {}
    for config, (_, final_id) in configs.items():
        final = client.get_run(final_id)
        saved = pd.read_csv(
            client.download_artifacts(final_id, "test_patient_predictions.csv")
        ).set_index("patient_id").sort_index()
        if final.info.status != "FINISHED" or not saved["true"].equals(truth):
            raise ValueError(f"Final comparison for {config} does not use the same test labels.")
        baselines[config] = final.data.metrics["test_patient_wa"]

    fig, axes = plt.subplots(len(configs), 5, figsize=(17, 7), squeeze=False)
    rows = []
    try:
        with mlflow.start_run(run_name=name, tags={"model_stage": "cv_checkpoint_test"}) as run:
            mlflow.log_param("n_test_patients", len(truth))
            mlflow.log_param("test_augmentation", "none")
            for ax, entry in zip(axes.flat, table.to_dict("records"), strict=True):
                config, fold = entry["configuration"], entry["fold"]
                keras.backend.clear_session()
                patients = predict(entry).sort_index()
                if not patients["true"].equals(truth) or not patients["predicted"].isin(class_weights).all():
                    raise ValueError(f"Invalid test predictions for {config}, fold {fold}.")
                cm = confusion_matrix(patients["true"], patients["predicted"], labels=TEST_LABELS)
                wa = float(np.average(patients["true"].eq(patients["predicted"]), weights=truth.map(class_weights)))
                metrics = {
                    "test_patient_wa": wa,
                    "test_present_recall": float(cm[0, 0] / cm[0].sum()),
                    "test_unknown_recall": float(cm[1, 1] / cm[1].sum()),
                }
                rows.append({
                    **entry, **metrics, "final_test_patient_wa": baselines[config],
                    "final_run_id": configs[config][1],
                })
                mlflow.log_metrics({f"{config}/fold_{fold}/{key}": value for key, value in metrics.items()})
                mlflow.log_text(
                    patients.to_csv(index_label="patient_id"),
                    f"predictions/{config}/fold_{fold}.csv",
                )
                plot_test_confusion_matrix(ax, cm, config, fold, wa)
                print(f"{config}, fold {fold}: test WA = {wa:.4f}")
            results = pd.DataFrame(rows)
            fig.tight_layout()
            mlflow.log_text(results.to_csv(index=False), "cv_checkpoint_test_results.csv")
            mlflow.log_figure(fig, "test_confusion_matrices.png")
        publish_fold_results(client, run.info.run_id, class_weights)
        return results, fig, run.info.run_id
    except BaseException:
        plt.close(fig)
        raise
