# Shared evaluation code for the three murmur notebooks (log-Mel BiLSTM, envelope BiLSTM, CNN).

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

ABSENT, PRESENT, UNKNOWN = 0, 1, 2
PROB_COLS = ["p_absent", "p_present", "p_unknown"]
AGGREGATION_RULES = ("paper", "any_window")

# Challenge weights: Present 5, Unknown 3, Absent 1.
_CHALLENGE_ORDER = [PRESENT, UNKNOWN, ABSENT]
_CHALLENGE_WEIGHTS = np.array([5.0, 3.0, 1.0])


def fold_table_from_meta(meta):
    """One row per trainval patient: ['Patient ID', 'fold']. Checks that a patient never has two folds."""
    table = meta[["Patient ID", "fold"]].drop_duplicates().sort_values("Patient ID").reset_index(drop=True)
    if table["Patient ID"].duplicated().any():
        raise ValueError("A patient appears in more than one fold.")
    if set(table["fold"]) != set(range(5)):
        raise ValueError(f"Expected folds 0-4, found {sorted(set(table['fold']))}")
    table["Patient ID"] = table["Patient ID"].astype(int)
    table["fold"] = table["fold"].astype(int)
    return table

def load_fold_table(option, n_mels, root="data/processed/cnn_2d"):
    """Read the folds saved by the preprocessing notebook (the file the CNN and the log-Mel BiLSTM use)."""
    meta = pd.read_csv(Path(root) / option / f"mel_{n_mels}" / "meta_trainval_2d.csv")
    return fold_table_from_meta(meta), meta

# Aggregation
def aggregate_patients(probs, patient_ids, recording_ids, patient_labels, rule="paper"):
    """Window/segment probabilities -> one prediction per patient.

    rule="paper":      mean of the probabilities within each recording, then the recording with the highest
                       Present probability represents the patient; prediction = argmax of its probabilities.
    rule="any_window": a patient is Present if any window is classified Present, else Unknown if any window
                       is classified Unknown, else Absent (the rule the CNN notebook used before).
                       p_* columns are then the fraction of windows assigned to each class.

    patient_labels must hold the PATIENT's label for every window (not the recording/channel label).
    Returns a DataFrame indexed by 'patient' with p_absent, p_present, p_unknown, best_recording, pred, true.
    """
    if rule not in AGGREGATION_RULES:
        raise ValueError(f"rule must be one of {AGGREGATION_RULES}")
    probs = np.asarray(probs, dtype=float)
    if probs.ndim != 2 or probs.shape[1] != 3:
        raise ValueError(f"probs must have shape (n, 3), got {probs.shape}")

    seg = pd.DataFrame(probs, columns=PROB_COLS)
    seg["patient"] = np.asarray(patient_ids).astype(int)
    seg["recording"] = np.asarray(recording_ids)
    seg["true"] = np.asarray(patient_labels).astype(int)
    if len(seg) == 0:
        raise ValueError("No windows to aggregate.")
    if seg.groupby("patient")["true"].nunique().max() != 1:
        raise ValueError("A patient has more than one label; pass the patient label, not the channel label.")
    true = seg.groupby("patient")["true"].first()

    if rule == "paper":
        rec = seg.groupby(["patient", "recording"])[PROB_COLS].mean()
        best = rec.loc[rec.groupby(level="patient")["p_present"].idxmax()]
        out = best.reset_index(level="recording").rename(columns={"recording": "best_recording"})
        out["pred"] = out[PROB_COLS].to_numpy().argmax(axis=1)
    else:
        seg["window_pred"] = probs.argmax(axis=1)
        counts = pd.crosstab(seg["patient"], seg["window_pred"]).reindex(columns=[ABSENT, PRESENT, UNKNOWN], fill_value=0)
        out = counts.div(counts.sum(axis=1), axis=0)
        out.columns = PROB_COLS
        out["best_recording"] = ""
        out["pred"] = np.where(counts[PRESENT] > 0, PRESENT, np.where(counts[UNKNOWN] > 0, UNKNOWN, ABSENT))

    out["true"] = true.loc[out.index].to_numpy()
    out.index.name = "patient"
    return out

def segment_table(probs, patient_ids, recording_ids):
    """Window/segment-level probabilities, saved next to the patient table for later analyses."""
    seg = pd.DataFrame(np.asarray(probs, dtype=float), columns=PROB_COLS)
    seg.insert(0, "recording", np.asarray(recording_ids))
    seg.insert(0, "patient", np.asarray(patient_ids).astype(int))
    return seg


# Metrics
def challenge_weighted_accuracy(y_true, y_pred):    # PhysioNet Challenge 2022 murmur weighted accuracy.
    cm = confusion_matrix(np.asarray(y_true), np.asarray(y_pred), labels=_CHALLENGE_ORDER)  # rows: truth, cols: output
    M = cm.T                                                                               # rows: output, cols: truth
    numerator = float(np.sum(_CHALLENGE_WEIGHTS * np.diag(M)))
    denominator = float(np.sum(_CHALLENGE_WEIGHTS * M.sum(axis=0)))
    return numerator / denominator if denominator > 0 else float("nan")

def murmur_metrics(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    cm = confusion_matrix(y_true, y_pred, labels=[ABSENT, PRESENT, UNKNOWN])
    recall = [cm[i, i] / cm[i].sum() if cm[i].sum() > 0 else np.nan for i in range(3)]
    return {
        "weighted_accuracy": challenge_weighted_accuracy(y_true, y_pred),
        "sens_present": recall[PRESENT],
        "sens_unknown": recall[UNKNOWN],
        "specificity": recall[ABSENT],
        "accuracy": float(np.trace(cm) / cm.sum()),
    }

def summarize_folds(fold_metrics):
    """Mean and standard deviation (ddof=1) over folds, one row per metric."""
    df = pd.DataFrame(fold_metrics)
    return pd.DataFrame({"mean": df.mean(), "std": df.std(ddof=1)})

def pooled_metrics(patient_tables):
    """Metrics on all out-of-fold patients together (every patient is predicted exactly once)."""
    allp = pd.concat(patient_tables)
    if allp.index.duplicated().any():
        raise ValueError("A patient appears in more than one fold's predictions.")
    return murmur_metrics(allp["true"], allp["pred"])


# Saving
def save_fold_results(name, fold, patient_table, segments, root="results"):
    out = Path(root) / name
    out.mkdir(parents=True, exist_ok=True)
    table = patient_table.reset_index()
    table.insert(1, "fold", int(fold))
    table.to_csv(out / f"patients_fold{fold}.csv", index=False)
    segments.to_csv(out / f"segments_fold{fold}.csv", index=False)