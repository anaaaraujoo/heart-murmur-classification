# heart-murmur-classification

## Dataset

Extract the [CirCor DigiScope Phonocardiogram dataset v1.0.3](https://physionet.org/content/circor-heart-sound/1.0.3/) and place its contents directly inside `data/`, without the outer ZIP folders:

```text
data/
├── training_data.csv
├── training_data/
└── ...
```

## Setup

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) (tested with 0.12.15). From the repository root, reproduce the training environment on Linux x86_64 with an NVIDIA GPU:

```bash
uv sync --locked --extra cuda
```

`.python-version` selects Python 3.14.10. `pyproject.toml` and `uv.lock` pin the dependencies, including TensorFlow 2.22.0rc1, keras-nightly 3.16.0.dev2026112703 and the CUDA packages. A compatible NVIDIA driver must be installed separately.

For CPU-only use, omit `--extra cuda`. This omits the NVIDIA packages, not the core dependency pins.

Select `.venv/bin/python` as the notebook interpreter on Linux/macOS, or `.venv\Scripts\python.exe` on Windows. The `.venv` directory is local and is not committed.

`requirements.txt` is an export of the same lock with CUDA included on Linux x86_64. Regenerate it after changing dependencies:

```bash
uv export --locked --extra cuda --no-emit-project --no-hashes --no-annotate --output-file requirements.txt
```

## Experiment results

`mlflow.db` and `mlruns/` contain the experiment history, metrics, plots, predictions and saved models. Keep both together.

After setup, run from the repository root without changing the installed environment:

```bash
uv run --no-sync mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Open <http://127.0.0.1:5000>. The stored artifact paths are relative to the repository root.

Stop training before committing the database and artifacts together.

## Reproduce the CNN comparison

1. If the processed files are missing, run `pre_processment.ipynb` through cell 32 to build the CNN arrays and patient-grouped splits from the public dataset.
2. With the saved models in `mlruns/`, run the cells below from top to bottom in a fresh kernel for each notebook. These cells evaluate the saved CV checkpoints without retraining. Cell numbers count Markdown cells from 1.

| Model on the slide | Notebook and cells | Source fold run |
|---|---|---|
| CNN baseline with training-only time–frequency masking, fold 2 | `cnn_final.ipynb`: 2–4, 10, 13–16 | `b16a11e6ab9847189558ecc01868f791` |
| Hierarchical ABMIL with a frozen CNN trained without masking, fold 5 | `cnn_attention_final.ipynb`: 2–4, 7, 10, 13–16 | `485981249a0246f7a5aeaf9c3495a1ee` |

Both checkpoints scored `test_patient_wa = 0.8060941828` on the same 189 reserved-test patients. In each source run, `test_confusion_matrix.png` shows the test counts with predicted labels on rows and true labels on columns, ordered Present, Unknown, Absent. The `test_evaluation_run_id` tag links to the evaluation run that stores the per-patient predictions.

For training, run `cnn.ipynb` with filtered 64-Mel inputs, channel labels, BatchNorm, Adam `1e-4`, batch size 24, and `logits = True`. Enable `time_frequency_masking` for the CNN baseline. To train the hierarchy, run `cnn_patient_attention.ipynb` with `frozen_cnn = True` and `augmentation = "none"`. It uses the corresponding no-masking CNN checkpoint for each fold. To regenerate those encoders too, first run `cnn.ipynb` with `augmentation = "none"` and use the new CNN CV parent ID in `cnn_patient_attention.ipynb`.
