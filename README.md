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
