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

1. Create a virtual environment:

   ```bash
   python -m venv .venv
   ```

2. Activate it using the command for your terminal:

   ```
   source .venv/bin/activate      # Linux/macOS
   .\.venv\Scripts\Activate.ps1   # Windows PowerShell
   .\.venv\Scripts\activate.bat   # Windows CMD
   ```

3. Install the dependencies:

   ```bash
   python -m pip install -r requirements.txt
   ```

Or, using uv:

```bash
uv venv
uv pip install -r requirements.txt
```

## Experiment results

`mlflow.db` and `mlruns/` contain the experiment history, metrics, plots, predictions and saved models. Keep both together.

With MLflow 3.18.0 installed, run from the repository root:

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Open http://127.0.0.1:5000. The stored artifact paths are relative to the repository root.

Stop training before committing the database and artifacts together.
