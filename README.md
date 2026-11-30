# heart-murmur-classification

Patient-level heart murmur classification with CNNs, BiLSTMs, and a CRNN ensemble.

## Setup

Extract [CirCor DigiScope v1.0.3](https://physionet.org/content/circor-heart-sound/1.0.3/) so `data/` contains `training_data.csv` and `training_data/`.

From the repository root, set up the notebook environment with [uv](https://docs.astral.sh/uv/):

```bash
uv sync --locked --extra cuda
```

## Project files

| File | Purpose |
|---|---|
| [`pre_processment.ipynb`](pre_processment.ipynb) | Prepares patient splits and log-Mel inputs. |
| [`cnn.ipynb`](cnn.ipynb) | Trains the baseline CNN and its variants with five-fold cross-validation. Choose the variant in the first code cell. |
| [`cnn_attention.ipynb`](cnn_attention.ipynb), [`cnn_patient_attention.ipynb`](cnn_patient_attention.ipynb) | Train recording-level and hierarchical attention, respectively. Frozen-encoder runs use the CNN checkpoint from the matching fold. |
| [`cnn_final.ipynb`](cnn_final.ipynb), [`cnn_attention_final.ipynb`](cnn_attention_final.ipynb) | Train final models and evaluate saved CNN and attention checkpoints and ensembles. |
| [`bilstm_v1_paper_results.ipynb`](bilstm_v1_paper_results.ipynb), [`bilstm_v2_paper_results.ipynb`](bilstm_v2_paper_results.ipynb) | Train and evaluate BiLSTMs on log-Mel inputs and envelope features, respectively. |
| [`ensemble_paper_results.ipynb`](ensemble_paper_results.ipynb) | Trains and evaluates the CNN–BiLSTM ensemble and generates competition predictions. |

[`noise.py`](noise.py) implements augmentation, [`murmur_eval.py`](murmur_eval.py) provides patient aggregation and metrics, and [`cv_test.py`](cv_test.py) evaluates saved CNN fold checkpoints.

## Run the notebooks

1. Run `pre_processment.ipynb` through the CNN export in cell 32.
2. For CNN training, run `cnn.ipynb` first. For attention with a frozen encoder, set `cnn_run_id` to the matching CNN cross-validation run. For BiLSTM or CRNN training, run the corresponding notebook and set `RETRAIN = True` to train from scratch.
3. To reproduce the reported CNN and hierarchical results from the saved MLflow checkpoints, follow the **saved CV checkpoint** instructions at the top of the two final notebooks. Use CNN `fold_2` with masking and hierarchical attention `fold_5` without encoder masking.

## Results

Open MLflow with `uv run mlflow ui`. The saved BiLSTM and CRNN outputs use a different test split from the CNN results.

Competition predictions from the CRNN ensemble: [`PL1_G06_test_results.csv`](PL1_G06_test_results.csv).
