# heart-murmur-classification

Patient-level heart murmur classification with CNNs, BiLSTMs, and a CRNN ensemble.

- [Presentation slides (PDF)](presentation_slides.pdf)
- [Group self-assessment (XLSX)](AC2_2627_GroupEvaluation.xlsx)
- Competition predictions from the CRNN ensemble: [`PL1_G06_test_results.csv`](PL1_G06_test_results.csv).


## Setup

Extract [CirCor DigiScope v1.0.3](https://physionet.org/content/circor-heart-sound/1.0.3/) so `data/` contains `training_data.csv` and `training_data/`.

From the repository root, set up the notebook environment with [uv](https://docs.astral.sh/uv/):

```bash
uv sync --locked
```

On Linux x86-64 with a CUDA-compatible NVIDIA GPU and driver, add `--extra cuda` to install TensorFlow's CUDA dependencies:

```bash
uv sync --locked --extra cuda
```

The CNN and attention experiments reported in MLflow were run on an NVIDIA GeForce RTX 2050 with 4 GB of VRAM. The CUDA setup also works with other compatible NVIDIA GPUs.

## Project files

| File | Purpose |
| --- | --- |
| [`pre_processment.ipynb`](pre_processment.ipynb) | Prepares patient splits and log-Mel inputs. |
| [`cnn.ipynb`](cnn.ipynb) | Trains the baseline CNN and its variants with five-fold cross-validation. Choose the variant in the first code cell. |
| [`cnn_attention.ipynb`](cnn_attention.ipynb), [`cnn_patient_attention.ipynb`](cnn_patient_attention.ipynb) | Train recording-level and hierarchical attention, respectively. Frozen-encoder runs use the CNN checkpoint from the matching fold. |
| [`cnn_final.ipynb`](cnn_final.ipynb), [`cnn_attention_final.ipynb`](cnn_attention_final.ipynb) | Train final models and evaluate saved CNN and attention checkpoints and ensembles. |
| [`bilstm_v1_paper_results.ipynb`](bilstm_v1_paper_results.ipynb), [`bilstm_v2_paper_results.ipynb`](bilstm_v2_paper_results.ipynb) | Train and evaluate BiLSTMs on log-Mel inputs and envelope features, respectively. |
| [`ensemble_paper_results.ipynb`](ensemble_paper_results.ipynb) | Trains and evaluates the CNN–BiLSTM ensemble and generates competition predictions. |

[`noise.py`](noise.py) implements augmentation, [`murmur_eval.py`](murmur_eval.py) provides patient aggregation and metrics, and [`cv_test.py`](cv_test.py) evaluates saved CNN fold checkpoints.

## Run the notebooks

1. Run `pre_processment.ipynb` through the CNN export in cell 32.
2. Run `cnn.ipynb` to train the CNN. For frozen-encoder attention training, set `cnn_run_id` to the matching CNN cross-validation run.
3. To reproduce the reported CNN and hierarchical attention test results, follow the **saved CV checkpoint** instructions in `cnn_final.ipynb` and `cnn_attention_final.ipynb`. Use the masked CNN `fold_2` and hierarchical attention `fold_5` with an encoder trained without masking.
4. For log-Mel BiLSTM, envelope BiLSTM, or CNN–BiLSTM, run `bilstm_v1_paper_results.ipynb`, `bilstm_v2_paper_results.ipynb`, or `ensemble_paper_results.ipynb`, respectively. Set `RETRAIN = True` to train from scratch. For CNN–BiLSTM, keep `QUICK_TEST = False` and `RUN_TEST_EVAL = True`. The test sections average predictions from the five fold models.

## Results

CNN and attention experiment results are stored in MLflow. BiLSTM and CRNN results are shown in their respective notebooks.

To view the CNN and attention results, run from the project root:

```bash
uv run mlflow ui
```

Open <http://127.0.0.1:5000> in your browser.
