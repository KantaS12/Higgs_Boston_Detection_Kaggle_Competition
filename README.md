# Higgs Boson Detection — Kaggle Competition

Binary classification task to detect Higgs boson signal events from background noise using 28 physics features. Evaluated on **ROC-AUC**.

---

## Repository Structure

```
.
├── src/
│   ├── higgs.ipynb           # Exploratory notebook: data prep, Random Forest baseline
│   ├── autogulon.py          # AutoGluon (best_quality preset, 18-hr time limit)
│   ├── optuna_xgboost.py     # XGBoost with Optuna hyperparameter tuning (GPU, ROC-AUC)
│   └── origDNN_training.py   # Original DNN baseline (PyTorch, 4×300 hidden layers)
│
├── report.pdf                # Final written report
│
├── autogluon_max_submission.csv   # Kaggle submission — AutoGluon best_quality
└── xgboost_optuna_submission.csv  # Kaggle submission — XGBoost + Optuna
```

### Excluded from Repository (see `.gitignore`)

| Path | Reason |
|------|--------|
| `data/` | Raw competition data (train/test/sample CSVs) |
| `AutogluonModels/` | Trained AutoGluon model artifacts (large binaries) |
| `sbatch/` | HPC job submission scripts |
| `venv/` / `.conda/` | Python virtual environments |

---

## Approaches

### 1. Original DNN (`src/origDNN_training.py`)
PyTorch feedforward network with 4 hidden layers of 300 neurons each, trained on the 28 physics features as a baseline.

### 2. Exploratory Notebook (`src/higgs.ipynb`)
Data exploration, preprocessing pipeline, and a Random Forest baseline for initial benchmarking.

### 3. XGBoost + Optuna (`src/optuna_xgboost.py`)
GPU-accelerated XGBoost trained with an 80/20 stratified split. Optuna tunes hyperparameters (lambda, alpha, max_depth, learning rate, subsampling, etc.) to maximize ROC-AUC over 100+ trials.

### 4. AutoGluon (`src/autogulon.py`)
AutoGluon `TabularPredictor` with `best_quality` preset and an 18-hour time limit, automatically ensembling stacked models and selecting the best by ROC-AUC.

---

## Results

| Model | Submission File |
|-------|----------------|
| AutoGluon (best_quality) | `autogluon_max_submission.csv` |
| XGBoost + Optuna | `xgboost_optuna_submission.csv` |

---

## Requirements

```
torch
pandas
numpy
scikit-learn
xgboost
optuna
autogluon.tabular
```

> **Note:** GPU (CUDA) is required for the XGBoost and AutoGluon training scripts at full speed. Training was run on an HPC cluster via SLURM.
