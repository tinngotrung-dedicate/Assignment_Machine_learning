# UCI HAR: MLP representations

Reproducible study comparing signal windows (R1), UCI's 561 handcrafted features (R2), and PCA-64 (R3) on subject-disjoint UCI HAR. Official train/test partition stays fixed. Macro-F1 is primary.

## Setup and audit

```sh
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
python -m zipfile -e data/raw/UCI_HAR.zip data/raw
python -m zipfile -e 'data/raw/UCI HAR Dataset.zip' data/raw
PYTHONPATH=. .venv/bin/python -c 'from src.har import audit; print(audit())'
```

Data archives are excluded from Git. Keep the raw UCI dataset in `data/raw/`. The audit checks official counts, shapes, finite values, labels, and subject separation.

## Scope

This project reports the completed clean comparison of R1 windows, R2 official 561 features, and R3 PCA-64, plus depth, low-data, classical baselines, and model-only latency. Corruption experiments and end-to-end pipeline latency are deferred to future work.

The reconstructed 561-feature extractor has not passed parity against UCI's released feature matrix. Clean R2 results use the official features directly. Do not use the reconstructed features to claim sensor-corruption robustness.

## Clean MLP run

Run with the project environment (with PyTorch/CUDA installed):

```sh
PYTHONPATH=. .venv/bin/python -m src.run_clean --seeds 42 43 44 45 46 47 48 49 50 51
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=. .venv/bin/python -m src.run_aux
PYTHONPATH=. .venv/bin/python -m src.summarize
PYTHONPATH=. .venv/bin/python -c 'from src.summarize import summarize_aux; summarize_aux()'
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=. .venv/bin/python -m src.latency
PYTHONPATH=. python3 -m src.plot_results
```

This tunes the fixed MLP on five subject-group folds, fits fold-local scaling/PCA, then evaluates selected models on the held-out official test set. Aux runs cover depth, low-data, Logistic Regression, RBF SVM, and Random Forest. It writes clean predictions and per-seed metrics under `reports/results/`.

`src.latency` reports model-only inference latency; it excludes feature extraction and preprocessing. End-to-end latency is future work.

## Protocol

See [configs/protocol.json](configs/protocol.json). Results and figures belong under `reports/`; raw data and checkpoints stay out of Git. Test subjects are reserved for the final frozen evaluation. CI over nine subjects needs cautious interpretation.

## Repository History Note

Initial commits were organized by project milestone from the local workspace before publishing, and author metadata was normalized to match this GitHub account.
