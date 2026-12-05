import json
from pathlib import Path

import numpy as np

from src.features import extract_uci_features, fit_feature_scaler, normalize_features
from src.har import load_split


def check_parity(tolerance=1e-4):
    train, test = load_split("train"), load_split("test")
    print("reconstructing train features", flush=True)
    raw_train = extract_uci_features(train["signals"], train["subjects"])
    print("reconstructing test features", flush=True)
    raw_test = extract_uci_features(test["signals"], test["subjects"])
    lo = np.minimum(raw_train.min(axis=0), raw_test.min(axis=0))
    hi = np.maximum(raw_train.max(axis=0), raw_test.max(axis=0))
    pred_train = normalize_features(raw_train, lo, hi)
    pred_test = normalize_features(raw_test, lo, hi)
    train_error = np.max(np.abs(pred_train - train["features"]), axis=0)
    test_error = np.max(np.abs(pred_test - test["features"]), axis=0)
    names = [line.split(maxsplit=1)[1].strip() for line in (Path(__file__).resolve().parents[1] / "data/raw/UCI HAR Dataset/features.txt").read_text().splitlines()]
    worst = sorted(range(561), key=lambda i: max(train_error[i], test_error[i]), reverse=True)[:12]
    report = {"tolerance": tolerance, "parity_only_normalization": "combined official train/test extrema", "train_max_abs_error": float(train_error.max()), "test_max_abs_error": float(test_error.max()), "train_mean_abs_error": float(np.mean(np.abs(pred_train - train["features"]))), "test_mean_abs_error": float(np.mean(np.abs(pred_test - test["features"]))), "worst_features": [{"name": names[i], "train_max_abs_error": float(train_error[i]), "test_max_abs_error": float(test_error[i])} for i in worst]}
    report["passed"] = max(report["train_max_abs_error"], report["test_max_abs_error"]) <= tolerance
    out = Path("reports/results/feature_parity.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)
    return report["passed"]


if __name__ == "__main__":
    raise SystemExit(0 if check_parity() else 1)
