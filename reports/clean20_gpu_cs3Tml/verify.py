"""Check the 20-seed run against the official split and saved metrics."""
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import confusion_matrix, f1_score

from src.har import ROOT

folder = Path(__file__).resolve().parent / "reports/results"
seeds = range(42, 62)
assert {p.name for p in folder.glob("clean_seed_*.json")} == {
    f"clean_seed_{seed}.json" for seed in seeds
}
labels = np.loadtxt(ROOT / "test/y_test.txt", dtype=int) - 1
subjects = np.loadtxt(ROOT / "test/subject_test.txt", dtype=int)
for seed in seeds:
    run = json.loads((folder / f"clean_seed_{seed}.json").read_text())
    assert run["seed"] == seed and len(run["rows"]) == 3
    np.testing.assert_array_equal(run["test_labels"], labels)
    np.testing.assert_array_equal(run["test_subjects"], subjects)
    assert {row["representation"] for row in run["rows"]} == {"R1", "R2", "R3"}
    for row in run["rows"]:
        pred = np.asarray(run["predictions"][row["representation"]])
        assert row["device"] == "cuda"
        assert pred.shape == labels.shape and np.isin(pred, range(6)).all()
        np.testing.assert_array_equal(confusion_matrix(labels, pred), row["confusion_matrix"])
        np.testing.assert_allclose(f1_score(labels, pred, average="macro"), row["test_macro_f1"])
        np.testing.assert_allclose(np.mean(labels == pred), row["test_accuracy"])
summary = json.loads((folder / "clean_summary.json").read_text())
assert summary["seeds"] == list(seeds)
print("Verified 20 seeds, 60 evaluations, and official test labels and subjects.")
