"""Reproduce the clean-run activity recall table from saved predictions."""
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import confusion_matrix, f1_score

from src.har import ROOT

if __name__ == "__main__":
    folder = Path("reports/results")
    summary = json.loads((folder / "clean_summary.json").read_text())
    runs = [json.loads((folder / f"clean_seed_{seed}.json").read_text())
            for seed in range(42, 52)]
    labels = np.loadtxt(ROOT / "test/y_test.txt", dtype=int) - 1
    subjects = np.loadtxt(ROOT / "test/subject_test.txt", dtype=int)
    activities = [line.split()[1] for line in (ROOT / "activity_labels.txt").read_text().splitlines()]
    counts = np.bincount(labels, minlength=6)
    assert len(labels) == 2947 and len(np.unique(subjects)) == 9
    matrices, metrics = {}, {}
    for seed, run in zip(range(42, 52), runs):
        assert run["seed"] == seed
        np.testing.assert_array_equal(run["test_labels"], labels)
        np.testing.assert_array_equal(run["test_subjects"], subjects)
        for rep in ("R1", "R2", "R3"):
            pred = np.asarray(run["predictions"][rep])
            assert pred.shape == labels.shape and np.isin(pred, range(6)).all()
            matrix = confusion_matrix(labels, pred, labels=range(6))
            row = next(row for row in run["rows"] if row["representation"] == rep)
            np.testing.assert_array_equal(matrix, row["confusion_matrix"])
            for metric, value in (("test_macro_f1", f1_score(labels, pred, average="macro")),
                                  ("test_accuracy", np.mean(labels == pred))):
                np.testing.assert_allclose(value, row[metric])
                metrics.setdefault((rep, metric), []).append(value)
            matrices.setdefault(rep, []).append(matrix)

    for (rep, metric), values in metrics.items():
        expected = summary["summary"][rep][metric]
        np.testing.assert_allclose([np.mean(values), np.std(values, ddof=1)],
                                   [expected["mean"], expected["sd"]])

    print("| Activity | Test windows | R1 recall (%) | R2 recall (%) | R2 − R1 (pp) |")
    print("|---|---:|---:|---:|---:|")
    means = {rep: np.mean(matrices[rep], axis=0) / counts[:, None] for rep in ("R1", "R2")}
    delta = np.diag(means["R2"] - means["R1"])
    for i, activity in enumerate(activities):
        print(f"| {activity} | {counts[i]} | {means['R1'][i, i]:.1%} | "
              f"{means['R2'][i, i]:.1%} | {100 * delta[i]:+.1f} |")
    for i in np.argsort(-np.abs(delta))[:2]:
        for rep, matrix in means.items():
            errors = matrix[i].copy()
            errors[i] = -1
            j = errors.argmax()
            print(f"{rep}: {activities[i]} → {activities[j]} ({errors[j]:.1%})")
