import json
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score


def bootstrap_subjects(labels, subjects, predictions, repeats=5000, seed=2026):
    rng = np.random.default_rng(seed)
    unique = np.unique(subjects)
    by_subject = {s: np.flatnonzero(subjects == s) for s in unique}
    scores = {key: [] for key in predictions}
    differences = {f"{a}-{b}": [] for a, b in (("R1", "R2"), ("R1", "R3"), ("R2", "R3"))}
    for _ in range(repeats):
        ids = np.concatenate([by_subject[s] for s in rng.choice(unique, len(unique), replace=True)])
        current = {key: [f1_score(labels[ids], np.asarray(pred)[ids], average="macro") for pred in runs] for key, runs in predictions.items()}
        for key, values in current.items():
            scores[key].append(float(np.mean(values)))
        for key in differences:
            a, b = key.split("-")
            differences[key].append(float(np.mean(current[a]) - np.mean(current[b])))
    ci = lambda xs: [float(x) for x in np.quantile(xs, [0.025, 0.975])]
    return {"macro_f1_ci95": {k: ci(v) for k, v in scores.items()}, "paired_macro_f1_difference_ci95": {k: ci(v) for k, v in differences.items()}}


def summarize(folder=Path("reports/results")):
    files = sorted(folder.glob("clean_seed_*.json"))
    if not files:
        raise FileNotFoundError("No clean seed result files")
    runs = [json.loads(path.read_text()) for path in files]
    predictions = {name: [np.asarray(run["predictions"][name]) for run in runs] for name in ("R1", "R2", "R3")}
    labels = np.asarray(runs[0]["test_labels"])
    subjects = np.asarray(runs[0]["test_subjects"])
    summary = {name: {metric: {"mean": float(np.mean([row[metric] for run in runs for row in run["rows"] if row["representation"] == name])), "sd": float(np.std([row[metric] for run in runs for row in run["rows"] if row["representation"] == name], ddof=1))} for metric in ("test_macro_f1", "test_accuracy")} for name in predictions}
    out = {"seeds": [run["seed"] for run in runs], "n_test_subjects": len(np.unique(subjects)), "summary": summary, "bootstrap": bootstrap_subjects(labels, subjects, predictions)}
    (folder / "clean_summary.json").write_text(json.dumps(out, indent=2))
    return out


def summarize_aux(folder=Path("reports/results")):
    runs = [json.loads(path.read_text()) for path in sorted(folder.glob("aux_seed_*.json"))]
    if len(runs) != 10 or any(run.get("baselines_pending") for run in runs):
        raise ValueError("Need ten complete auxiliary seed artifacts")
    rows = [row for run in runs for row in run["rows"]]
    keys = sorted({tuple(row.get(k) for k in ("kind", "representation", "depth", "fraction", "model")) for row in rows}, key=str)
    out = []
    for kind, rep, depth, fraction, model in keys:
        matching = [row for row in rows if tuple(row.get(k) for k in ("kind", "representation", "depth", "fraction", "model")) == (kind, rep, depth, fraction, model)]
        scores = [r["macro_f1"] for r in matching]
        out.append({"kind": kind, "representation": rep, "depth": depth, "fraction": fraction, "model": model, "macro_f1_mean": float(np.mean(scores)), "macro_f1_sd": float(np.std(scores, ddof=1)), "accuracy_mean": float(np.mean([r["accuracy"] for r in matching])), "accuracy_sd": float(np.std([r["accuracy"] for r in matching], ddof=1)), "n": len(matching)})
    (folder / "aux_summary.json").write_text(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    print(json.dumps({"clean": summarize(), "aux": summarize_aux()}, indent=2))
