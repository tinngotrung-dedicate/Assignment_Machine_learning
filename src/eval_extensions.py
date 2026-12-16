import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.har import ROOT, load_split

ACTIVITIES = ("WALKING", "WALKING_UPSTAIRS", "WALKING_DOWNSTAIRS", "SITTING", "STANDING", "LAYING")


def _macro_f1_from_cm(cm):
    tp = np.diag(cm).astype(np.float64)
    denom = 2.0 * tp + (cm.sum(axis=1) - tp) + (cm.sum(axis=0) - tp)
    f1 = np.divide(2.0 * tp, denom, out=np.zeros_like(tp), where=denom > 0)
    return float(np.mean(f1))


def bootstrap_models(labels, subjects, predictions, pairs, repeats=5000, seed=2026):
    rng = np.random.default_rng(seed)
    unique = np.unique(subjects)
    n_subj = len(unique)
    by_subject = {s: np.flatnonzero(subjects == s) for s in unique}

    # Precompute per-subject, per-run 6x6 confusion matrices for exact, fast resampling.
    cms = {}
    for key, runs in predictions.items():
        cms[key] = np.stack([
            [confusion_matrix(labels[by_subject[s]], np.asarray(pred)[by_subject[s]], labels=range(6)) for pred in runs]
            for s in unique
        ], axis=0)  # (n_subj, n_runs, 6, 6)

    scores = {key: [] for key in predictions}
    differences = {f"{a}-{b}": [] for a, b in pairs}
    for r in range(repeats):
        counts = np.bincount(rng.integers(0, n_subj, size=n_subj), minlength=n_subj)
        current = {}
        for key, mat in cms.items():
            agg = np.tensordot(counts, mat, axes=(0, 0))  # (n_runs, 6, 6)
            vals = [_macro_f1_from_cm(agg[i]) for i in range(agg.shape[0])]
            current[key] = vals
            scores[key].append(float(np.mean(vals)))
        if r == 0:
            # Cross-check fast confusion-matrix macro-F1 against sklearn on first resample.
            ids = np.concatenate([by_subject[unique[i]] for i, c in enumerate(counts) for _ in range(c)])
            for key, runs in predictions.items():
                expected = float(np.mean([f1_score(labels[ids], np.asarray(p)[ids], average="macro") for p in runs]))
                assert np.isclose(scores[key][0], expected, atol=1e-12)
        for a, b in pairs:
            differences[f"{a}-{b}"].append(float(np.mean(current[a]) - np.mean(current[b])))

    ci = lambda xs: [float(x) for x in np.quantile(xs, [0.025, 0.975])]
    return {
        "macro_f1_ci95": {k: ci(v) for k, v in scores.items()},
        "paired_macro_f1_difference_ci95": {k: ci(v) for k, v in differences.items()},
    }


def fit_classical_baselines(train, test):
    x, xt, y, yt = train["features"], test["features"], train["y"], test["y"]
    candidates = {
        "LR": ("logistic_regression", [(c, None) for c in (0.1, 1.0, 10.0)]),
        "SVM_RBF": ("svm_rbf", [(c, gamma) for c in (1.0, 10.0) for gamma in ("scale", "auto")]),
    }
    out = {}
    for key, (name, grid) in candidates.items():
        best, best_score = None, -1.0
        for params in grid:
            fold = []
            for ti, vi in GroupKFold(5).split(x, y, train["subjects"]):
                scaler = StandardScaler().fit(x[ti])
                a, b = scaler.transform(x[ti]), scaler.transform(x[vi])
                model = LogisticRegression(C=params[0], max_iter=400, tol=1e-3) if name == "logistic_regression" else SVC(C=params[0], gamma=params[1])
                model.fit(a, y[ti])
                fold.append(f1_score(y[vi], model.predict(b), average="macro"))
            score = float(np.mean(fold))
            if score > best_score:
                best, best_score = params, score
        scaler = StandardScaler().fit(x)
        a, b = scaler.transform(x), scaler.transform(xt)
        model = LogisticRegression(C=best[0], max_iter=400, tol=1e-3) if name == "logistic_regression" else SVC(C=best[0], gamma=best[1])
        model.fit(a, y)
        pred = model.predict(b)
        out[key] = {
            "params": best,
            "cv_macro_f1": best_score,
            "test_macro_f1": float(f1_score(yt, pred, average="macro")),
            "test_accuracy": float(accuracy_score(yt, pred)),
            "predictions": pred,
        }
    return out


def evaluate(cnn_dir=Path("reports/results"), gpu_dir=Path("reports/clean20_gpu_cs3Tml/reports/results"), out_path=Path("reports/results/extensions_summary.json")):
    seeds = list(range(42, 62))
    labels = np.loadtxt(ROOT / "test/y_test.txt", dtype=int) - 1
    subjects = np.loadtxt(ROOT / "test/subject_test.txt", dtype=int)

    cnn_runs = [json.loads((cnn_dir / f"cnn1d_seed_{s}.json").read_text()) for s in seeds]
    bilstm_runs = [json.loads((cnn_dir / f"bilstm_seed_{s}.json").read_text()) for s in seeds]
    gpu_runs = [json.loads((gpu_dir / f"clean_seed_{s}.json").read_text()) for s in seeds]

    for run in cnn_runs + bilstm_runs:
        np.testing.assert_array_equal(run["test_labels"], labels)
        np.testing.assert_array_equal(run["test_subjects"], subjects)
        pred = np.asarray(run["predictions"])
        np.testing.assert_allclose(f1_score(labels, pred, average="macro"), run["row"]["test_macro_f1"])
        np.testing.assert_allclose(accuracy_score(labels, pred), run["row"]["test_accuracy"])

    for run in gpu_runs:
        np.testing.assert_array_equal(run["test_labels"], labels)
        np.testing.assert_array_equal(run["test_subjects"], subjects)

    train, test = load_split("train"), load_split("test")
    np.testing.assert_array_equal(test["y"], labels)
    np.testing.assert_array_equal(test["subjects"], subjects)
    baselines = fit_classical_baselines(train, test)

    predictions = {
        "CNN1D": [np.asarray(r["predictions"]) for r in cnn_runs],
        "BiLSTM": [np.asarray(r["predictions"]) for r in bilstm_runs],
        "R1": [np.asarray(r["predictions"]["R1"]) for r in gpu_runs],
        "R2": [np.asarray(r["predictions"]["R2"]) for r in gpu_runs],
        "R3": [np.asarray(r["predictions"]["R3"]) for r in gpu_runs],
        "SVM_RBF": [baselines["SVM_RBF"]["predictions"]],
        "LR": [baselines["LR"]["predictions"]],
    }
    pairs = [
        ("CNN1D", "R1"),
        ("CNN1D", "R2"),
        ("CNN1D", "R3"),
        ("BiLSTM", "R1"),
        ("BiLSTM", "CNN1D"),
        ("BiLSTM", "R2"),
        ("BiLSTM", "R3"),
        ("SVM_RBF", "R2"),
        ("LR", "R2"),
        ("SVM_RBF", "CNN1D"),
        ("SVM_RBF", "BiLSTM"),
    ]
    boot = bootstrap_models(labels, subjects, predictions, pairs)

    summary = {}
    for key, runs in predictions.items():
        f1s = [float(f1_score(labels, p, average="macro")) for p in runs]
        accs = [float(accuracy_score(labels, p)) for p in runs]
        summary[key] = {
            "macro_f1_mean": float(np.mean(f1s)),
            "macro_f1_sd": float(np.std(f1s, ddof=1)) if len(f1s) > 1 else 0.0,
            "accuracy_mean": float(np.mean(accs)),
            "accuracy_sd": float(np.std(accs, ddof=1)) if len(accs) > 1 else 0.0,
            "n_runs": len(runs),
        }

    recalls = {
        key: np.mean([recall_score(labels, p, average=None) for p in predictions[key]], axis=0).tolist()
        for key in ("R1", "CNN1D", "BiLSTM", "R2")
    }
    latency = {
        "parameters": int(cnn_runs[0]["row"]["parameters"]),
        "p50_seconds_median": float(np.median([r["row"]["p50_seconds"] for r in cnn_runs])),
        "p95_seconds_median": float(np.median([r["row"]["p95_seconds"] for r in cnn_runs])),
    }
    bilstm_latency = {
        "parameters": int(bilstm_runs[0]["row"]["parameters"]),
        "p50_seconds_median": float(np.median([r["row"]["p50_seconds"] for r in bilstm_runs])),
        "p95_seconds_median": float(np.median([r["row"]["p95_seconds"] for r in bilstm_runs])),
    }

    result = {
        "seeds": seeds,
        "n_test_subjects": len(np.unique(subjects)),
        "summary": summary,
        "bootstrap": boot,
        "activity_recall": recalls,
        "cnn1d_latency": latency,
        "bilstm_latency": bilstm_latency,
        "classical_baselines": {
            k: {m: v for m, v in d.items() if m != "predictions"} for k, d in baselines.items()
        },
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2))
    print(json.dumps({k: v for k, v in result.items() if k != "activity_recall"}, indent=2))
    print("\nActivity recall (20 seeds):")
    for idx, act in enumerate(ACTIVITIES):
        r1 = recalls["R1"][idx] * 100
        cnn = recalls["CNN1D"][idx] * 100
        lstm = recalls["BiLSTM"][idx] * 100
        r2 = recalls["R2"][idx] * 100
        print(f"  {act:20s} R1={r1:5.1f}%  CNN1D={cnn:5.1f}%  BiLSTM={lstm:5.1f}%  R2={r2:5.1f}%")
    return result


if __name__ == "__main__":
    evaluate()
