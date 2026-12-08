import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, recall_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.har import load_split, sample_strata
from src.models import fit_mlp, train_fixed
from src.run_clean import load_protocol, transform


def _depth_widths(protocol):
    return {int(k): tuple(v) for k, v in protocol["depth_widths"].items()}


DEPTHS = _depth_widths(load_protocol())
torch.set_num_threads(1)


def scores(model, x, y):
    pred = model.predict(x)
    return {"macro_f1": float(f1_score(y, pred, average="macro")), "accuracy": float(accuracy_score(y, pred)), "recall": recall_score(y, pred, average=None).tolist()}


def run_mlp(seed, train, test, clean_row, device, protocol=None):
    protocol = protocol or load_protocol()
    depths = _depth_widths(protocol)
    folds = int(protocol["folds"])
    dropout = float(protocol["dropout"])
    batch_size = int(protocol["batch_size"])
    max_epochs = int(protocol["max_epochs"])
    patience = int(protocol["patience"])
    r3_components = int(protocol["representations"]["R3"])
    result = []
    for rep in ("R1", "R2"):
        x = train["signals"].reshape(len(train["y"]), -1) if rep == "R1" else train["features"]
        xt = test["signals"].reshape(len(test["y"]), -1) if rep == "R1" else test["features"]
        row = next(r for r in clean_row if r["representation"] == rep)
        hp = {"lr": row["learning_rate"], "weight_decay": row["weight_decay"]}
        for depth, widths in depths.items():
            epochs = []
            for fold, (ti, vi) in enumerate(GroupKFold(folds).split(x, train["y"], train["subjects"])):
                a, b = transform(x[ti], x[vi], rep, r3_components=r3_components)
                _, _, best_epoch = fit_mlp(a, train["y"][ti], b, train["y"][vi], seed=seed + fold, widths=widths, dropout=dropout, batch_size=batch_size, epochs=max_epochs, patience=patience, **hp, device=device)
                epochs.append(best_epoch)
            a, b = transform(x, xt, rep, r3_components=r3_components)
            model = train_fixed(a, train["y"], seed=seed, widths=widths, epochs=int(np.median(epochs)), dropout=dropout, batch_size=batch_size, **hp, device=device)
            model.eval()
            with torch.no_grad():
                pred = model(torch.as_tensor(b, dtype=torch.float32, device=device)).argmax(1).cpu().numpy()
            result.append({"kind": "depth", "seed": seed, "representation": rep, "depth": depth, "macro_f1": float(f1_score(test["y"], pred, average="macro")), "accuracy": float(accuracy_score(test["y"], pred))})
        for fraction in (0.2, 0.5, 1.0):
            ids = sample_strata(train["y"], train["subjects"], fraction, seed)
            a, b = transform(x[ids], xt, rep, r3_components=r3_components)
            model = train_fixed(a, train["y"][ids], seed=seed, widths=depths[3], epochs=row["epochs"], dropout=dropout, batch_size=batch_size, **hp, device=device)
            model.eval()
            with torch.no_grad():
                pred = model(torch.as_tensor(b, dtype=torch.float32, device=device)).argmax(1).cpu().numpy()
            result.append({"kind": "low_data", "seed": seed, "representation": rep, "fraction": fraction, "n_train": len(ids), "macro_f1": float(f1_score(test["y"], pred, average="macro")), "accuracy": float(accuracy_score(test["y"], pred))})
    return result


def run_baselines(seed, train, test, protocol=None):
    protocol = protocol or load_protocol()
    folds = int(protocol["folds"])
    x, xt, y, yt = train["features"], test["features"], train["y"], test["y"]
    candidates = {
        "logistic_regression": [(c, None) for c in (0.1, 1.0, 10.0)],
        "svm_rbf": [(c, gamma) for c in (1.0, 10.0) for gamma in ("scale", "auto")],
        "random_forest": [(depth, 200) for depth in (None, 20)],
    }
    rows = []
    for name, grid in candidates.items():
        best, best_score = None, -1
        for params in grid:
            fold = []
            for ti, vi in GroupKFold(folds).split(x, y, train["subjects"]):
                if name == "logistic_regression":
                    scaler = StandardScaler().fit(x[ti]); a, b = scaler.transform(x[ti]), scaler.transform(x[vi])
                    model = LogisticRegression(C=params[0], max_iter=400, tol=1e-3)
                elif name == "svm_rbf":
                    scaler = StandardScaler().fit(x[ti]); a, b = scaler.transform(x[ti]), scaler.transform(x[vi])
                    model = SVC(C=params[0], gamma=params[1])
                else:
                    a, b = x[ti], x[vi]
                    model = RandomForestClassifier(n_estimators=params[1], max_depth=params[0], random_state=seed, n_jobs=2)
                model.fit(a, y[ti]); fold.append(f1_score(y[vi], model.predict(b), average="macro"))
            score = float(np.mean(fold))
            if score > best_score: best, best_score = params, score
        if name == "logistic_regression":
            scaler = StandardScaler().fit(x); a, b = scaler.transform(x), scaler.transform(xt)
            model = LogisticRegression(C=best[0], max_iter=400, tol=1e-3)
        elif name == "svm_rbf":
            scaler = StandardScaler().fit(x); a, b = scaler.transform(x), scaler.transform(xt)
            model = SVC(C=best[0], gamma=best[1])
        else:
            a, b = x, xt
            model = RandomForestClassifier(n_estimators=best[1], max_depth=best[0], random_state=seed, n_jobs=2)
        model.fit(a, y)
        rows.append({"kind": "baseline", "seed": seed, "model": name, "cv_macro_f1": best_score, **scores(model, b, yt)})
    return rows


if __name__ == "__main__":
    protocol = load_protocol()
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=protocol["seeds"])
    seeds = parser.parse_args().seeds
    out = Path("reports/results"); out.mkdir(parents=True, exist_ok=True)
    train, test = load_split("train"), load_split("test")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    for seed in seeds:
        clean = json.loads((out / f"clean_seed_{seed}.json").read_text())
        path = out / f"aux_seed_{seed}.json"
        rows = run_mlp(seed, train, test, clean["rows"], device, protocol=protocol)
        path.write_text(json.dumps({"seed": seed, "rows": rows, "baselines_pending": True}, indent=2))
        print(json.dumps({"seed": seed, "mlp_rows": len(rows)}), flush=True)
        rows += run_baselines(seed, train, test, protocol=protocol)
        path.write_text(json.dumps({"seed": seed, "rows": rows, "baselines_pending": False}, indent=2))
        print(json.dumps({"seed": seed, "rows": rows}), flush=True)
