import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from src.har import load_split
from src.models import fit_mlp, train_fixed


PROTOCOL_PATH = Path(__file__).resolve().parents[1] / "configs/protocol.json"


def load_protocol(path=PROTOCOL_PATH):
    return json.loads(Path(path).read_text())


def inputs(data, representation):
    return data["signals"].reshape(len(data["y"]), -1) if representation == "R1" else data["features"]


def transform(train, other, representation, r3_components=64):
    scaler = StandardScaler().fit(train)
    a, b = scaler.transform(train), scaler.transform(other)
    if representation == "R3":
        pca = PCA(n_components=r3_components, random_state=42).fit(a)
        a, b = pca.transform(a), pca.transform(b)
    return a.astype(np.float32), b.astype(np.float32)


def run(seed, protocol=None):
    protocol = protocol or load_protocol()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train, test = load_split("train"), load_split("test")
    rows, predictions = [], {}
    groups = train["subjects"]
    widths = tuple(protocol["hidden_layers"])
    r3_components = int(protocol["representations"]["R3"])
    folds = int(protocol["folds"])
    fit_kw = {"widths": widths, "dropout": float(protocol["dropout"]), "batch_size": int(protocol["batch_size"]), "epochs": int(protocol["max_epochs"]), "patience": int(protocol["patience"]), "device": device}
    for representation in ("R1", "R2", "R3"):
        x, xt = inputs(train, representation), inputs(test, representation)
        scores = {}
        for lr in protocol["learning_rates"]:
            for wd in protocol["weight_decays"]:
                fold_scores, best_epochs = [], []
                for fold, (ti, vi) in enumerate(GroupKFold(folds).split(x, train["y"], groups), start=1):
                    a, b = transform(x[ti], x[vi], representation, r3_components=r3_components)
                    _, score, best_epoch = fit_mlp(a, train["y"][ti], b, train["y"][vi], seed=seed + fold, lr=lr, weight_decay=wd, **fit_kw)
                    fold_scores.append(score)
                    best_epochs.append(best_epoch)
                    print(json.dumps({"seed": seed, "representation": representation, "lr": lr, "weight_decay": wd, "fold": fold, "macro_f1": score, "best_epoch": best_epoch}), flush=True)
                scores[(lr, wd)] = (float(np.mean(fold_scores)), int(np.median(best_epochs)))
        lr, wd = max(scores, key=lambda hp: scores[hp][0])
        epochs = scores[(lr, wd)][1]
        a, b = transform(x, xt, representation, r3_components=r3_components)
        model = train_fixed(a, train["y"], seed=seed, widths=widths, lr=lr, weight_decay=wd, epochs=epochs, device=device, dropout=float(protocol["dropout"]), batch_size=int(protocol["batch_size"]))
        model.eval()
        start = time.perf_counter()
        with torch.no_grad():
            pred = model(torch.as_tensor(b, dtype=torch.float32, device=device)).argmax(1).cpu().numpy()
        latency = (time.perf_counter() - start) / len(pred)
        predictions[representation] = pred.tolist()
        rows.append({"seed": seed, "representation": representation, "learning_rate": lr, "weight_decay": wd, "epochs": epochs, "cv_macro_f1": scores[(lr, wd)][0], "test_macro_f1": float(f1_score(test["y"], pred, average="macro")), "test_accuracy": float(accuracy_score(test["y"], pred)), "per_class_recall": recall_score(test["y"], pred, average=None).tolist(), "confusion_matrix": confusion_matrix(test["y"], pred).tolist(), "model_seconds_per_window": latency, "device": device})
        print(json.dumps(rows[-1]), flush=True)
    return {"seed": seed, "rows": rows, "test_subjects": test["subjects"].tolist(), "test_labels": test["y"].tolist(), "predictions": predictions}


if __name__ == "__main__":
    protocol = load_protocol()
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=protocol["seeds"])
    args = parser.parse_args()
    out = Path("reports/results")
    out.mkdir(parents=True, exist_ok=True)
    for seed in args.seeds:
        result = run(seed, protocol=protocol)
        (out / f"clean_seed_{seed}.json").write_text(json.dumps(result, indent=2))
