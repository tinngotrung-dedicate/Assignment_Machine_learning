import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score
from sklearn.model_selection import GroupKFold

from src.har import load_split
from src.latency import measure
from src.models import fit_bilstm, train_fixed_bilstm
from src.run_clean import load_protocol


def standardize_sequence(train_signals, other_signals):
    mean = train_signals.mean(axis=(0, 1), keepdims=True)
    raw_std = train_signals.std(axis=(0, 1), keepdims=True)
    std = np.where(raw_std > 0, raw_std, 1.0)
    return ((train_signals - mean) / std).astype(np.float32), ((other_signals - mean) / std).astype(np.float32)


def run(seed, protocol=None):
    protocol = protocol or load_protocol()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train, test = load_split("train"), load_split("test")
    x, xt = train["signals"], test["signals"]
    groups = train["subjects"]
    folds = int(protocol["folds"])
    fit_kw = {
        "dropout": float(protocol["dropout"]),
        "batch_size": int(protocol["batch_size"]),
        "epochs": int(protocol["max_epochs"]),
        "patience": int(protocol["patience"]),
        "device": device,
    }
    scores = {}
    for lr in protocol["learning_rates"]:
        for wd in protocol["weight_decays"]:
            fold_scores, best_epochs = [], []
            for fold, (ti, vi) in enumerate(GroupKFold(folds).split(x, train["y"], groups), start=1):
                a, b = standardize_sequence(x[ti], x[vi])
                _, score, best_epoch = fit_bilstm(a, train["y"][ti], b, train["y"][vi], seed=seed + fold, lr=lr, weight_decay=wd, **fit_kw)
                fold_scores.append(score)
                best_epochs.append(best_epoch)
                print(json.dumps({"seed": seed, "model": "BiLSTM", "lr": lr, "weight_decay": wd, "fold": fold, "macro_f1": score, "best_epoch": best_epoch}), flush=True)
            scores[(lr, wd)] = (float(np.mean(fold_scores)), int(np.median(best_epochs)))
    lr, wd = max(scores, key=lambda hp: scores[hp][0])
    epochs = scores[(lr, wd)][1]
    a, b = standardize_sequence(x, xt)
    model = train_fixed_bilstm(a, train["y"], seed=seed, lr=lr, weight_decay=wd, epochs=epochs, device=device, dropout=fit_kw["dropout"], batch_size=fit_kw["batch_size"])
    model.eval()
    with torch.no_grad():
        pred = model(torch.as_tensor(b, dtype=torch.float32, device=device)).argmax(1).cpu().numpy()
    lat = measure(model, b, device)
    row = {
        "seed": seed,
        "model": "BiLSTM",
        "learning_rate": lr,
        "weight_decay": wd,
        "epochs": epochs,
        "cv_macro_f1": scores[(lr, wd)][0],
        "test_macro_f1": float(f1_score(test["y"], pred, average="macro")),
        "test_accuracy": float(accuracy_score(test["y"], pred)),
        "per_class_recall": recall_score(test["y"], pred, average=None).tolist(),
        "confusion_matrix": confusion_matrix(test["y"], pred).tolist(),
        "parameters": sum(p.numel() for p in model.parameters()),
        "device": device,
        **lat,
    }
    print(json.dumps(row), flush=True)
    return {"seed": seed, "row": row, "test_subjects": test["subjects"].tolist(), "test_labels": test["y"].tolist(), "predictions": pred.tolist()}


if __name__ == "__main__":
    protocol = load_protocol()
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(42, 62)))
    parser.add_argument("--out-dir", type=Path, default=Path("reports/results"))
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for seed in args.seeds:
        result = run(seed, protocol=protocol)
        (args.out_dir / f"bilstm_seed_{seed}.json").write_text(json.dumps(result, indent=2))
