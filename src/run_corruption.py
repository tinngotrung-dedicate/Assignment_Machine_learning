import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler

from src.har import corrupt, load_split
from src.models import train_fixed, train_fixed_bilstm, train_fixed_cnn1d
from src.run_bilstm import standardize_sequence
from src.run_clean import load_protocol
from src.run_cnn1d import standardize_channels

CONDITIONS = (
    ("clean", 0),
    ("noise", 0.1),
    ("noise", 0.25),
    ("noise", 0.5),
    ("noise", 1.0),
    ("dropout", 1),
    ("dropout", 2),
    ("dropout", 3),
    ("sampling", 25),
    ("sampling", 12.5),
)


def _predict(model, x, device):
    model.eval()
    with torch.no_grad():
        return model(torch.as_tensor(x, dtype=torch.float32, device=device)).argmax(1).cpu().numpy()


def run_corruption(seeds=range(42, 52), gpu_dir=Path("reports/clean20_gpu_cs3Tml/reports/results"), res_dir=Path("reports/results")):
    protocol = load_protocol()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train, test = load_split("train"), load_split("test")
    channel_std = train["signals"].std(axis=(0, 1))
    widths = tuple(protocol["hidden_layers"])
    dropout = float(protocol["dropout"])
    batch_size = int(protocol["batch_size"])

    x_tr_flat = train["signals"].reshape(len(train["y"]), -1)
    r1_scaler = StandardScaler().fit(x_tr_flat)
    x_tr_r1 = r1_scaler.transform(x_tr_flat).astype(np.float32)

    cnn_mean = train["signals"].mean(axis=(0, 1), keepdims=True)
    raw_std = train["signals"].std(axis=(0, 1), keepdims=True)
    cnn_std = np.where(raw_std > 0, raw_std, 1.0)
    x_tr_cnn, _ = standardize_channels(train["signals"], test["signals"])
    x_tr_lstm, _ = standardize_sequence(train["signals"], test["signals"])

    rows = []
    for seed in seeds:
        r1_row = next(r for r in json.loads((gpu_dir / f"clean_seed_{seed}.json").read_text())["rows"] if r["representation"] == "R1")
        cnn_row = json.loads((res_dir / f"cnn1d_seed_{seed}.json").read_text())["row"]
        lstm_row = json.loads((res_dir / f"bilstm_seed_{seed}.json").read_text())["row"]

        m_r1 = train_fixed(x_tr_r1, train["y"], seed=seed, widths=widths, lr=r1_row["learning_rate"], weight_decay=r1_row["weight_decay"], epochs=r1_row["epochs"], device=device, dropout=dropout, batch_size=batch_size)
        m_cnn = train_fixed_cnn1d(x_tr_cnn, train["y"], seed=seed, lr=cnn_row["learning_rate"], weight_decay=cnn_row["weight_decay"], epochs=cnn_row["epochs"], device=device, dropout=dropout, batch_size=batch_size)
        m_lstm = train_fixed_bilstm(x_tr_lstm, train["y"], seed=seed, lr=lstm_row["learning_rate"], weight_decay=lstm_row["weight_decay"], epochs=lstm_row["epochs"], device=device, dropout=dropout, batch_size=batch_size)

        for idx, (kind, severity) in enumerate(CONDITIONS):
            rng = np.random.default_rng(seed * 100 + idx)
            sig = test["signals"] if kind == "clean" else corrupt(test["signals"], kind, severity, rng, channel_std=channel_std)
            x_te_r1 = r1_scaler.transform(sig.reshape(len(sig), -1)).astype(np.float32)
            x_te_cnn = ((sig - cnn_mean) / cnn_std).transpose(0, 2, 1).astype(np.float32)
            x_te_lstm = ((sig - cnn_mean) / cnn_std).astype(np.float32)

            for name, pred in (
                ("R1", _predict(m_r1, x_te_r1, device)),
                ("CNN1D", _predict(m_cnn, x_te_cnn, device)),
                ("BiLSTM", _predict(m_lstm, x_te_lstm, device)),
            ):
                rows.append({
                    "seed": seed,
                    "model": name,
                    "kind": kind,
                    "severity": severity,
                    "macro_f1": float(f1_score(test["y"], pred, average="macro")),
                    "accuracy": float(accuracy_score(test["y"], pred)),
                })

    summary = []
    for name in ("R1", "CNN1D", "BiLSTM"):
        for kind, severity in CONDITIONS:
            m = [r for r in rows if r["model"] == name and r["kind"] == kind and r["severity"] == severity]
            f1s = [r["macro_f1"] for r in m]
            accs = [r["accuracy"] for r in m]
            summary.append({
                "model": name,
                "kind": kind,
                "severity": severity,
                "macro_f1_mean": float(np.mean(f1s)),
                "macro_f1_sd": float(np.std(f1s, ddof=1)),
                "accuracy_mean": float(np.mean(accs)),
                "accuracy_sd": float(np.std(accs, ddof=1)),
                "n": len(m),
            })

    out = {"seeds": list(seeds), "summary": summary, "rows": rows}
    (res_dir / "corruption_summary.json").write_text(json.dumps(out, indent=2))
    for kind, severity in CONDITIONS:
        vals = {s["model"]: s["macro_f1_mean"] for s in summary if s["kind"] == kind and s["severity"] == severity}
        print(f"{kind:8s} sev={str(severity):5s}  R1={vals['R1']:.4f}  CNN1D={vals['CNN1D']:.4f}  BiLSTM={vals['BiLSTM']:.4f}")
    return out


if __name__ == "__main__":
    run_corruption()
