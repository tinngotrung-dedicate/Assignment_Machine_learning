import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def plot(folder=Path("reports/results")):
    plt.rcParams.update({"font.size": 10.5, "axes.titlesize": 11.5, "axes.labelsize": 10.5, "xtick.labelsize": 9.5, "ytick.labelsize": 9.5, "legend.fontsize": 9.5})
    runs = [json.loads(path.read_text()) for path in sorted(folder.glob("clean_seed_*.json"))]
    if len(runs) != 10:
        raise ValueError(f"Expected ten clean seeds, got {len(runs)}")
    names = ("R1", "R2", "R3")
    scores = [[next(row["test_macro_f1"] for row in run["rows"] if row["representation"] == name) for run in runs] for name in names]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(names, [np.mean(s) for s in scores], yerr=[np.std(s, ddof=1) for s in scores], capsize=5, color=("#7895b2", "#447c69", "#c39b5f"))
    ax.set(ylabel="Test Macro-F1", ylim=(0.85, 1.0), title="Clean subject-disjoint evaluation (10 seeds)")
    fig.tight_layout()
    fig.savefig("reports/figures/clean_macro_f1.png", dpi=180)
    plt.close(fig)

    matrix = np.mean([np.asarray(next(row["confusion_matrix"] for row in run["rows"] if row["representation"] == "R2")) for run in runs], axis=0)
    row_sums = matrix.sum(axis=1, keepdims=True)
    matrix = matrix / row_sums
    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    image = ax.imshow(matrix, cmap="Blues", vmin=0, vmax=1)
    for i in range(6):
        for j in range(6):
            val = matrix[i, j] * 100
            if val >= 0.5:
                ax.text(j, i, f"{val:.1f}%", ha="center", va="center", fontsize=8.5, color="white" if matrix[i, j] > 0.55 else "#1a1a1a")
    ax.set(xticks=range(6), yticks=range(6), xticklabels=("Walk", "Upstairs", "Downstairs", "Sit", "Stand", "Lie"), yticklabels=("Walk", "Upstairs", "Downstairs", "Sit", "Stand", "Lie"), xlabel="Predicted", ylabel="Actual", title="R2 mean row-normalized confusion matrix")
    plt.setp(ax.get_xticklabels(), rotation=35, ha="right", rotation_mode="anchor")
    fig.colorbar(image, ax=ax, label="Recall")
    fig.tight_layout()
    fig.savefig("reports/figures/r2_confusion.png", dpi=180)
    plt.close(fig)

    aux = json.loads((folder / "aux_summary.json").read_text())
    fig, ax = plt.subplots(figsize=(6, 4))
    for rep, color in (("R1", "#7895b2"), ("R2", "#447c69")):
        rows = sorted([r for r in aux if r["kind"] == "low_data" and r["representation"] == rep], key=lambda r: r["fraction"])
        ax.errorbar([r["fraction"] * 100 for r in rows], [r["macro_f1_mean"] for r in rows], yerr=[r["macro_f1_sd"] for r in rows], marker="o", capsize=4, label=rep, color=color)
    ax.set(xlabel="Training windows (%)", ylabel="Test Macro-F1", ylim=(0.75, 1.0), title="Low-data results (10 seeds)")
    ax.legend()
    fig.tight_layout()
    fig.savefig("reports/figures/low_data.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    for rep, color in (("R1", "#7895b2"), ("R2", "#447c69")):
        rows = sorted([r for r in aux if r["kind"] == "depth" and r["representation"] == rep], key=lambda r: r["depth"])
        ax.errorbar([r["depth"] for r in rows], [r["macro_f1_mean"] for r in rows], yerr=[r["macro_f1_sd"] for r in rows], marker="o", capsize=4, label=rep, color=color)
    ax.set(xlabel="Hidden layers", ylabel="Test Macro-F1", ylim=(0.8, 1.0), xticks=(1, 2, 3, 5), title="MLP depth (10 seeds)")
    ax.legend()
    fig.tight_layout()
    fig.savefig("reports/figures/depth.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    Path("reports/figures").mkdir(parents=True, exist_ok=True)
    plot()
