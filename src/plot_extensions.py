import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

COLORS = {
    "R1": "#7895b2",
    "R3": "#c39b5f",
    "BiLSTM": "#8b6aa8",
    "CNN1D": "#d97757",
    "R2": "#447c69",
    "LR": "#4c6a92",
    "SVM_RBF": "#2c4875",
}


def plot_extensions(res_dir=Path("reports/results"), fig_dir=Path("reports/figures")):
    fig_dir.mkdir(parents=True, exist_ok=True)
    ext = json.loads((res_dir / "extensions_summary.json").read_text())

    order = ("R1", "R3", "BiLSTM", "CNN1D", "R2", "LR", "SVM_RBF")
    labels = ("R1\n(MLP)", "R3\n(PCA-64)", "BiLSTM\n(Raw)", "CNN1D\n(Raw)", "R2\n(561 UCI)", "LR\n(561 UCI)", "SVM RBF\n(561 UCI)")
    means = [ext["summary"][k]["macro_f1_mean"] for k in order]
    lows = [ext["summary"][k]["macro_f1_mean"] - ext["bootstrap"]["macro_f1_ci95"][k][0] for k in order]
    highs = [ext["bootstrap"]["macro_f1_ci95"][k][1] - ext["summary"][k]["macro_f1_mean"] for k in order]

    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    bars = ax.bar(range(len(order)), means, color=[COLORS[k] for k in order], alpha=0.9)
    ax.errorbar(range(len(order)), means, yerr=[lows, highs], fmt="none", ecolor="#222222", capsize=4, linewidth=1.2)
    for bar, m in zip(bars, means):
        ax.text(bar.get_x() + bar.get_width() / 2, m + 0.002, f"{m:.3f}", ha="center", va="bottom", fontsize=8.5)
    ax.set(xticks=range(len(order)), xticklabels=labels, ylabel="Test Macro-F1", ylim=(0.80, 1.00), title="Model Comparison with 95% Subject-Bootstrap CI (9 test subjects)")
    fig.tight_layout()
    fig.savefig(fig_dir / "model_comparison_ci.png", dpi=180)
    plt.close(fig)

    acts = ("Walk", "Upstairs", "Downstairs", "Sit", "Stand", "Lie")
    models = ("R1", "BiLSTM", "CNN1D", "R2")
    x = np.arange(len(acts))
    w = 0.2
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for i, m in enumerate(models):
        vals = [v * 100 for v in ext["activity_recall"][m]]
        ax.bar(x + (i - 1.5) * w, vals, width=w, label=m, color=COLORS[m])
    ax.set(xticks=x, xticklabels=acts, ylabel="Recall (%)", ylim=(65, 103), title="Per-Activity Recall across 20 GPU Seeds")
    ax.legend(ncol=4, loc="lower right")
    fig.tight_layout()
    fig.savefig(fig_dir / "activity_recall_comparison.png", dpi=180)
    plt.close(fig)

    corr = json.loads((res_dir / "corruption_summary.json").read_text())["summary"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharey=True)
    panels = (
        ("noise", [0, 0.1, 0.25, 0.5, 1.0], "Gaussian noise (σ / channel std)", "Noise level"),
        ("dropout", [0, 1, 2, 3], "Channel dropout (dropped channels)", "Dropped channels"),
        ("sampling", [50, 25, 12.5], "Downsampling (Hz)", "Sampling rate (Hz)"),
    )
    for ax, (kind, xs, title, xlabel) in zip(axes, panels):
        for m in ("R1", "BiLSTM", "CNN1D"):
            ys, errs = [], []
            for sev in xs:
                k = "clean" if (sev == 0 or sev == 50) else kind
                s = 0 if k == "clean" else sev
                row = next(r for r in corr if r["model"] == m and r["kind"] == k and r["severity"] == s)
                ys.append(row["macro_f1_mean"])
                errs.append(row["macro_f1_sd"])
            ax.errorbar(range(len(xs)), ys, yerr=errs, marker="o", capsize=3, label=m, color=COLORS[m])
        ax.set(xticks=range(len(xs)), xticklabels=[str(v) for v in xs], title=title, xlabel=xlabel, ylim=(0.35, 1.0))
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("Test Macro-F1 (10 seeds)")
    axes[0].legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(fig_dir / "corruption_robustness.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    plot_extensions()
