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
    plt.rcParams.update({"font.size": 10.5, "axes.titlesize": 11.5, "axes.labelsize": 10.5, "xtick.labelsize": 9.5, "ytick.labelsize": 9.5, "legend.fontsize": 9.5})
    ext = json.loads((res_dir / "extensions_summary.json").read_text())

    order = ("BiLSTM", "R1", "R3", "CNN1D", "R2", "LR", "SVM_RBF")
    labels = ("BiLSTM\n(Raw)", "R1\n(MLP)", "R3\n(PCA-64)", "CNN1D\n(Raw)", "R2\n(561 UCI)", "LR\n(561 UCI)", "SVM RBF\n(561 UCI)")
    means = [ext["summary"][k]["macro_f1_mean"] for k in order]
    lows = [ext["summary"][k]["macro_f1_mean"] - ext["bootstrap"]["macro_f1_ci95"][k][0] for k in order]
    highs = [ext["bootstrap"]["macro_f1_ci95"][k][1] - ext["summary"][k]["macro_f1_mean"] for k in order]

    # Dot-and-whisker plot for point estimates + 95% subject-bootstrap CIs
    fig, ax = plt.subplots(figsize=(8.8, 4.6))
    y_pos = np.arange(len(order))
    for i, k in enumerate(order):
        ax.errorbar(
            means[i], y_pos[i], xerr=[[lows[i]], [highs[i]]],
            fmt="o", markersize=8, capsize=5, elinewidth=2.0, capthick=1.6,
            color=COLORS[k], ecolor=COLORS[k],
        )
        ax.text(means[i], y_pos[i] + 0.22, f"{means[i]:.4f}", ha="center", va="bottom", fontsize=9.5, fontweight="bold", color="#222222")
    ax.set(yticks=y_pos, yticklabels=[lbl.replace("\n", " ") for lbl in labels], xlabel="Test Macro-F1 (mean and 95% subject-bootstrap CI)", xlim=(0.80, 0.99), ylim=(-0.6, len(order) - 0.3), title="Model Comparison with 95% Subject-Bootstrap CI (9 Test Subjects)")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(fig_dir / "model_comparison_ci.png", dpi=200)
    plt.close(fig)

    acts = ("Walk", "Upstairs", "Downstairs", "Sit", "Stand", "Lie")
    models = ("R1", "BiLSTM", "CNN1D", "R2")
    x = np.arange(len(acts))
    w = 0.2
    fig, ax = plt.subplots(figsize=(9.2, 4.6))
    for i, m in enumerate(models):
        vals = [v * 100 for v in ext["activity_recall"][m]]
        ax.bar(x + (i - 1.5) * w, vals, width=w, label=m, color=COLORS[m])
    ax.set(xticks=x, xticklabels=acts, ylabel="Recall (%)", ylim=(65, 103), title="Per-Activity Recall across 20 GPU Seeds")
    ax.legend(ncol=4, loc="lower right")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(fig_dir / "activity_recall_comparison.png", dpi=200)
    plt.close(fig)

    corr = json.loads((res_dir / "corruption_summary.json").read_text())["summary"]
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.4), sharey=True)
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
            ax.errorbar(range(len(xs)), ys, yerr=errs, marker="o", markersize=5.5, linewidth=1.8, capsize=3.5, label=m, color=COLORS[m])
        ax.set(xticks=range(len(xs)), xticklabels=[str(v) for v in xs], title=title, xlabel=xlabel, ylim=(0.35, 1.0))
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("Test Macro-F1 (10 seeds)")
    handles, lbls = axes[0].get_legend_handles_labels()
    fig.legend(handles, lbls, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.01))
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(fig_dir / "corruption_robustness.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    plot_extensions()
