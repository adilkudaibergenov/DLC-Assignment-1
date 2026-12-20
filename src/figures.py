"""Regenerate the notebook figures from small, reviewable CSV tables."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
from .prepare import OUT

COLORS = {"MLP": "#006C71", "HistGB": "#C75426", "Logistic": "#41589C"}
INK = "#172E40"
plt.rcParams.update({"figure.facecolor": "white", "text.color": INK,
                     "axes.labelcolor": INK, "axes.titleweight": "bold",
                     "font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#BFCFD5", "xtick.color": INK, "ytick.color": INK})


# Save plots for both notebook display and offline review, then release the figure.
def finish(fig, name):
    fig.tight_layout(pad=1.5)
    fig.savefig(OUT / (name + ".png"), dpi=155, bbox_inches="tight")
    plt.close(fig)


def distributions():
    """A log scale keeps the smallest rare classes readable."""
    raw = pd.read_csv(OUT / "raw_classes.csv", index_col=0).total
    sample = pd.read_csv(OUT / "classes.csv", index_col=0)
    raw = raw.sort_values()
    # Align both series by label before drawing the change in class support.
    used = sample.sum(axis=1).reindex(raw.index)
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.hlines(raw.index, used, raw, color="#9CAEB7", linewidth=2)
    ax.scatter(raw, raw.index, s=65, color="#D76032", label="Original rows")
    ax.scatter(used, raw.index, s=35, color="#006C71", label="Benchmark")
    ax.set_xscale("log")
    ax.set_xlabel("Flows per class  ·  logarithmic scale")
    ax.set_title("How repeated flow patterns affect class support", loc="left", pad=15)
    ax.legend(frameon=False, loc="lower right")
    ax.grid(axis="x", alpha=.2)
    finish(fig, "support")


def learning():
    history = pd.read_csv(OUT / "history.csv")
    trials = pd.read_csv(OUT / "validation.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for color, (_, row) in zip(COLORS.values(), trials[(trials.model == "MLP") & trials.selected].iterrows()):
        # Seed 42 has several trials. Match both the seed and the selected hyperparameters.
        h = history[(history.seed == row.seed) & (history.config == row.config)]
        for ax, metric, title in zip(axes, ["train_bce", "val_ap"], ["Weighted training loss", "Validation average precision"]):
            ax.plot(h.epoch, h[metric], ".-", label=str(row.seed), color=color)
            ax.set(xlabel="Epoch", title=title)
            ax.grid(axis="y", alpha=.2)
        # The open circle marks the best validation epoch restored for this seed.
        axes[1].scatter(row.best_epoch, row.val_ap, facecolor="white", edgecolor=color, s=80, lw=2, zorder=4)
    axes[0].legend(title="Seed", frameon=False)
    finish(fig, "learning")


def performance():
    runs = pd.read_csv(OUT / "runs.csv")
    pr = pd.read_csv(OUT / "pr.csv")
    slices = pd.read_csv(OUT / "slices.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    ax, bx = axes
    for i, (name, color) in enumerate(COLORS.items()):
        # Curves and markers use seed 42. The bars average the three frozen decisions.
        r = pr[pr.model == name]
        ax.plot(r.recall, r.precision, label=name, color=color, lw=2)
        m = runs[(runs.model == name) & (runs.seed == 42)].iloc[0]
        # The logistic marker at (0, 0) encodes no alerts. Precision there is undefined.
        ax.scatter(m.recall, m.precision, edgecolor="white", color=color, s=65, zorder=5)
        y = [m.prevalence for _ in range(2)]
        for j, g in enumerate(["PortScan", "DDos"]):
            # Average within a capture so the more frequent DDoS flows do not hide missed scans.
            sub = slices[(slices.model == name) & (slices.capture == g)]
            y[j] = sub.recall.mean()
        bx.bar(np.arange(2) + (i-1)*.24, y, .22, color=color, label=name)
    # The attack share gives the reference precision for random ranking.
    ax.axhline(runs.prevalence.iloc[0], ls="--", lw=1, color=INK, label="Attack share")
    ax.set(title="Test precision–recall  ·  seed 42", xlabel="Recall", ylabel="Precision",
           xlim=(-.025, 1.025), ylim=(-.025, 1.05))
    ax.legend(loc="lower left", frameon=False, fontsize=9)
    bx.set(xticks=[0, 1], xticklabels=["PortScan capture", "DDoS capture"],
           title="Mean recall at frozen thresholds", ylim=(0, 1.15))
    bx.yaxis.set_major_formatter(PercentFormatter(1))
    bx.legend(loc="upper center", ncol=3, frameon=False, fontsize=9)
    finish(fig, "performance")


def confusion():
    runs = pd.read_csv(OUT / "runs.csv")
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.7))
    for ax, name in zip(axes, COLORS):
        r = runs[(runs.model == name) & (runs.seed == 42)].iloc[0]
        # Rows are actual classes and columns are predictions, both in benign/attack order.
        matrix = r[["tn", "fp", "fn", "tp"]].to_numpy(dtype=int).reshape(2, 2)
        # Divide each row by its own support. The off-diagonal entries are FPR and miss rate.
        norm = matrix / matrix.sum(axis=1, keepdims=True)
        ax.imshow(norm, vmin=0, vmax=1, cmap="Blues")
        for (i, j), val in np.ndenumerate(matrix):
            ax.text(j, i, f"{val:,}\n{norm[i, j]:.2%}", ha="center", va="center",
                    color="white" if norm[i, j] > .52 else INK)
        ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["Benign", "Attack"],
               yticklabels=["Benign", "Attack"], title=name, xlabel="Predicted")
    axes[0].set_ylabel("Actual")
    finish(fig, "confusion")


if __name__ == "__main__":
    distributions()
    learning()
    performance()
    confusion()
