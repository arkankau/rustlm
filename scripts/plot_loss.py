"""Plots the loss curves written by `train` (train_log.csv + eval_log.csv).

    pip install matplotlib
    python scripts/plot_loss.py checkpoints/shakespeare        # -> checkpoints/shakespeare/loss_curve.png
"""

import csv
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

TRAIN = "#257de0"  # categorical slot 1 (blue)
VAL = "#f47230"  # categorical slot 2 (orange)
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"


def read_csv(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def main():
    run = sys.argv[1] if len(sys.argv) > 1 else "checkpoints/shakespeare"
    steps = read_csv(os.path.join(run, "train_log.csv"))
    evals = read_csv(os.path.join(run, "eval_log.csv"))

    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=200)
    fig.patch.set_facecolor("white")

    # Per-step training loss: noisy, so drawn faint behind the evaluation lines.
    ax.plot([int(r["step"]) for r in steps], [float(r["loss"]) for r in steps],
            color=TRAIN, alpha=0.25, linewidth=1, zorder=1, label="train (each step)")

    es = [int(r["step"]) for r in evals]
    for key, color, label in [("train_loss", TRAIN, "train"), ("val_loss", VAL, "validation")]:
        ys = [float(r[key]) for r in evals]
        ax.plot(es, ys, color=color, linewidth=2, marker="o", markersize=4.5,
                markeredgecolor="white", markeredgewidth=1, label=f"{label} (eval)", zorder=3)
        # Direct label at the end of the line, in text ink, with the final value.
        ax.annotate(f"{label} {ys[-1]:.3f}", xy=(es[-1], ys[-1]), xytext=(8, 0), textcoords="offset points",
                    va="center", fontsize=9, color=TEXT)

    ax.set_xlabel("optimizer step", color=TEXT_2, fontsize=9)
    ax.set_ylabel("cross-entropy loss (nats / char)", color=TEXT_2, fontsize=9)
    ax.set_title("Shakespeare character model: loss during training", loc="left", color=TEXT, fontsize=11)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_2, labelsize=8, length=0)
    ax.set_xlim(0, max(es) * 1.13)  # room for the end labels
    ax.legend(frameon=False, fontsize=8, labelcolor=TEXT, loc="upper right")

    out = os.path.join(run, "loss_curve.png")
    fig.tight_layout()
    fig.savefig(out)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
