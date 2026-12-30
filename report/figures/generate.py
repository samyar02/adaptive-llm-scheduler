"""Draw explanatory figures for the Persian Phase 1 report; no benchmark data."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np


OUTPUT = Path(__file__).parent
FONTS = OUTPUT.parent / "fonts"
for weight in ("Regular", "Bold"):
    font_manager.fontManager.addfont(str(FONTS / f"Vazirmatn-{weight}.ttf"))
plt.rcParams["font.family"] = font_manager.FontProperties(
    fname=str(FONTS / "Vazirmatn-Regular.ttf")
).get_name()


def architecture():
    fig, ax = plt.subplots(figsize=(12, 2.8))
    fig.patch.set_facecolor("white")
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 2.8)
    ax.axis("off")
    boxes = [
        ("Pinned data", "calibration and\nevaluation"),
        ("CPU backend", "one option\nper run"),
        ("Profiling", "time, quality\nand RSS"),
        ("Report", "figures and\nbundle"),
    ]
    for index, (title, subtitle) in enumerate(boxes):
        x = 0.25 + 3.0 * index
        ax.add_patch(FancyBboxPatch((x, 0.75), 2.55, 1.5,
                                    boxstyle="round,pad=0.08,rounding_size=0.08",
                                    linewidth=1.4, edgecolor="black", facecolor="#f2f2f2"))
        ax.text(x + 1.275, 1.78, title, ha="center", va="center",
                fontsize=11.5, fontweight="bold", color="black")
        ax.text(x + 1.275, 1.25, subtitle, ha="center", va="center",
                fontsize=10.5, color="black", linespacing=1.35)
        if index < len(boxes) - 1:
            ax.add_patch(FancyArrowPatch((x + 2.62, 1.5), (x + 2.94, 1.5),
                                         arrowstyle="-|>", mutation_scale=13,
                                         linewidth=1.3, color="black"))
    fig.savefig(OUTPUT / "pipeline.png", dpi=220, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def attention():
    positions = np.arange(8)
    full = positions[:, None] >= positions[None, :]
    window = full & ((positions[:, None] - positions[None, :]) < 3)
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.9), constrained_layout=True)
    for ax, matrix, title in zip(axes, (full, window),
                                  ("Full causal attention", "Sliding window (W = 3)")):
        ax.imshow(matrix, cmap="Greys", vmin=0, vmax=1, interpolation="nearest")
        ax.set_title(title, fontsize=11)
        ax.set_xticks(positions, positions + 1, fontsize=8)
        ax.set_yticks(positions, positions + 1, fontsize=8)
        ax.set_xlabel("Key token", fontsize=9)
        ax.set_ylabel("Query token", fontsize=9)
        ax.set_xticks(np.arange(-.5, 8, 1), minor=True)
        ax.set_yticks(np.arange(-.5, 8, 1), minor=True)
        ax.grid(which="minor", color="#aaaaaa", linewidth=.5)
        ax.tick_params(which="minor", bottom=False, left=False)
    fig.savefig(OUTPUT / "attention-window.png", dpi=220,
                bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def early_exit():
    fig, ax = plt.subplots(figsize=(11, 3.1))
    fig.patch.set_facecolor("white")
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 3.1)
    ax.axis("off")

    def box(x, y, width, label, subtitle):
        ax.add_patch(FancyBboxPatch((x, y), width, .9,
                                    boxstyle="round,pad=0.05,rounding_size=0.06",
                                    linewidth=1.25, edgecolor="black", facecolor="#f2f2f2"))
        ax.text(x + width / 2, y + .58, label, ha="center", va="center",
                fontsize=11.5, fontweight="bold")
        ax.text(x + width / 2, y + .25, subtitle, ha="center", va="center",
                fontsize=10)

    box(.2, 1.1, 2.2, "Two depths", "layers d and d + 1")
    box(3.2, 1.1, 2.45, "Quality check", "same token + confidence")
    box(6.9, 1.95, 3.5, "Exit early", "return selected token")
    box(6.9, .25, 3.5, "Run full model", "rebuild cache for prefix")
    ax.add_patch(FancyArrowPatch((2.45, 1.55), (3.12, 1.55),
                                 arrowstyle="-|>", mutation_scale=13, linewidth=1.3))
    ax.add_patch(FancyArrowPatch((5.7, 1.55), (6.82, 2.35),
                                 arrowstyle="-|>", mutation_scale=13, linewidth=1.3))
    ax.add_patch(FancyArrowPatch((5.7, 1.55), (6.82, .7),
                                 arrowstyle="-|>", mutation_scale=13, linewidth=1.3))
    ax.text(6.22, 2.12, "pass", fontsize=9, ha="center")
    ax.text(6.22, .93, "fail", fontsize=9, ha="center")
    fig.savefig(OUTPUT / "early-exit.png", dpi=220,
                bbox_inches="tight", pad_inches=.08)
    plt.close(fig)


def tradeoff():
    fig, ax = plt.subplots(figsize=(8.5, 3.3))
    fig.patch.set_facecolor("white")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("Response time", fontsize=11)
    ax.set_ylabel("Output quality", fontsize=11)
    ax.spines[["top", "right"]].set_visible(False)
    ax.axvspan(0, .55, ymin=.56, ymax=1, color="#e6e6e6", zorder=0)
    ax.axvline(.55, color="black", linestyle="--", linewidth=1)
    ax.axhline(.56, color="black", linestyle=":", linewidth=1)
    ax.text(.56, .10, "deadline", fontsize=9, rotation=90, va="center")
    ax.text(.72, .58, "quality floor", fontsize=9, va="bottom")
    ax.text(.27, .82, "target region", fontsize=11, ha="center", fontweight="bold")
    ax.annotate("", xy=(.38, .39), xytext=(.78, .82),
                arrowprops={"arrowstyle": "-|>", "lw": 1.6})
    ax.text(.79, .83, "more computation", fontsize=9, ha="center")
    ax.text(.31, .33, "more approximation", fontsize=9, ha="center")
    fig.savefig(OUTPUT / "tradeoff.png", dpi=220,
                bbox_inches="tight", pad_inches=.10)
    plt.close(fig)


if __name__ == "__main__":
    architecture()
    attention()
    early_exit()
    tradeoff()
