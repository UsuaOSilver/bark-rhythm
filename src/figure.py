"""One figure for the whole loop. Usage: python src/figure.py results"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

INK, GREY, GREEN = "#1F1F1F", "#A3A3A3", "#4F7A3A"


def draw(results):
    r = Path(results)
    two, three = pd.read_csv(r / "round2/summary.csv").set_index("test"), pd.read_csv(r / "round3/summary.csv").set_index("version")
    cut, other = pd.read_csv(r / "round4/fair_cut.csv").set_index("limit_s"), pd.read_csv(r / "round4/other_dogs.csv").set_index("test")
    dogs2, dogs3 = pd.read_csv(r / "round2/by_dog.csv"), pd.read_csv(r / "round3/by_dog.csv")
    dogs4 = pd.read_csv(r / "round4/fair_cut_by_dog.csv")
    top = [("Round 2\ngaps alone", two.loc["gaps alone"], dogs2["gaps_alone"]),
           ("Round 3\nplus surprisal", three.loc["A"], dogs3["A"]),
           ("Round 4\nsame cut for all", cut.loc[0.5], dogs4["limit 0.5"])]
    low = [("First 10 dogs", other.iloc[0], None), ("Other dogs,\nonline videos", other.loc["other dogs, gaps alone (main)"], None)]

    plt.rcParams.update({"font.family": "sans-serif", "font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": INK, "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK})
    fig, axes = plt.subplots(2, 1, figsize=(5, 6.4), height_ratios=[3, 2], layout="constrained")
    for ax, rows, chance, title in ((axes[0], top, 1 / 3, "Alone, play or doorbell? (10 dogs)"),
                                    (axes[1], low, 1 / 2, "Play or doorbell?")):
        ax.axvline(chance, color=INK, lw=1, ls=(0, (4, 3)), zorder=1)
        for i, (_, s, dots) in enumerate(rows):
            y = len(rows) - 1 - i
            if dots is not None:
                v = dots.sort_values().to_numpy()
                ax.plot(v, [y - 0.2 - 0.09 * (k % 2) for k in range(len(v))], "o", ms=5, mfc="white", mec="#6B6B6B", mew=1, zorder=2)
            ax.plot([s["low"], s["high"]], [y + 0.1, y + 0.1], color=GREEN, lw=2.5, solid_capstyle="butt", zorder=3)
            ax.plot(s["mean"], y + 0.1, "o", ms=10, color=GREEN, zorder=4)
            near = abs(s["mean"] - chance) < 0.06          # keep the number off the guessing line
            ax.text(chance - 0.015 if near else s["mean"], y + 0.24, f"{s['mean']:.2f}", ha="right" if near else "center",
                    va="bottom", fontsize=11, fontweight="bold")
        ax.set_yticks(range(len(rows))[::-1], [n for n, _, _ in rows])
        ax.tick_params(axis="y", length=0)
        ax.set_ylim(-0.55, len(rows) - 0.3)
        ax.set_xlim(0, 1.0)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.set_title(title, loc="left", fontsize=12)
        ax.text(chance - 0.015, len(rows) - 0.36, "guessing", ha="right", va="top", fontsize=10)
    axes[0].text(1.0, 1.98 + 0.12, "small dots:\none dog each", ha="right", va="bottom", fontsize=10)
    axes[1].set_xlabel("Balanced accuracy, unheard dogs")
    return fig


if __name__ == "__main__":
    draw(sys.argv[1]).savefig(Path(sys.argv[1]) / "figure.png", dpi=250)
