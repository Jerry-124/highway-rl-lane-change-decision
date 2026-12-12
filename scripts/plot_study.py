"""Plot paired success and volume effects from the study's exported CSV."""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt


def plot(directory: Path):
    with (directory / "paired.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    comparators = {
        "legacy": "PPO, original reward",
        "maskable-ppo": "Frozen v1.0.0 PPO",
        "mask-priority": "Mask priority",
        "margin-priority": "Margin priority",
    }
    groups = [
        ("test", "Previous test", "#6C7895"),
        ("confirmation", "Confirmation", "#007969"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.7), sharey=True)
    fig.subplots_adjust(left=0.21, right=0.975, bottom=0.21, top=0.72, wspace=0.13)
    fig.text(
        0.03,
        0.90,
        "How the new PPO policy changes passing behavior",
        fontsize=17,
        weight="bold",
        color="#172F45",
    )
    fields = [
        ("success_pp", "Success rate (percentage points)", 1.0),
        ("passes_per_episode", "Completed passes per 100 episodes", 100.0),
    ]
    for ax, (metric, title, scale) in zip(axes, fields):
        ax.set_title(
            title, fontsize=11, loc="left", color="#172F45", weight="bold", pad=10
        )
        ax.axvline(0, color="#263C52", lw=1, zorder=2)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#E4EAF0", linewidth=0.8)
        for j, (split, label, color) in enumerate(groups):
            for i, key in enumerate(comparators):
                data = next(
                    r
                    for r in rows
                    if r["split"] == split
                    and r["comparator"] == key
                    and r["metric"] == metric
                )
                center, lo, hi = [
                    float(data[k]) * scale for k in ("delta", "lower95", "upper95")
                ]
                y = i + 0.13 * (2 * j - 1)
                ax.hlines(y, lo, hi, color=color, lw=1.9, zorder=3)
                ax.plot(
                    center,
                    y,
                    "o" if j else "s",
                    ms=7,
                    color=color,
                    markeredgecolor="white",
                    markeredgewidth=0.8,
                    label=label if i == 0 else None,
                    zorder=4,
                )
        ax.set_yticks(range(4), list(comparators.values()))
        ax.set_ylim(3.5, -0.5)
        ax.tick_params(length=0, pad=7, colors="#324C62")
        ax.spines[:].set_visible(False)
        ax.margins(x=0.08)
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="upper left",
        bbox_to_anchor=(0.019, 0.882),
        ncol=2,
        frameon=False,
        handletextpad=0.2,
        columnspacing=1.5,
    )
    fig.text(
        0.03,
        0.055,
        "Points show the new policy minus each comparator. Lines show 95% paired bootstrap intervals.",
        fontsize=10,
        color="#435971",
    )
    fig.savefig(directory / "paired.png", dpi=160, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "directory", type=Path, nargs="?", default=Path("results/paired_reproduction")
    )
    plot(parser.parse_args().directory)
