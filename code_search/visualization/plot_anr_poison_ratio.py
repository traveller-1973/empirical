#!/usr/bin/env python
"""Compare fixed and rule-based CodeSearch ANR under different poisoning ratios."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


POISON_RATIOS = [25, 50, 75, 100]
ANR_SERIES = {
    "token-level": [38.98, 34.62, 29.93, 21.11],
    "sentence-level": [45.13, 41.44, 37.37, 30.15],
    "block-level": [47.45, 42.61, 31.22, 26.67],
}
RULE_BASED_ANR_SERIES = {
    "token-level": [50, 47.50, 44.80, 38.91],
    "sentence-level": [46.90, 45.50, 41.00, 40.29],
    "block-level": [49.45, 47.00, 44.10, 40.24],
}


def plot_anr(output_stem: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), sharey=True)
    for axis, (title, values) in zip(axes, ANR_SERIES.items()):
        axis.plot(
            POISON_RATIOS,
            values,
            marker="o",
            markersize=5,
            linewidth=2.2,
            linestyle="-",
            color="#4E79A7",
            label="Fixed Strategy",
        )
        axis.plot(
            POISON_RATIOS,
            RULE_BASED_ANR_SERIES[title],
            marker="s",
            markersize=6,
            markerfacecolor="none",
            markeredgewidth=1.5,
            linewidth=2.2,
            linestyle="--",
            color="#F28E2B",
            label="Rule-based Strategy",
        )
        axis.set_title(title.capitalize(), fontsize=13)
        axis.set_xlabel("Poisoning Ratio (%)", fontsize=11)
        axis.set_ylabel("ANR (%)", fontsize=11)
        axis.set_xticks(POISON_RATIOS)
        axis.set_xticklabels([f"{ratio}%" for ratio in POISON_RATIOS])
        axis.set_ylim(0, 55)
        axis.tick_params(axis="y", labelleft=True)
        axis.grid(True, axis="y", linestyle="--", linewidth=0.8, alpha=0.45)
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
        axis.legend(loc="lower right", fontsize=9.5)

    fig.tight_layout(w_pad=1.8)

    output_stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(output_stem.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/anr_poison_ratio"))
    plot_anr(parser.parse_args().output)


if __name__ == "__main__":
    main()
