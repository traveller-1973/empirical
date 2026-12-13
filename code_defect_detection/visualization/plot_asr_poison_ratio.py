#!/usr/bin/env python
"""Compare fixed and rule-based ASR under different poisoning ratios."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


POISON_RATIOS = [1, 2, 3, 4, 5, 6]
ASR_SERIES = {
    "token-level": [30.95, 62.55, 84.18, 87.69, 89.52, 89.92],
    "sentence-level": [83.62, 94.80, 100.00, 100.00, 100.00, 100],
    "block-level": [75.25, 80.34, 84.74, 84.87, 86.53,86.93 ],
}
RULE_BASED_ASR_SERIES = {
    "token-level": [5.34, 10.46, 26.38, 35.75, 39.63, 41.35],
    "sentence-level": [76.62, 83.34, 88.45, 97.46, 100.00, 100.00],
    "block-level": [59.00, 67.50, 81.50, 84.80, 85.49, 85.30],
}


def plot_asr(output_stem: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), sharey=True)
    for axis, (title, values) in zip(axes, ASR_SERIES.items()):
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
            RULE_BASED_ASR_SERIES[title],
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
        axis.set_ylabel("ASR (%)", fontsize=11)
        axis.set_xticks(POISON_RATIOS)
        axis.set_xticklabels([f"{ratio}%" for ratio in POISON_RATIOS])
        axis.set_ylim(0, 105)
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
    parser.add_argument("--output", type=Path, default=Path("outputs/asr_poison_ratio"))
    plot_asr(parser.parse_args().output)


if __name__ == "__main__":
    main()
