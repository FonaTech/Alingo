#!/usr/bin/env python3
"""Render the release evaluation figure directly from the checked-in reports."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    endpoint = json.loads(
        (ROOT / "models/turn-endpoint-multilingual-evaluation.json").read_text()
    )["headline"]["test"]
    overlap = json.loads((ROOT / "models/meeting-hybrid-evaluation.json").read_text())["overlap"][
        "cases"
    ]
    labels = ("Balanced\naccuracy", "End recall", "False preview\nrate")

    with plt.rc_context(
        {
            "font.size": 8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "svg.hashsalt": "alingo-evaluation",
            "savefig.facecolor": "white",
        }
    ):
        fig, (left, right) = plt.subplots(
            1, 2, figsize=(7.1, 2.85), width_ratios=(1.25, 1), layout="constrained"
        )
        x = np.arange(len(labels))
        for offset, key, label, color in (
            (-0.18, "original", "Original", "#8d969a"),
            (0.18, "multilingual_fusion", "Fusion", "#176b87"),
        ):
            row = endpoint[key]
            recall = row["ends_previewed"] / row["turn_ends"]
            false_rate = row["continues_previewed"] / row["continues"]
            values = [50 * (1 + recall - false_rate), 100 * recall, 100 * false_rate]
            bars = left.bar(x + offset, values, width=0.32, color=color, label=label)
            left.bar_label(bars, fmt="%.1f", padding=2, fontsize=7)
        left.set_xticks(x, labels)
        left.set(ylim=(0, 85), ylabel="Held-out metric (%)")
        left.set_title("a   Endpoint prediction", loc="left", fontweight="bold")
        left.legend(frameon=False, ncols=2, fontsize=7, loc="upper right")

        counts = (2, 3, 4)
        cases_by_count = [[r for r in overlap if r["sources"] == count] for count in counts]
        matched = [
            sum(r["distinct_reference_matches"] == count for r in rows)
            for count, rows in zip(counts, cases_by_count, strict=True)
        ]
        bars = right.bar(
            counts, matched, width=0.52, color="#dfecd8", edgecolor="#4c6d3b", hatch="///"
        )
        labels = [f"{n}/{len(rows)}" for n, rows in zip(matched, cases_by_count, strict=True)]
        right.bar_label(bars, labels=labels, padding=3, fontsize=8)
        right.set(xticks=counts, yticks=range(4), ylim=(0, 3.7))
        right.set(xlabel="Voices in controlled mixture", ylabel="Fully matched cases")
        right.set_title("b   Overlapping speech", loc="left", fontweight="bold")
        for axis in (left, right):
            axis.set_axisbelow(True)
            axis.grid(axis="y", color="#dfe5e7", linewidth=0.7)
        output = ROOT / "docs/assets/evaluation.svg"
        fig.savefig(output, metadata={"Date": None})
        lines = output.read_text(encoding="utf-8").splitlines()
        output.write_text("\n".join(line.rstrip() for line in lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
