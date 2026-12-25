"""Draw the two figures of docs/validation/network-1/README.md from pieces.csv.

length.svg       the share of samples with a date, by the number of rings
probability.svg  how often the engine is right when it states a probability
"""

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter
from scipy.stats import beta
from validate_network import RESULTS, off_by

SURFACE, INK, SOFT, GRID = "#ffffff", "#191919", "#666666", "#e4e4e4"
DARK, LIGHT = "#1b64be", "#84b9f3"
LENGTHS = {
    "50–64": (50, 64),
    "65–79": (65, 79),
    "80–99": (80, 99),
    "100–129": (100, 129),
    "130–150": (130, 150),
}
STYLE = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica Neue", "Arial", "DejaVu Sans"],
    "font.size": 11,
    "text.color": INK,
    "axes.labelcolor": SOFT,
    "xtick.color": SOFT,
    "ytick.color": SOFT,
    "axes.edgecolor": GRID,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.spines.left": False,
    "axes.axisbelow": True,
    "xtick.major.size": 0,
    "ytick.major.size": 0,
    "svg.hashsalt": "dendro",  # the same data give the same file
}


def canvas(title: str, subtitle: str):
    figure = Figure(figsize=(7.2, 4.2), facecolor=SURFACE, layout="constrained")
    axes = figure.subplots()
    axes.set_facecolor(SURFACE)
    axes.set_title(f"{title}\n", loc="left", fontsize=13, fontweight="bold")
    axes.text(0, 1.03, subtitle, transform=axes.transAxes, color=SOFT)
    axes.grid(axis="y", color=GRID, linewidth=1)
    axes.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0, symbol=" %"))
    return figure, axes


def draw_length(rows: pd.DataFrame):
    """Stacked columns: the exact year, and on top the dates within two years."""
    figure, axes = canvas(
        "More rings give more dates", "Share of single samples with a date, by the number of measured rings"
    )
    for position, (first, last) in enumerate(LENGTHS.values()):
        part = rows[rows.rings.between(first, last)]
        exact, near = ((part.status == status).mean() for status in ("recommended", "placed"))
        axes.bar(position, exact, 0.42, color=DARK, label="exact year" if not position else None)
        axes.bar(
            position,
            near,
            0.42,
            bottom=exact,
            color=LIGHT,
            edgecolor=SURFACE,
            linewidth=1.5,
            label="within two years" if not position else None,
        )
        axes.text(position, exact + near + 0.012, f"{exact + near:.0%}".replace("%", " %"), ha="center")
    axes.set_xticks(range(len(LENGTHS)), LENGTHS)
    axes.set_xlabel("Rings")
    axes.set_ylim(0, 0.6)
    axes.legend(facecolor=SURFACE, edgecolor=SURFACE, framealpha=1, loc="upper left", reverse=True)
    return figure


def draw_probability(rows: pd.DataFrame):
    """The share of right years for each stated probability, with 95 % intervals."""
    figure, axes = canvas(
        "Dendro is right as often as it says, or more often",
        "Share of samples with the right year, by the probability that Dendro states",
    )
    axes.plot([0, 1], [0, 1], color=SOFT, linewidth=1.5, dashes=(4, 3), zorder=2)
    axes.text(0.6, 0.53, "right as often as stated", color=SOFT)
    right = (off_by(rows) == 0).astype(float)
    bins = np.array([0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.99, 1.0])
    for _, part in rows.groupby(
        pd.cut(rows.probability, bins, include_lowest=True, right=False), observed=True
    ):
        hits, total = right[part.index].sum(), len(part)
        low = beta.ppf(0.025, hits, total - hits + 1) if hits else 0.0
        high = beta.ppf(0.975, hits + 1, total - hits) if hits < total else 1.0
        stated = part.probability.mean()
        axes.plot(stated, hits / total, "o", color=SURFACE, markersize=11, zorder=3)
        axes.plot([stated] * 2, [low, high], color=DARK, linewidth=2, zorder=4)
        axes.plot(stated, hits / total, "o", color=DARK, markersize=7, zorder=5)
    axes.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0, symbol=" %"))
    axes.set_xlabel("Stated probability of the best year")
    axes.set_xlim(0, 1.02)
    axes.set_ylim(0, 1.04)
    return figure


def main(folder: Path = RESULTS) -> None:
    rows = pd.read_csv(folder / "pieces.csv", dtype={"problem": str})
    with matplotlib.rc_context(STYLE):
        for name, draw, kind in (
            ("length", draw_length, "piece, counted"),
            ("probability", draw_probability, "piece, miscounted"),
        ):
            figure = draw(rows[(rows.kind == kind) & (rows.status != "refused")])
            figure.savefig(folder / f"{name}.svg", metadata={"Date": None})


if __name__ == "__main__":
    main()
