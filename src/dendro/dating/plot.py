"""Figures of dating results for reports.

Status is always a mark and a word, never a color alone.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from .building import BuildingDating
from .report import percent
from .single import SeriesDating

MARKS = {"recommended": "●", "placed": "◐", "candidate": "○", "undated": "–"}
SAMPLE, EXPECTED = "#257de0", "#f47230"
INK, QUIET, GRID = "#191919", "#666666", "#e4e4e4"
FONT = {"family": "DejaVu Sans"}  # ships with Matplotlib and has all marks


def headline(result: SeriesDating) -> str:
    year = result.outer_ring_year
    text = {
        "recommended": f"{year}, probability {percent(result.probability)}",
        "placed": f"{year} ± 2, probability {percent(result.placement_probability)}",
        "candidate": f"not certain, best year {year} with {percent(result.probability)}",
        "undated": "no date",
    }[result.status]
    return f"{MARKS[result.status]} {result.name}: {text}"


def plot_series(result: SeriesDating) -> Figure:
    """Chance of each year, and the rings of the sample against the expected signal."""
    dated = result.signal is not None
    width = float(np.clip(result.rings * 0.075, 9, 24))
    figure = Figure(figsize=(width, 6.4 if dated else 3.2), dpi=160, layout="constrained")
    axes = figure.subplots(2 if dated else 1, 1, squeeze=False, height_ratios=[2, 3] if dated else [1])[:, 0]
    figure.suptitle(headline(result), x=0.01, ha="left", color=INK, fontsize=14, **FONT)
    _plot_years(axes[0], result)
    if dated:
        _plot_rings(axes[1], result)
    return figure


def _plot_years(axis, result: SeriesDating) -> None:
    shown = result.posterior >= 5e-4
    axis.vlines(result.years[shown], 0, result.posterior[shown], color=SAMPLE, linewidth=3)
    axis.set_xlim(result.search[0] - 2, result.search[1] + 2)
    axis.set_ylim(0, 1.12)
    axis.set_yticks([0, 0.5, 1], ["0 %", "50 %", "100 %"])
    for year, chance in result.alternatives[:3]:
        if chance >= 0.02:
            axis.annotate(
                f"{year}",
                (year, chance),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                color=INK,
                **FONT,
            )
    nothing = percent(result.undatable_probability)
    _finish(axis, f"Chance that the outermost ring grew in each year. No match at all: {nothing}")


def _plot_rings(axis, result: SeriesDating) -> None:
    years = result.ring_years
    for check in result.rings_to_check:
        low, high = check.years
        axis.axvspan(low - 0.5, high + 0.5, color=GRID, linewidth=0)
        text = {"missing": "ring missing?", "extra": "ring counted twice?", "count": "count not certain"}[
            check.kind
        ]
        axis.annotate(
            text, ((low + high) / 2, 1), xycoords=("data", "axes fraction"), xytext=(0, -3),
            textcoords="offset points", ha="center", va="top", color=QUIET, fontsize=8, **FONT,
        )  # fmt: skip
    axis.axhline(0, color=GRID, linewidth=1, zorder=1)
    axis.plot(years, result.signal, color=SAMPLE, linewidth=2, label="sample", zorder=3)
    axis.plot(
        years, result.expected, color=EXPECTED, linewidth=2, label="expected from the references", zorder=2
    )
    axis.set_xlim(years[0] - 1, years[-1] + 1)
    axis.legend(
        loc="lower right", bbox_to_anchor=(1, 1), borderaxespad=0, ncols=2, frameon=False, labelcolor=INK,
        prop=FONT | {"size": 9},
    )  # fmt: skip
    axis.set_yticks([-2, 0, 2], ["narrow", "average", "wide"])
    title = f"Rings of the sample if the outermost one grew in {result.outer_ring_year}"
    _finish(axis, title if result.status in ("recommended", "placed") else f"{title}. This is not a date")


def plot_building(building: BuildingDating) -> Figure:
    """Bar diagram: the years that each timber covers."""
    placed = [
        timber for timber in building.timbers if timber.ring_years is not None and timber.status != "undated"
    ]
    placed.sort(key=lambda timber: (timber.outer_ring_year, timber.name))
    others = [timber for timber in building.timbers if timber not in placed]
    rows = placed + others
    figure = Figure(figsize=(10, 1.3 + 0.42 * len(rows)), dpi=160, layout="constrained")
    axis = figure.subplots()
    first = min((int(timber.ring_years[0]) for timber in placed), default=1700)
    last = max((timber.outer_ring_year for timber in placed), default=1800)
    margin = max(4, (last - first) // 40)
    for row, timber in enumerate(rows):
        if timber in others:
            axis.text(first, row, "no date", va="center", color=QUIET, **FONT)
            continue
        start, year = int(timber.ring_years[0]), timber.outer_ring_year
        sure = timber.status in ("recommended", "placed")
        axis.barh(
            row, year - start + 1, left=start - 0.5, height=0.5,
            color=SAMPLE if sure else "white", edgecolor=SAMPLE, linewidth=1.5, linestyle="-" if sure else (0, (3, 2)),
        )  # fmt: skip
        # A dark end is the bark edge. An arrow says that outer rings are lost.
        if timber.bark_edge:
            axis.vlines(year + 0.5, row - 0.34, row + 0.34, color=INK, linewidth=3, zorder=3)
        elif timber.bark_edge is False:
            axis.plot(year + 0.5, row, marker=">", color=INK, markersize=7, zorder=3)
        label = {
            "recommended": f"{year}",
            "placed": f"{year} ± 2",
            "candidate": f"{year}? ({percent(timber.probability)})",
        }
        axis.text(year + margin, row, label[timber.status], va="center", color=INK, **FONT)
    axis.set_yticks(range(len(rows)), [f"{MARKS[timber.status]} {timber.name}" for timber in rows])
    axis.set_ylim(len(rows) - 0.4, -0.6)
    axis.set_xlim(first - margin, last + 6 * margin)
    _finish(axis, "Years covered by each timber")
    figure.supxlabel(
        "● exact year   ◐ within two years   ○ not certain   – no date        ❙ bark edge   ▶ outer rings lost",
        x=0.01, ha="left", color=QUIET, fontsize=9, **FONT,
    )  # fmt: skip
    return figure


def _finish(axis, title: str) -> None:
    axis.set_title(title, loc="left", color=QUIET, fontsize=10, **FONT)
    axis.xaxis.set_major_locator(MaxNLocator(10, integer=True))
    axis.grid(axis="x", color=GRID, linewidth=1)
    axis.set_axisbelow(True)
    axis.tick_params(length=0, colors=QUIET)
    for spine in axis.spines.values():
        spine.set_visible(False)
    for label in (*axis.get_xticklabels(), *axis.get_yticklabels()):
        label.set_fontfamily(FONT["family"])


def save(figure: Figure, path: Path) -> None:
    """Write PNG, SVG or PDF, whichever the file name asks for."""
    figure.savefig(path, facecolor="white")
