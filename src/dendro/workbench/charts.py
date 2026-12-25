"""Charts as SVG text, shared by the pages and the report.

Colors come from CSS classes, so one chart works on light, dark and paper.
Every pair of series also differs in line style and has a label, because color
alone does not reach every reader. Elements with ``data-tip`` hold the text of
the tooltip that the page shows.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from html import escape
from typing import Any

from .dating import percent

LEFT, RIGHT, TOP, BOTTOM = 48, 16, 26, 38
# The chart of sample and references: pixels for a year and for a row, and the largest signal shown.
YEAR_WIDTH, ROW_HEIGHT, HEAD, CURVE_LEFT, SIGNAL = 6.0, 150, 26, 48, 2.8


@dataclass(frozen=True, slots=True)
class Line:
    """One series. ``points`` holds (x, width or None, note)."""

    name: str
    style: str  # CSS class: "s1" is solid, "s2" is dashed.
    points: Sequence[tuple[int, float | None, str]]


def line_chart(
    lines: Sequence[Line],
    *,
    width: int,
    height: int,
    x_name: str,
    log: bool = False,
    interactive: bool = True,
) -> str:
    """Ring widths against ring number or year. A missing width breaks the line."""
    xs = [x for line in lines for x, _, _ in line.points]
    values = [value for line in lines for _, value, _ in line.points if value]
    if not xs or not values:
        return ""
    first, last = min(xs), max(xs)
    plot_width, plot_height = width - LEFT - RIGHT, height - TOP - BOTTOM
    if log:
        low, high = 2.0 ** math.floor(math.log2(min(values))), 2.0 ** math.ceil(math.log2(max(values)))
        if high <= low:
            high = low * 2
        ticks = [low * 2**step for step in range(round(math.log2(high / low)) + 1)]
    else:
        ticks = _nice_ticks(max(values))
        low, high = 0.0, ticks[-1]

    def px(x: float) -> float:
        return LEFT + (x - first + 0.5) / (last - first + 1) * plot_width

    def py(value: float) -> float:
        if log:
            share = math.log2(max(value, low) / low) / math.log2(high / low)
        else:
            share = value / high
        return TOP + (1 - share) * plot_height

    parts = [_grid(ticks, py, width), _x_axis(first, last, px, width, height, x_name)]
    parts.append(f'<text class="axis-name" x="{LEFT}" y="{TOP - 11}">Ring width in mm</text>')
    column = plot_width / (last - first + 1)
    for line in lines:
        missing = [x for x, value, _ in line.points if value is None]
        parts += [
            f'<rect class="missing" x="{px(x) - column / 2:.1f}" y="{TOP}" '
            f'width="{column:.1f}" height="{plot_height}"/>'
            for x in missing
        ]
    for line in lines:
        for run in _runs(line.points):
            coordinates = " ".join(f"{px(x):.1f},{py(value):.1f}" for x, value in run)
            if len(run) == 1:
                x, value = run[0]
                parts.append(
                    f'<circle class="dot {line.style}" cx="{px(x):.1f}" cy="{py(value):.1f}" r="2"/>'
                )
            parts.append(f'<polyline class="line {line.style}" points="{coordinates}"/>')
        parts += [
            f'<circle class="absent {line.style}" cx="{px(x):.1f}" cy="{py(low if log else 0):.1f}" r="3.5"/>'
            for x, value, _ in line.points
            if value == 0
        ]
    if len(lines) > 1:
        parts.append(_legend(lines, width))
    if interactive:
        notes: dict[int, list[str]] = {}
        for line in lines:
            for x, _, note in line.points:
                notes.setdefault(x, []).append(note)
        parts += [
            f'<rect class="hit" x="{px(x) - column / 2:.1f}" y="{TOP}" width="{column:.1f}" height="{plot_height}" '
            f'data-tip="{escape(chr(10).join(note))}"/>'
            for x, note in sorted(notes.items())
        ]
    label = f"Ring widths: {', '.join(line.name for line in lines)}, from {x_name.lower()} {first} to {last}"
    return _svg(parts, width, height, label)


def probability_chart(
    posterior: Sequence[Sequence[float]],
    *,
    width: int,
    height: int,
    year_range: Sequence[int] | None,
    best: int | None,
) -> str:
    """Probability of each possible year of the last ring."""
    shown = [(int(year), float(probability)) for year, probability in posterior]
    peak = max((probability for _, probability in shown), default=0.0)
    if peak <= 0:
        return ""
    likely = [year for year, probability in shown if probability >= peak / 200]
    first, last = min(likely) - 3, max(likely) + 3
    if year_range:
        first, last = min(first, year_range[0] - 3), max(last, year_range[1] + 3)
    if last - first < 14:
        middle = (first + last) // 2
        first, last = middle - 7, middle + 7
    plot_width, plot_height = width - LEFT - RIGHT, height - TOP - BOTTOM
    column = plot_width / (last - first + 1)
    ticks = _nice_ticks(peak)

    def px(year: float) -> float:
        return LEFT + (year - first + 0.5) * column

    def py(value: float) -> float:
        return TOP + (1 - value / ticks[-1]) * plot_height

    parts = []
    if year_range:
        start, stop = px(year_range[0]) - column / 2, px(year_range[1]) + column / 2
        parts.append(
            f'<rect class="range" x="{start:.1f}" y="{TOP}" width="{stop - start:.1f}" height="{plot_height}"/>'
        )
    parts += [
        _grid(ticks, py, width, shares=True),
        _x_axis(first, last, px, width, height, "Year of the last ring"),
    ]
    parts.append(f'<text class="axis-name" x="{LEFT}" y="{TOP - 11}">Probability</text>')
    bar = max(1.0, min(column - 2, 24.0)) if column > 4 else column
    for year, probability in shown:
        if not first <= year <= last:
            continue
        top = py(probability)
        chosen = " best" if year == best else ""
        parts.append(_bar(f"bar{chosen}", px(year) - bar / 2, top, bar, TOP + plot_height - top))
        parts.append(
            f'<rect class="hit" x="{px(year) - column / 2:.1f}" y="{TOP}" width="{column:.1f}" height="{plot_height}" '
            f'data-tip="{year}: {percent(probability)}"/>'
        )
        if year == best:
            parts.append(
                f'<text class="value" x="{px(year):.1f}" y="{top - 5:.1f}" text-anchor="middle">{year}</text>'
            )
    return _svg(parts, width, height, f"Probability of each year from {first} to {last}")


def curve_chart(
    curve: Mapping[str, Sequence[Any]] | None,
    support: Sequence[Mapping[str, Any]],
    *,
    width: int,
    interactive: bool = True,
) -> str:
    """The sample and the references year by year: the picture that lets a person judge a date.

    The years are cut into rows, so that each one stays wide enough to follow.
    Stretches of rings that speak against the date are striped and say "weak".
    """
    if not curve:
        return ""
    # A year has two rings where one of them is probably a false one.
    rings = list(zip(curve["years"], curve["sample"], curve["expected"], strict=True))
    first, last = rings[0][0], rings[-1][0]
    plot_width = width - CURVE_LEFT - RIGHT
    span = last - first + 1
    rows = math.ceil(span / max(20, plot_width / YEAR_WIDTH))
    years = max(20, math.ceil(span / rows / 10) * 10)
    first = first // 10 * 10 if span + first % 10 <= rows * years else first
    column = plot_width / years
    plot_height = ROW_HEIGHT - 44
    height = HEAD + rows * ROW_HEIGHT

    parts = [
        '<defs><pattern id="weak" width="6" height="6" patternUnits="userSpaceOnUse" '
        'patternTransform="rotate(45)"><rect class="weak-stripe" width="1.5" height="6"/></pattern></defs>',
        _curve_legend(width),
    ]
    for row in range(rows):
        start, top = first + row * years, HEAD + row * ROW_HEIGHT
        stop = start + years - 1

        def px(year: float, start: int = start) -> float:
            return CURVE_LEFT + (year - start + 0.5) * column

        def py(value: float, top: int = top) -> float:
            return top + 16 + (0.5 - max(-SIGNAL, min(SIGNAL, value)) / (2 * SIGNAL)) * plot_height

        bottom = top + 16 + plot_height
        for block in support:
            low, high = max(block["years"][0], start), min(block["years"][1], stop)
            if block["support"] >= 0 or low > high:
                continue
            left, right = px(low) - column / 2, px(high) + column / 2
            parts.append(
                f'<rect class="weak" x="{left:.1f}" y="{top + 16}" width="{right - left:.1f}" height="{plot_height}"/>'
            )
            if right - left > 34:
                parts.append(
                    f'<text class="weak-name" x="{(left + right) / 2:.1f}" y="{top + 12}" text-anchor="middle">weak</text>'
                )
        end = min(stop, last)
        parts.append(
            f'<line class="zero" x1="{px(max(start, rings[0][0])) - column / 2:.1f}" '
            f'x2="{px(end) + column / 2:.1f}" y1="{py(0):.1f}" y2="{py(0):.1f}"/>'
        )
        if row == 0:
            parts.append(f'<text class="tick" x="0" y="{py(SIGNAL * 0.6) + 4:.1f}">wide</text>')
            parts.append(f'<text class="tick" x="0" y="{py(-SIGNAL * 0.6) + 4:.1f}">narrow</text>')
        for year in range(math.ceil(start / 10) * 10, min(stop, end) + 1, 10):
            parts.append(
                f'<line class="grid" x1="{px(year):.1f}" x2="{px(year):.1f}" y1="{top + 16}" y2="{bottom + 4}"/>'
            )
            if year % 20 == 0 or column > 9:
                parts.append(
                    f'<text class="tick" x="{px(year):.1f}" y="{bottom + 17}" text-anchor="middle">{year}</text>'
                )
        # Each row starts with the last year of the row above, so no step of the lines is lost.
        shown = [ring for ring in rings if start - 1 <= ring[0] <= stop + 1]
        for style, index in (("s2", 2), ("s1", 1)):
            for run in _year_runs([(ring[0], ring[index]) for ring in shown]):
                coordinates = " ".join(
                    f"{min(max(px(year), CURVE_LEFT), width - RIGHT):.1f},{py(value):.1f}"
                    for year, value in run
                )
                parts.append(f'<polyline class="line {style}" points="{coordinates}"/>')
        if interactive:
            for year, sample, expected in shown:
                if start <= year <= stop:
                    tip = f"{year}\nThis sample: {_growth(sample)}\nReferences: {_growth(expected)}"
                    parts.append(
                        f'<rect class="hit" x="{px(year) - column / 2:.1f}" y="{top + 16}" width="{column:.1f}" '
                        f'height="{plot_height}" data-tip="{escape(tip)}"/>'
                    )
    return _svg(
        parts, width, height, f"Growth of the sample and of the references from {rings[0][0]} to {last}"
    )


def _curve_legend(width: int) -> str:
    entries = (("s1", "This sample"), ("s2", "Expected from the references"))
    parts, x = [], CURVE_LEFT
    for style, name in entries:
        parts.append(f'<line class="line {style}" x1="{x}" x2="{x + 26}" y1="10" y2="10"/>')
        parts.append(f'<text class="legend" x="{x + 33}" y="14">{name}</text>')
        x += 33 + round(6.7 * len(name)) + 24
    return "".join(parts)


def _year_runs(points: Sequence[tuple[int, float | None]]) -> list[list[tuple[int, float]]]:
    """Points that can be joined by a line: known values without a year in between."""
    runs: list[list[tuple[int, float]]] = []
    previous = None
    for year, value in points:
        if value is not None:
            if previous is None or year - previous > 1:
                runs.append([])
            runs[-1].append((year, value))
            previous = year
    return [run for run in runs if len(run) > 1]


def _growth(value: float | None) -> str:
    if value is None:
        return "no width"
    size = "narrow" if value < 0 else "wide"
    strength = "very " if abs(value) >= 1.5 else "" if abs(value) >= 0.5 else "about average, slightly "
    return f"{strength}{size}"


def offset_chart(offsets: Sequence[Mapping[str, Any]], *, width: int, height: int, chosen: int) -> str:
    """Correlation of two paths for each shift."""
    if not offsets:
        return ""
    first, last = offsets[0]["offset"], offsets[-1]["offset"]
    plot_width, plot_height = width - LEFT - RIGHT, height - TOP - BOTTOM
    column = plot_width / (last - first + 1)

    def px(offset: float) -> float:
        return LEFT + (offset - first + 0.5) * column

    def py(value: float) -> float:
        return TOP + (1 - (value + 0.5) / 1.5) * plot_height

    parts = [
        _grid([0.0, 0.5, 1.0], py, width),
        f'<text class="axis-name" x="{LEFT}" y="{TOP - 11}">Correlation (1 is a perfect match)</text>',
        f'<line class="zero" x1="{LEFT}" x2="{width - RIGHT}" y1="{py(0):.1f}" y2="{py(0):.1f}"/>',
    ]
    bar = min(24.0, column - 4)
    for item in offsets:
        x, value = px(item["offset"]), item["correlation"]
        top, bottom = min(py(value), py(0)), max(py(value), py(0))
        current = " best" if item["offset"] == chosen else ""
        tip = f"Shift {_signed(item['offset'])}\nr = {value:.2f}, t = {item['t']:.1f}, {item['overlap']} shared rings"
        parts.append(_bar(f"bar{current}", x - bar / 2, top, bar, max(1.0, bottom - top)))
        parts.append(
            f'<text class="tick" x="{x:.1f}" y="{height - 20}" text-anchor="middle">{_signed(item["offset"])}</text>'
        )
        parts.append(
            f'<rect class="hit" x="{x - column / 2:.1f}" y="{TOP}" width="{column:.1f}" height="{plot_height}" '
            f'data-tip="{escape(tip)}"/>'
        )
    parts.append(f'<text class="axis-name" x="{LEFT}" y="{height - 4}">Shift in rings</text>')
    return _svg(parts, width, height, "Correlation for each shift")


# --------------------------------------------------------------------------
# Parts


def _svg(parts: Sequence[str], width: int, height: int, label: str) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" class="chart" viewBox="0 0 {width} {height}" '
        f'width="{width}" height="{height}" role="img" aria-label="{escape(label)}">{"".join(parts)}</svg>'
    )


def _signed(number: int) -> str:
    return f"{number:+d}" if number else "0"


def _grid(ticks: Sequence[float], py: Any, width: int, *, shares: bool = False) -> str:
    parts = []
    for tick in ticks:
        text = f"{tick * 100:g}%" if shares else f"{tick:g}"
        parts.append(
            f'<line class="grid" x1="{LEFT}" x2="{width - RIGHT}" y1="{py(tick):.1f}" y2="{py(tick):.1f}"/>'
        )
        parts.append(
            f'<text class="tick" x="{LEFT - 7}" y="{py(tick) + 4:.1f}" text-anchor="end">{text}</text>'
        )
    return "".join(parts)


def _x_axis(first: int, last: int, px: Any, width: int, height: int, name: str) -> str:
    span = last - first + 1
    step = next(
        (step for step in (1, 2, 5, 10, 20, 25, 50, 100, 200, 500) if span / step <= width / 64), 1000
    )
    parts = [
        f'<line class="axis" x1="{LEFT}" x2="{width - RIGHT}" y1="{height - BOTTOM}" y2="{height - BOTTOM}"/>'
    ]
    for value in range(math.ceil(first / step) * step, last + 1, step):
        x = px(value)
        parts.append(
            f'<line class="axis" x1="{x:.1f}" x2="{x:.1f}" y1="{height - BOTTOM}" y2="{height - BOTTOM + 4}"/>'
        )
        parts.append(
            f'<text class="tick" x="{x:.1f}" y="{height - BOTTOM + 17}" text-anchor="middle">{value}</text>'
        )
    parts.append(f'<text class="axis-name" x="{LEFT}" y="{height - 4}">{escape(name)}</text>')
    return "".join(parts)


def _legend(lines: Sequence[Line], width: int) -> str:
    parts = []
    x = width - RIGHT
    for line in reversed(lines):
        x -= 8 * len(line.name) + 4
        parts.append(f'<text class="legend" x="{x}" y="{TOP - 11}">{escape(line.name)}</text>')
        x -= 32
        parts.append(
            f'<line class="line {line.style}" x1="{x}" x2="{x + 26}" y1="{TOP - 15}" y2="{TOP - 15}"/>'
        )
        x -= 18
    return "".join(parts)


def _bar(css: str, x: float, y: float, width: float, height: float) -> str:
    return (
        f'<rect class="{css}" x="{x:.1f}" y="{y:.1f}" width="{width:.1f}" height="{max(0.0, height):.1f}"/>'
    )


def _runs(points: Sequence[tuple[int, float | None, str]]) -> list[list[tuple[int, float]]]:
    runs: list[list[tuple[int, float]]] = [[]]
    for x, value, _ in points:
        if value is None:
            runs.append([])
        else:
            runs[-1].append((x, value))
    return [run for run in runs if run]


def _nice_ticks(peak: float) -> list[float]:
    """Round steps from 0 to at least ``peak``."""
    rough = peak / 4
    power = 10.0 ** math.floor(math.log10(rough))
    step = next(factor * power for factor in (1, 2, 2.5, 5, 10) if factor * power >= rough * 0.999)
    return [round(step * index, 10) for index in range(math.ceil(peak / step - 1e-9) + 1)]
