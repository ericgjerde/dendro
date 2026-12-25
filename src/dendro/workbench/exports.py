"""Ring widths as files that other programs read."""

from __future__ import annotations

import csv
import io
import math
import re
import string
from collections.abc import Sequence

import numpy as np

from ..imaging.path_sampler import widths_to_tucson
from .compare import Combination
from .errors import WorkbenchError
from .series import Series

CODE_LENGTH = 5
_RUN_LETTERS = string.ascii_lowercase + string.digits


def widths_csv(series: Series, last_year: int | None = None) -> str:
    """One series as CSV, oldest ring first. ``dendro date`` reads this file.

    A ring without a width has an empty cell. An absent ring has width 0.
    Calendar years appear only with a confirmed date.
    """
    rings = list(series.rings)
    while rings and rings[0].kind == "missing":  # A series cannot start or end without a width.
        rings.pop(0)
    while rings and rings[-1].kind == "missing":
        rings.pop()
    stream = io.StringIO()
    writer = csv.writer(stream, lineterminator="\n")
    years = ["calendar_year"] if last_year is not None else []
    writer.writerow(["ring_index", *years, "width_mm", "ring", "kind", "uncertain"])
    for index, ring in enumerate(rings, start=1):
        year = [last_year - len(series.rings) + ring.number] if last_year is not None else []
        width = "" if math.isnan(ring.width_mm) else f"{ring.width_mm:.4f}"
        writer.writerow([index, *year, width, ring.number, ring.kind, "yes" if ring.uncertain else "no"])
    return stream.getvalue()


def combined_csv(rings: Combination, last_year: int | None = None) -> str:
    """The average of all paths that match, and how many paths have a width for each ring."""
    paths = np.zeros(len(rings.widths), dtype=int)
    for item in rings.used:
        paths[np.unique(item.positions[np.isfinite(item.series.widths_mm)])] += 1
    known = np.flatnonzero(np.isfinite(rings.widths))
    stream = io.StringIO()
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(
        ["ring_index", *(["calendar_year"] if last_year is not None else []), "width_mm", "paths"]
    )
    for index, place in enumerate(range(known[0], known[-1] + 1), start=1):
        year = [last_year - len(rings.widths) + place + 1] if last_year is not None else []
        width = rings.widths[place]
        writer.writerow([index, *year, "" if math.isnan(width) else f"{width:.4f}", paths[place]])
    return stream.getvalue()


def widths_tucson(sample_id: str, series: Sequence[tuple[Series, int | None]]) -> str:
    """Several series in Tucson format, the usual exchange format for ring widths.

    Without a date, ring 1 gets the year 1. The format has no sign for a ring
    without a width, so such a ring ends one block and the next block continues
    with the correct year under its own name.
    """
    blocks, code = [], series_code(sample_id)
    for item, last_year in series:
        first_year = 1 if last_year is None else last_year - len(item.rings) + 1
        runs = _complete_runs(item.widths_mm)
        if len(runs) > len(_RUN_LETTERS):
            raise WorkbenchError("This path has too many gaps for the Tucson format. Use the CSV file.")
        for number, (start, widths) in enumerate(runs):
            part = str(item.part) if item.parts > 1 else ""
            run = _RUN_LETTERS[number] if len(runs) > 1 else ""
            name = f"{code}{item.path_id.upper()}{part}{run}"
            blocks.append(widths_to_tucson(widths, name, first_year + start + len(widths) - 1))
    return "\n".join(blocks) + "\n"


def series_code(sample_id: str) -> str:
    """Five characters for a sample, because a series name in Tucson format has only eight.

    The number at the end stays, and the words share the rest: "north-beam-1" and "north-beam-2" become
    NOBE1 and NOBE2. So the samples of a house keep different names when somebody joins their files.
    """
    words = re.findall(r"[A-Z]+|[0-9]+", sample_id.upper())
    number = words.pop()[-CODE_LENGTH:] if words and words[-1].isdigit() else ""
    shares = [0] * len(words)
    for _ in range(CODE_LENGTH - len(number)):
        free = [index for index, word in enumerate(words) if shares[index] < len(word)]
        if free:
            shares[min(free, key=lambda index: shares[index])] += 1
    return "".join(word[:share] for word, share in zip(words, shares)) + number or "WOOD"


def _complete_runs(widths: np.ndarray) -> list[tuple[int, np.ndarray]]:
    known = np.isfinite(widths)
    edges = np.flatnonzero(np.diff(np.concatenate(([0], known.astype(int), [0]))))
    return [(int(start), widths[start:stop]) for start, stop in zip(edges[::2], edges[1::2])]
