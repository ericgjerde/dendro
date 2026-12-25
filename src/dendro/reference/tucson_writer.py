"""
Writer for Tucson format .rwl files.

Layout (NOAA, https://www.ncei.noaa.gov/pub/data/paleo/treering/treeinfo.txt):
cols 1-8 series ID, cols 9-12 year, then ten 6-char integer values. The stop
marker follows the last ring: 999 for 0.01 mm, -9999 for 0.001 mm. When the
last ring ends a decade, the stop marker starts a new line.

A ring that was not measured is NaN here and -999 in the file. A ring that is
absent has the width 0. These are different statements about a tree.
"""

from __future__ import annotations

import hashlib
import itertools
import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .tucson_parser import RingWidthSeries, parse_rwl_text

_STOP_MARKERS = {0.01: 999, 0.001: -9999}
_MISSING_RING = -999
_LONGEST_ID = 8
# A year before -999 takes column 8, and a space must separate it from the ID.
_LONGEST_ID_LONG_YEAR = 6
_PLAIN_ID = re.compile(r"[!-~](?:[ -~]*[!-~])?")


@dataclass(frozen=True)
class RWLHeader:
    """Site facts for the three optional header lines."""

    site_id: str
    site_name: str
    species_code: str = ""
    location: str = ""  # State, province or country
    species_name: str = ""
    elevation_m: float | None = None
    latitude: float | None = None
    longitude: float | None = None
    investigators: str = ""


def format_rwl(
    series: Iterable[RingWidthSeries],
    *,
    unit_mm: float | None = None,
    header: RWLHeader | None = None,
) -> tuple[str, dict[str, str]]:
    """
    Return the text of a .rwl file and the ID that each series has in it.

    ``values`` times ``unit_mm`` of a series is its width in millimeters, so a
    series of widths in millimeters has ``unit_mm=1.0``. NaN marks a ring that
    was not measured. NaN before the first or after the last width is left out.

    ``unit_mm`` is the unit in the file, 0.01 or 0.001. By default a series in
    one of these units keeps it. Any other series gets 0.01 if that does not
    change its widths, and 0.001 if it does. A width of 9.99 mm looks like the
    0.01 mm stop marker, so its series always gets 0.001.

    A name that fits the ID columns stays as it is. Any other name gets a short
    ID that depends only on the name.

    Raises ValueError when the parser would not read back the same rings.
    """
    if unit_mm is not None and unit_mm not in _STOP_MARKERS:
        raise ValueError(f"The unit of a Tucson file is 0.01 or 0.001 mm, not {unit_mm}")

    encoded: dict[str, tuple[int, np.ndarray, float]] = {}
    for item in series:
        if item.series_id in encoded:
            raise ValueError(f"Two series have the name {item.series_id!r}")
        encoded[item.series_id] = _encode(item, unit_mm)
    if not encoded:
        raise ValueError("There are no series to write")

    ids = _series_ids({
        name: _LONGEST_ID_LONG_YEAR if start_year < -999 else _LONGEST_ID
        for name, (start_year, _, _) in encoded.items()
    })
    lines = [] if header is None else _header_lines(
        header,
        first_year=min(start for start, _, _ in encoded.values()),
        last_year=max(start + len(values) - 1 for start, values, _ in encoded.values()),
    )
    for name, (start_year, values, unit) in encoded.items():
        lines.extend(_series_lines(ids[name], start_year, [*values, _STOP_MARKERS[unit]]))
    text = "\n".join(lines) + "\n"

    parsed = parse_rwl_text(text).series
    for name, (start_year, values, unit) in encoded.items():
        read = parsed.pop(ids[name], None)
        if (
            read is None
            or (read.start_year, read.unit_mm) != (start_year, unit)
            or not np.array_equal(read.values, np.where(values == _MISSING_RING, np.nan, values), equal_nan=True)
        ):
            raise ValueError(f"The series {name!r} cannot be written as a Tucson file without a change")
    if parsed:
        raise ValueError(f"The header would be read as the series {next(iter(parsed))!r}")
    return text, ids


def write_rwl_file(
    filepath: str | Path,
    series: Iterable[RingWidthSeries],
    *,
    unit_mm: float | None = None,
    header: RWLHeader | None = None,
) -> dict[str, str]:
    """Write a .rwl file and return the ID that each series has in it. See ``format_rwl``."""
    text, ids = format_rwl(series, unit_mm=unit_mm, header=header)
    Path(filepath).write_text(text, encoding="utf-8", newline="\n")
    return ids


def _encode(series: RingWidthSeries, unit_mm: float | None) -> tuple[int, np.ndarray, float]:
    """Return the first measured year, the whole-number widths from there on, and their unit."""
    name = series.series_id
    widths = np.asarray(series.values, dtype=np.float64)
    if series.unit_mm is None:
        raise ValueError(f"The series {name!r} has no unit")
    if np.isinf(widths).any() or (widths < 0).any():
        raise ValueError(f"The widths of series {name!r} must be zero or more, or NaN for a ring that was not measured")
    measured = np.flatnonzero(~np.isnan(widths))
    if not measured.size:
        raise ValueError(f"The series {name!r} has no measured ring")
    widths = widths[measured[0]:measured[-1] + 1]
    gaps = np.isnan(widths)

    hundredths = widths[~gaps] * (series.unit_mm / 0.01)
    if unit_mm is not None:
        unit = unit_mm
    elif series.unit_mm in _STOP_MARKERS:
        unit = series.unit_mm
    else:
        unit = 0.01 if np.allclose(hundredths, np.rint(hundredths), rtol=0, atol=1e-6) else 0.001
    if unit == 0.01 and (np.rint(hundredths) == _STOP_MARKERS[0.01]).any():
        unit = 0.001
    scaled = np.where(gaps, _MISSING_RING, np.rint(np.where(gaps, 0.0, widths) * (series.unit_mm / unit)))
    if scaled.max() > 99_999:
        raise ValueError(f"The widest ring of series {name!r} is {np.nanmax(widths) * series.unit_mm:g} mm; check its unit")
    return series.start_year + int(measured[0]), scaled.astype(np.int64), unit


def _series_lines(series_id: str, start_year: int, values: list[int]) -> list[str]:
    lines = []
    first = 0
    while first < len(values):
        year = start_year + first
        count = 10 - year % 10
        year_text = f"{year:>4}"
        lines.append(
            f"{series_id:<{12 - len(year_text)}}{year_text}"
            + "".join(f"{value:>6}" for value in values[first:first + count])
        )
        first += count
    return lines


def _series_ids(longest: dict[str, int]) -> dict[str, str]:
    """Map each name to a unique ID. ``longest`` has the number of columns that each name can use."""
    ids = {
        name: name
        for name, limit in longest.items()
        if len(name) <= limit
        and _PLAIN_ID.fullmatch(name)
        and not name.startswith("#")  # The parser skips this line as a comment.
        and not (len(name) == _LONGEST_ID and name.endswith("-"))  # This reads as a minus sign before the year.
    }
    used = set(ids)
    for name in sorted(longest.keys() - ids.keys()):
        stem = re.sub(r"[^A-Za-z0-9]", "", name)[:longest[name] - 4]
        for attempt in itertools.count():
            short = stem + hashlib.sha256(f"{attempt}:{name}".encode()).hexdigest()[:4].upper()
            if short not in used:
                break
        ids[name] = short
        used.add(short)
    return {name: ids[name] for name in longest}


def _header_lines(header: RWLHeader, *, first_year: int, last_year: int) -> list[str]:
    """The three NOAA header records. Text that does not fit its columns is an error, not a cut."""

    def fit(label: str, text: str, width: int) -> str:
        if len(text) > width or not text.isprintable():
            raise ValueError(f"The {label} {text!r} does not fit the {width} columns of the header")
        return text.ljust(width)

    if (header.latitude is None) != (header.longitude is None):
        raise ValueError("The header needs both the latitude and the longitude, or neither")
    place = ""
    if header.latitude is not None and header.longitude is not None:
        if not (0 <= header.latitude <= 90 and -180 <= header.longitude <= 180):
            raise ValueError("The header position must be on the northern hemisphere, in decimal degrees")
        north, east = round(header.latitude * 60), round(abs(header.longitude) * 60)
        place = f"{north // 60:02d}{north % 60:02d}{'-' if header.longitude < 0 else ' '}{east // 60:03d}{east % 60:02d}"
    elevation = "" if header.elevation_m is None else f"{header.elevation_m:.0f}M"
    site_id = fit("site ID", header.site_id, 6)
    return [
        f"{site_id} 1 {fit('site name', header.site_name, 52)}{fit('species code', header.species_code, 4)}",
        f"{site_id} 2 {fit('location', header.location, 13)}{fit('species name', header.species_name, 18)}"
        f"{fit('elevation', elevation, 5).strip().rjust(5)}  {place:<10}{'':10}{first_year:>4} {last_year:>4}",
        f"{site_id} 3 {fit('investigators', header.investigators, 63)}".rstrip(),
    ]
