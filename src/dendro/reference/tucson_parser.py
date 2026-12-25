"""
Parser for Tucson format dendrochronology files (.rwl and .crn).

The Tucson format is the standard format used by the International Tree-Ring
Data Bank (ITRDB). This module handles both:
- .rwl files: Raw ring-width measurements (individual series)
- .crn files: Chronology files (site means with sample depth)

Format specification:
- RWL: cols 1-8 series ID, cols 9-12 start year, then ten 6-char integer values
  (cols 13-72). Text after col 72 is not data; some files put a ring count there.
  Stop marker is either 999 (0.01 mm precision) or -9999 (0.001 mm precision).
- CRN: cols 1-6 (standard ITRDB) or 1-8 site ID, next 4 cols decade year
  (the first line may carry the true first year instead), then ten 7-char
  (4-char value + 3-char sample depth) pairs; 9990 = missing.
"""

from __future__ import annotations

import csv
import json
import re
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from .metadata import decode_text, parse_noaa_template


class TucsonFormatError(ValueError):
    """A measurement file that cannot be read without guessing a year or a width."""

    def __init__(self, message: str, *, path: Path | None = None, line: int | None = None):
        place = ", ".join(part for part in (str(path or ""), f"line {line}" if line else "") if part)
        super().__init__(f"{place}: {message}" if place else message)
        self.reason = message
        self.path = path
        self.line = line


@dataclass
class RingWidthSeries:
    """A single ring-width series from an RWL file."""

    series_id: str
    start_year: int
    end_year: int
    values: np.ndarray  # Ring widths (contiguous from start_year..end_year, NaN for gaps)
    unit_mm: float | None = None  # Millimeters per stored unit, as the stop marker declares

    @property
    def years(self) -> np.ndarray:
        return np.arange(self.start_year, self.end_year + 1)

    @property
    def length(self) -> int:
        return len(self.values)

    def to_series(self) -> pd.Series:
        """Convert to pandas Series indexed by year."""
        return pd.Series(self.values, index=self.years, name=self.series_id)


@dataclass
class Chronology:
    """A site chronology from a CRN file."""

    site_id: str
    site_name: str
    species: str
    start_year: int
    end_year: int
    values: np.ndarray  # Indexed values (typically scaled to 1000 = 1.0)
    sample_depth: np.ndarray  # Number of samples per year
    latitude: float | None = None
    longitude: float | None = None
    elevation: float | None = None
    state: str | None = None

    @property
    def years(self) -> np.ndarray:
        return np.arange(self.start_year, self.end_year + 1)

    @property
    def length(self) -> int:
        return len(self.values)

    def to_dataframe(self) -> pd.DataFrame:
        """Convert to DataFrame with year index."""
        return pd.DataFrame(
            {
                "value": self.values,
                "sample_depth": self.sample_depth,
            },
            index=self.years,
        )


@dataclass
class RWLFile:
    """Container for all series in an RWL file."""

    series: dict[str, RingWidthSeries] = field(default_factory=dict)
    metadata: dict = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    def to_dataframe(self) -> pd.DataFrame:
        """Convert all series to a DataFrame with year index."""
        if not self.series:
            return pd.DataFrame()

        series_list = [s.to_series() for s in self.series.values()]
        df = pd.concat(series_list, axis=1)
        df.index.name = "year"
        return df

    def get_master_chronology(self) -> pd.Series:
        """Calculate mean chronology from all series."""
        df = self.to_dataframe()
        return df.mean(axis=1)


# Each stop marker declares the unit of its series, in millimeters.
_RWL_UNITS_MM = {999: 0.01, -9999: 0.001}
_RWL_MISSING_CODES = {-7, -8, -888, -999, -8888}
_RWL_DATA_END = 72
_RWL_YEAR_FIELD = re.compile(r" *-?[0-9]+")
_RWL_INTEGER = re.compile(r"-?[0-9]+")
_TUCSON_HEADER_NUMBERS = {" 1 ", " 2 ", " 3 "}
# Header text has words. A damaged measurement line has single wrong characters.
_WORD = re.compile(r"[^\W\d_]{2}")
# Four numbers in columns of 6 characters are widths. Header lines of the ITRDB have two at most.
_ROW_OF_WIDTHS = re.compile(r"(?: {5}[0-9]| {4}[-0-9][0-9]| {3}[-0-9][0-9]{2}| {2}[-0-9][0-9]{3}| [-0-9][0-9]{4}){4}")

# Limits from 17,324 ITRDB series. The longest real run of absent rings is 19.
# Widths in the declared unit have medians below 10 mm. The parts of a broken
# core differ by up to 2.9 times, and parts in two different units by 6 or more.
_MAX_ABSENT_RINGS = 50
_MAX_WIDTH_MM = 100.0
_MAX_MEDIAN_WIDTH_MM = 10.0
_MAX_SEGMENT_RATIO = 5.0

# One measurement line: (line number, first year, values by column).
type _RWLRecord = tuple[int, int, list[int | None]]


def _split_lines(text: str) -> list[str]:
    return re.split(r"\r\n|\r|\n", text)


def parse_rwl_file(filepath: str | Path, *, strict: bool = True) -> RWLFile:
    """
    Parse a Tucson format .rwl file accurately.

    Respects per-series stop markers (`-9999` vs `999`) so that valid `0.999 mm`
    measurements (`999`) in 0.001 mm (`-9999`) files are never treated as stop
    markers, and maps each value to its explicit line calendar year so internal
    gaps (e.g. broken cores) produce NaNs instead of shifting subsequent years.

    A line or series that cannot be read without a guess raises
    ``TucsonFormatError`` with the file and line. With ``strict=False`` only
    that series is left out. Both modes raise when no series can be read.
    ``RWLFile.warnings`` lists each series left out and each reading to check.
    """
    filepath = Path(filepath)
    rwl = parse_rwl_text(decode_text(filepath.read_bytes()), path=filepath, strict=strict)
    rwl.metadata["filename"] = filepath.name
    return rwl


def parse_rwl_text(text: str, *, path: Path | None = None, strict: bool = True) -> RWLFile:
    """Parse the text of a .rwl file. See ``parse_rwl_file``; ``path`` only names the source in errors."""
    lines = _split_lines(text)
    rwl = RWLFile()

    # Collect raw parsed lines per series first so we know each series' stop marker.
    records: dict[str, list[_RWLRecord]] = {}
    # What blocks a reading: (line number, series ID, reason).
    problems: list[tuple[int, str, str]] = []

    for number, line in enumerate(lines, 1):
        if not line.strip() or line.startswith("#"):
            continue
        line_id = line[:8].strip()
        is_header = line[6:9] in _TUCSON_HEADER_NUMBERS and not _ROW_OF_WIDTHS.search(line)
        notes: list[str] = []
        try:
            parsed = _parse_rwl_line(line, notes)
            # A complete file ends with a line end or a full column.
            if parsed and number == len(lines) and _ends_inside_column(line):
                raise ValueError("the file ends inside a value")
        except ValueError as exc:
            if records or not is_header:
                problems.append((number, line_id, str(exc)))
            continue
        if parsed is not None:
            series_id, year, values, _ = parsed
            records.setdefault(series_id, []).append((number, year, values))
            rwl.warnings.extend(f"line {number}: {note}" for note in notes)
        elif is_header or not records and _WORD.search(line, 8) and not _ROW_OF_WIDTHS.search(line):
            continue
        elif any(char.isdigit() for char in (line if records else line[8:])):
            problems.append((number, line_id, _unreadable_line_reason(line)))
        elif records:
            rwl.warnings.append(f"line {number}: ignored the text {line.strip()[:40]!r}")

    problems.extend(_resolve_negative_years(records))

    damaged = {series_id for _, series_id, _ in problems}
    for series_id, series_records in records.items():
        if series_id in damaged:
            continue
        try:
            series, notes = _assemble_rwl_series(series_id, series_records, lines)
        except TucsonFormatError as exc:
            problems.append((exc.line or series_records[0][0], series_id, exc.reason))
            continue
        rwl.warnings.extend(notes)
        if series is not None:
            rwl.series[series_id] = series

    problems.sort()
    for number, series_id, reason in problems:
        dropped = f"left out series {series_id}: " if series_id in records else ""
        rwl.warnings.append(f"line {number}: {dropped}{reason}")
    if problems and (strict or not rwl.series):
        number, _, reason = problems[0]
        raise TucsonFormatError(reason, path=path, line=number)
    if not rwl.series:
        raise TucsonFormatError("the file has no ring widths", path=path)

    wide = sum(_median_width_mm(series) > _MAX_MEDIAN_WIDTH_MM for series in rwl.series.values())
    if wide:
        rwl.warnings.append(
            f"{wide} of {len(rwl.series)} series have a median width above {_MAX_MEDIAN_WIDTH_MM:g} mm "
            "in the unit of their stop marker; the file may use another unit"
        )
    return rwl


def _unreadable_line_reason(line: str) -> str:
    if "\t" in line:
        return "the line has tabs, but Tucson columns have a fixed width"
    return f"{line.rstrip()[:40]!r} is not a complete measurement line"


def _ends_inside_column(line: str) -> bool:
    return len(line) < _RWL_DATA_END and len(line) % 6 != 0 and not line[-1].isspace()


def _median_width_mm(series: RingWidthSeries) -> float:
    grown = series.values[series.values > 0]
    return float(np.median(grown)) * (series.unit_mm or 0.0) if grown.size else 0.0


def _lines_continue(lines: list[_RWLRecord]) -> bool | None:
    """Whether each line starts where the line before it ends. None when no pair of lines can show it."""
    links = [
        year + len(values) == next_year
        for (_, year, values), (_, next_year, _) in zip(lines, lines[1:])
        if not _RWL_UNITS_MM.keys() & set(values)
    ]
    return all(links) if links else None


def _resolve_negative_years(records: dict[str, list[_RWLRecord]]) -> list[tuple[int, str, str]]:
    """
    Settle lines such as ``ABCDEFG-1005``: ID ``ABCDEFG-`` in 1005, or ID ``ABCDEFG`` in -1005.

    Years only go up along a series, so two lines that follow each other show
    which reading is right. Without such a pair the year stays open, and the
    series is returned as a problem.
    """
    problems: list[tuple[int, str, str]] = []
    for series_id in [key for key in records if len(key) == 8 and key.endswith("-")]:
        lines = records[series_id]
        if any(year < 1000 for _, year, _ in lines):
            continue  # A space separates a shorter year from the ID.
        short_id = series_id[:7].rstrip()
        negative = [(number, -year, values) for number, year, values in lines] + records.get(short_id, [])
        if _lines_continue(negative):
            del records[series_id]
            records[short_id] = negative
        elif _lines_continue(lines) is None:
            number, year, _ = lines[0]
            problems.append((number, series_id, f"the year can be {year} or -{year}; use an ID of 6 characters"))
    return problems


def _assemble_rwl_series(
    series_id: str, records: list[_RWLRecord], lines: list[str]
) -> tuple[RingWidthSeries | None, list[str]]:
    """Put the values of one series on their years. Raise when a year or a width is in doubt."""
    # The stop marker is a property of each series, not of the file: ITRDB
    # files can mix 0.01 mm (999) and 0.001 mm (-9999) series.
    stop_marker = -9999 if any(-9999 in values for _, _, values in records) else 999
    unit_mm = _RWL_UNITS_MM[stop_marker]
    notes: list[str] = []
    year_to_value: dict[int, float] = {}
    line_of_year: dict[int, int] = {}
    unknown_codes: set[int] = set()
    segments: list[list[float]] = [[]]
    next_year: int | None = None
    stop_year: int | None = None

    for number, line_year, values in records:
        if next_year is not None and line_year != next_year:
            raise TucsonFormatError(
                f"series {series_id} continues in {line_year} instead of {next_year}", line=number
            )
        if stop_year is not None:
            segments.append([])
            if stop_marker == 999 and stop_year % 10 == 9 and line_year == stop_year + 1:
                notes.append(
                    f"line {number}: the 999 of series {series_id} in {stop_year} is read as a stop marker; "
                    "a ring of 9.99 mm looks the same"
                )
        stopped = stop_marker in values
        count = values.index(stop_marker) if stopped else len(values)
        if count > 10 or any(value not in (None, stop_marker) for value in values[count:]):
            raise TucsonFormatError(f"series {series_id} has a value after its stop marker", line=number)
        if not stopped and values[-1] == 999 and _ends_inside_column(lines[number - 1]):
            raise TucsonFormatError("the line ends inside the value '999'", line=number)

        for year, value in enumerate(values[:count], line_year):
            if year in line_of_year:
                raise TucsonFormatError(
                    f"series {series_id} has a second value for {year}; line {line_of_year[year]} has the first",
                    line=number,
                )
            line_of_year[year] = number
            # Blank or unreadable field: the year stays a gap (NaN).
            if value is None:
                continue
            # Standard Tucson missing-value sentinels inside active series
            if value < 0:
                if value not in _RWL_MISSING_CODES:
                    unknown_codes.add(value)
                continue
            if value * unit_mm > _MAX_WIDTH_MM:
                raise TucsonFormatError(
                    f"series {series_id} has an impossible width of {value * unit_mm:g} mm in {year}", line=number
                )
            year_to_value[year] = float(value)
            segments[-1].append(float(value))
        next_year = None if stopped else line_year + count
        stop_year = line_year + count if stopped else None

    first_line, last_line = records[0][0], records[-1][0]
    if next_year is not None:
        raise TucsonFormatError(
            f"series {series_id} has no stop marker (999 or -9999) after {next_year - 1}; the file may be cut",
            line=last_line,
        )
    if unknown_codes:
        codes = ", ".join(str(code) for code in sorted(unknown_codes))
        notes.append(f"line {first_line}: series {series_id} uses {codes}, read as missing rings")
    if not year_to_value:
        return None, [*notes, f"line {first_line}: series {series_id} has no measured rings"]

    start_year = min(year_to_value)
    end_year = max(year_to_value)
    if end_year > date.today().year:
        raise TucsonFormatError(f"series {series_id} ends in the future, in {end_year}", line=last_line)
    length = end_year - start_year + 1
    values_arr = np.full(length, np.nan, dtype=np.float64)
    for yr, val in year_to_value.items():
        values_arr[yr - start_year] = val

    bounds = np.concatenate(([-1], np.flatnonzero(values_arr != 0), [length]))
    absent = np.diff(bounds) - 1
    if absent.max() > _MAX_ABSENT_RINGS:
        year = start_year + int(bounds[absent.argmax()]) + 1
        raise TucsonFormatError(
            f"series {series_id} has {absent.max()} zero widths in a row from {year}", line=line_of_year[year]
        )

    medians = [float(np.median(grown)) for part in segments if len(grown := [w for w in part if w > 0]) >= 5]
    for before, after in zip(medians, medians[1:]):
        if max(before / after, after / before) > _MAX_SEGMENT_RATIO:
            notes.append(
                f"line {first_line}: the median width of series {series_id} changes from {before:g} to {after:g} "
                "at a break; the parts may use different units"
            )

    return RingWidthSeries(
        series_id=series_id,
        start_year=start_year,
        end_year=end_year,
        values=values_arr,
        unit_mm=unit_mm,
    ), notes


def _parse_rwl_line(
    line: str, notes: list[str] | None = None
) -> tuple[str, int, list[int | None], bool] | None:
    """
    Parse a single line of an RWL file.

    Standard Tucson format:
    - Cols 1-8: Series ID (left-justified, space-padded)
    - Cols 9-12: Year (right-justified)
    - Cols 13-18, 19-24, etc.: Ring width values (6 chars each, right-justified)

    Values are returned by fixed-width slot position: ``values[i]`` belongs to
    ``year + i``. A blank or non-numeric field followed by later values is
    returned as ``None`` so it leaves a gap instead of shifting later years.

    Raises ValueError when the line has a year and widths that do not fit the
    columns. ``notes`` collects readings that need a check.

    Returns:
        Tuple of (series_id, year, values, is_end_marker) or None if unparseable
    """
    notes = [] if notes is None else notes
    data = line[12:_RWL_DATA_END]
    if not any(char.isdigit() for char in data):
        return None

    series_id = line[:8].strip()
    year_field = line[8:12]
    # A 5-character negative year ("ABC01  -1005") borrows column 8 from the
    # ID field. Only accepted when a space separates the ID from the sign.
    if line[6:8] == " -" and line[8:12].isdigit():
        series_id = line[:7].strip()
        year_field = "-" + line[8:12]
    # The year must end in column 12: 1950 one column too far left reads as 950.
    if not _RWL_YEAR_FIELD.fullmatch(year_field):
        return None
    year = int(year_field)
    if not series_id:
        raise ValueError("the line has widths but no series ID")
    if "\t" in line.rstrip():
        raise ValueError(_unreadable_line_reason(line))
    if line[80:].strip():
        raise ValueError("the line has text after column 80; two lines may be joined")

    # One (column, end, text) per value. A value must lie inside one column.
    tokens = [(match.start() // 6, match.end(), match.group()) for match in re.finditer(r"\S+", data)]
    columns = [column for column, _, _ in tokens]
    texts = [text for _, _, text in tokens]
    runs_past_end = len(line) > _RWL_DATA_END and not line[71].isspace() and not line[72].isspace()
    if (
        runs_past_end
        or len(set(columns)) < len(columns)
        or any((end - 1) // 6 != column for column, end, _ in tokens)
    ):
        # A typing error can move values out of their columns. Their years are
        # still certain when each year of the decade has exactly one number.
        if (
            runs_past_end
            or tokens[0][1] != 6
            or len(texts) != 10 - year % 10
            or not all(_RWL_INTEGER.fullmatch(text) and int(text) not in _RWL_UNITS_MM for text in texts)
        ):
            raise ValueError("the widths do not fit the 6-character columns")
        notes.append(f"the widths of series {series_id} do not fit the columns; read as {len(texts)} numbers in order")
        return series_id, year, [int(text) for text in texts], False

    values: list[int | None] = [None] * (columns[-1] + 1)
    for column, _, text in tokens:
        if _RWL_INTEGER.fullmatch(text):
            values[column] = int(text)
        elif any(char.isdigit() for char in text):
            raise ValueError(f"{text!r} is not a whole number")
    # A stop marker may be out of line. A shorter width may be a longer one that was cut.
    markers = {str(marker) for marker in _RWL_UNITS_MM}
    if _ends_inside_column(line) and texts[-1] not in markers:
        raise ValueError(f"the line ends inside the value {texts[-1]!r}")
    if gaps := [str(year + column) for column, value in enumerate(values) if value is None]:
        notes.append(f"series {series_id} has no width for {', '.join(gaps)}")
    if any(end % 6 and text not in markers for _, end, text in tokens):
        notes.append(f"some widths of series {series_id} are not aligned to the right of their columns")
    # Some programs write the stop marker of a full decade in an 11th column.
    if line[_RWL_DATA_END:_RWL_DATA_END + 6].strip() in markers:
        values += [None] * (10 - len(values)) + [int(line[_RWL_DATA_END:_RWL_DATA_END + 6])]
    return series_id, year, values, any(value in _RWL_UNITS_MM for value in values)


# CRN integers are written right-justified in their fixed-width fields.
_CRN_INT_FIELD = re.compile(r" *-?\d+")
_CRN_DEPTH_FIELD = re.compile(r" *\d+| +")
_CRN_MISSING_VALUES = {9990, -999}

# One CRN slot: (index value, sample depth), or None for padding/missing.
type _CRNSlot = tuple[int, int] | None


def _parse_crn_data_line(line: str, id_width: int) -> tuple[str, int, list[_CRNSlot], str] | None:
    """
    Split a CRN line under a fixed-column layout (``id_width`` is 6 or 8).

    Returns ``(line_id, year, slots, problem)`` or None when the line is not a
    data line under this layout (header, statistics trailer, comment, text).
    ``slots[i]`` is the i-th 7-char value/depth pair, None when it is padding
    or missing. ``problem`` is empty when every pair is blank or has
    right-justified integers and the line ends on a pair boundary or with a
    label such as "STD". A line read under the correct layout looks like that.
    """
    data_start = id_width + 4
    if line.startswith("#") or len(line) < data_start + 7:
        return None

    line_id = line[:id_width].strip()
    year_field = line[id_width:data_start]
    # The three header lines carry " 1 ", " 2 ", " 3 " after the ID, which is
    # never a right-justified integer, so they are rejected here without a
    # year-range rule that would also drop early-year data lines.
    if not line_id or not _CRN_INT_FIELD.fullmatch(year_field):
        return None
    if "." in line[data_start:]:
        return None

    # Standard CRN has up to 10 value/depth pairs per line (7 chars each).
    body = line[data_start:data_start + 70].rstrip()
    body += " " * (-len(body) % 7)
    problem = "the line has more than ten values" if line[data_start + 70:data_start + 71].isdigit() else ""
    slots: list[_CRNSlot] = []
    numeric_pairs = 0
    has_depths = lacks_depth = False
    for pos in range(0, len(body), 7):
        pair = body[pos:pos + 7]
        if not pair.strip():
            slots.append(None)
            continue
        if not _CRN_INT_FIELD.fullmatch(pair[:4]) or not _CRN_DEPTH_FIELD.fullmatch(pair[4:]):
            problem = problem or f"{pair.rstrip()!r} is not a value with its number of samples"
        try:
            val = int(pair[:4])
            depth = 1 if pair[4:] == "   " else int(pair[4:])
        except ValueError:
            # Unreadable pair: keep the slot so later years do not shift.
            slots.append(None)
            continue
        numeric_pairs += 1
        has_depths |= pair[4:] != "   "
        if val in _CRN_MISSING_VALUES or depth <= 0:
            slots.append(None)
        else:
            slots.append((val, depth))
            lacks_depth |= pair[4:] == "   "

    if not numeric_pairs:
        return None
    if has_depths and lacks_depth:
        problem = problem or "a value has no number of samples"

    return line_id, int(year_field), slots, problem


def _has_crn_data(line: str, id_width: int) -> bool:
    """Tell if a line is meant to have values. This is also true if it is too damaged to be split."""
    if line.startswith("#") or line[6:9] in {" 1 ", " 2 ", " 3 "}:
        return False
    body = line[id_width:]
    # Header lines have names. The line after the data has decimal numbers.
    return sum(map(str.isdigit, body)) >= 10 and sum(map(str.isalpha, body)) < 3 and body.count(".") < 2


def _score_crn_layout(lines: list[str], id_width: int) -> tuple[int, int, int] | None:
    """
    Score how well a fixed-column layout explains the data lines of a file.

    Returns ``(decade_steps, clean_lines, data_lines)``: the number of
    consecutive data lines whose year advances to the next decade, the number
    of lines that parse cleanly, and the number of data lines. None when no
    line parses as data under this layout.
    """
    parsed = [p for p in (_parse_crn_data_line(line, id_width) for line in lines) if p is not None]
    if not parsed:
        return None
    first_id = parsed[0][0]
    parsed = [p for p in parsed if p[0] == first_id]
    decade_steps = sum(
        1
        for prev, nxt in zip(parsed, parsed[1:])
        if nxt[1] == prev[1] - prev[1] % 10 + 10
    )
    clean_lines = sum(1 for p in parsed if not p[3])
    return decade_steps, clean_lines, len(parsed)


def _detect_crn_layout(lines: list[str]) -> tuple[int, int] | None:
    """
    Detect the CRN fixed-column layout from all data lines of a file.

    Returns ``(id_width, data_start)`` where standard ITRDB CRN uses
    ``(6, 10)`` (6-char ID, 4-char year, 7-char value/depth pairs) and
    extended 8-char ID variants use ``(8, 12)``.

    A single line cannot settle this: an 8-char ID ending in digits also reads
    as a 6-char ID followed by a year. The layout whose years advance one
    decade per line, and whose value/depth pairs are well formed, wins; the
    standard 6-char layout wins ties.
    """
    best: tuple[tuple[int, int, int], int] | None = None
    for id_width in (6, 8):
        score = _score_crn_layout(lines, id_width)
        if score is not None and (best is None or score > best[0]):
            best = (score, id_width)
    if best is None:
        return None
    return best[1], best[1] + 4


def _crn_header_site_id(lines: list[str], id_width: int) -> str | None:
    """
    Site ID from the Tucson header lines that precede the data.

    Header lines are ``<6-char ID> 1 ...``, ``<ID> 2 ...``, ``<ID> 3 ...``.
    Data lines of ARSTAN-written files carry the chronology type instead
    (``STNDRD``, ``RESID``, ``ARSTAN``), so the header is the site-specific ID.
    """
    for line in lines:
        if _parse_crn_data_line(line, id_width) is not None:
            break
        if line[6:9] in {" 1 ", " 2 ", " 3 "} and line[:6].strip():
            return line[:6].strip()
    return None


def parse_crn_file(filepath: str | Path) -> Chronology | None:
    """
    Parse a Tucson format .crn chronology file.

    Supports standard ITRDB 6-char site-ID format (cols 1-6 ID, 7-10 year,
    11-80 ten 7-char value/depth pairs) as well as 8-char site-ID variants.
    Preserves exact calendar years across leading/internal `9990` missing codes.

    Returns None if the file has no chronology data. Raises TucsonFormatError if
    a data line is damaged or does not continue the line before it, for example
    because the file has several chronologies.
    """
    filepath = Path(filepath)

    lines = _split_lines(decode_text(filepath.read_bytes()))

    metadata = _parse_crn_header(lines)

    year_to_val: dict[int, float] = {}
    year_to_depth: dict[int, int] = {}
    data_line_id: str | None = None
    next_year: int | None = None
    next_line = ""  # The ID and the year that the next data line must have

    layout = _detect_crn_layout(lines)
    if layout is None:
        return None
    id_width, _ = layout

    for number, line in enumerate(lines, 1):
        parsed = _parse_crn_data_line(line, id_width)
        if parsed is None:
            # The rest of a file that was cut can be shorter than the ID and the year.
            cut = next_line and line.strip() and (line.startswith(next_line) or next_line.startswith(line))
            if cut or _has_crn_data(line, id_width):
                raise TucsonFormatError("cannot read this line of values", path=filepath, line=number)
            continue

        line_id, line_year, slots, problem = parsed

        # Slot 0 normally holds the year in the year field. A first line that
        # starts mid-decade comes in two forms:
        #   - the year field is the true first year but the slots stay
        #     decade-aligned, with 9990 padding before it (1641 -> slot 1);
        #   - the values simply start at slot 0 (RWL style).
        # Leading padding up to the year's position in its decade identifies
        # the first form. Python's floor modulo keeps negative years right.
        offset = line_year % 10
        if offset and all(cell is None for cell in slots[:offset]):
            line_year -= offset

        if not problem and data_line_id is not None:
            if line_id != data_line_id:
                problem = f"the ID changes from {data_line_id!r} to {line_id!r}"
            elif line_year != next_year:
                problem = f"the values start in {line_year}, but the line before ends in {next_year - 1}"
            if problem:
                problem += ". A file must have one chronology without missing lines"
        if problem:
            raise TucsonFormatError(problem, path=filepath, line=number)
        data_line_id = line_id
        next_year = line_year + (len(slots) if line_year % 10 else 10)
        next_line = f"{line_id:<{id_width}}{next_year:>4}"

        for slot, cell in enumerate(slots):
            if cell is None:
                continue
            year_to_val[line_year + slot] = float(cell[0])
            year_to_depth[line_year + slot] = cell[1]

    if not year_to_val:
        return None

    start_year = min(year_to_val)
    end_year = max(year_to_val)
    length = end_year - start_year + 1
    values_arr = np.full(length, np.nan, dtype=np.float64)
    depth_arr = np.zeros(length, dtype=np.int32)
    for yr, val in year_to_val.items():
        idx = yr - start_year
        values_arr[idx] = val
        depth_arr[idx] = year_to_depth[yr]

    return Chronology(
        site_id=_crn_header_site_id(lines, id_width) or data_line_id or filepath.stem,
        site_name=metadata.get("site_name", ""),
        species=metadata.get("species", ""),
        start_year=start_year,
        end_year=end_year,
        values=values_arr,
        sample_depth=depth_arr,
        latitude=metadata.get("latitude"),
        longitude=metadata.get("longitude"),
        elevation=metadata.get("elevation"),
        state=metadata.get("state"),
    )


def _parse_crn_header(lines: list[str]) -> dict:
    """Extract metadata from CRN file header lines."""
    header = parse_noaa_template("\n".join(lines[:20]))
    return {
        "species": header.species,
        "state": header.state or None,
        "latitude": header.latitude,
        "longitude": header.longitude,
        "elevation": header.elevation,
    }


def load_measurements_csv(filepath: str | Path) -> pd.DataFrame:
    """Read widths without silently removing unindexed gaps or renaming duplicate columns."""
    filepath = Path(filepath)
    try:
        with filepath.open(encoding="utf-8-sig", newline="") as stream:
            headings = next(csv.reader(stream), [])
            if not headings:
                raise ValueError(f"Missing measurement CSV header in {filepath}")
            stream.seek(0)
            # Pandas auto-renames duplicate headings. Validate the original names instead.
            df = pd.read_csv(stream, skip_blank_lines=False)
    except UnicodeDecodeError:
        raise ValueError(
            f"{filepath.name} is not a CSV file in UTF-8. If it comes from a spreadsheet, save it as CSV UTF-8."
        ) from None
    if len(headings) != len(df.columns) or not isinstance(df.index, pd.RangeIndex):
        raise ValueError(f"Unexpected column count in {filepath}")
    df.columns = headings
    return validate_measurement_frame(df, filepath)


def validate_measurement_frame(frame: pd.DataFrame, filepath: Path = Path("measurements")) -> pd.DataFrame:
    """Validate widths and any supplied coordinates, leaving the caller's frame intact."""
    df = frame.copy()
    df.columns = [str(column).strip().lower() for column in df.columns]
    if any(not column for column in df.columns) or df.columns.duplicated().any():
        raise ValueError(f"Invalid measurement CSV header in {filepath}: column names must be unique and non-empty")
    if "width" in df.columns and "width_mm" in df.columns:
        raise ValueError(f"Ambiguous width columns in {filepath}: choose width or width_mm")

    if "width" not in df.columns:
        if "width_mm" in df.columns:
            df = df.rename(columns={"width_mm": "width"})
        else:
            coordinate_columns = {"year", "calendar_year", "ring_index"}
            width_columns = [column for column in df.columns if column not in coordinate_columns]
            if len(width_columns) == 1:
                df = df.rename(columns={width_columns[0]: "width"})

    if "width" not in df.columns:
        raise ValueError(f"Could not identify ring width column in {filepath}")
    if df.empty:
        raise ValueError(f"No measurement rows found in {filepath}")

    # Keep each source row in place. A blank width is an unknown ring at that
    # index and must not shift every later ring toward the pith.
    raw_widths = df["width"]
    widths = pd.to_numeric(raw_widths, errors="coerce")
    invalid_width = raw_widths.notna() & raw_widths.astype(str).str.strip().ne("") & widths.isna()
    if invalid_width.any():
        row = int(np.flatnonzero(invalid_width.to_numpy())[0]) + 2
        raise ValueError(f"Invalid ring width in {filepath} at CSV row {row}")
    if np.isinf(widths.to_numpy(dtype=np.float64)).any():
        row = int(np.flatnonzero(np.isinf(widths.to_numpy(dtype=np.float64)))[0]) + 2
        raise ValueError(f"Non-finite ring width in {filepath} at CSV row {row}")
    if (widths.dropna() < 0).any():
        row = int(np.flatnonzero((widths < 0).fillna(False).to_numpy())[0]) + 2
        raise ValueError(f"Negative ring width in {filepath} at CSV row {row}")
    df["width"] = widths.astype(np.float64)

    if "ring_index" in df.columns:
        indices = _measurement_coordinates(df["ring_index"], "ring_index", filepath)
        expected = np.arange(1, len(df) + 1, dtype=np.int64)
        if not np.array_equal(indices, expected):
            bad = int(np.flatnonzero(indices != expected)[0])
            raise ValueError(
                f"Ring indices in {filepath} must be consecutive from 1; "
                f"CSV row {bad + 2} has index {indices[bad]} instead of {expected[bad]}"
            )

    # Calendar coordinates, when included, must be one year apart and unique.
    # Width gaps remain valid because their year and ring index still identify
    # the missing observation's position.
    validated_years: dict[str, np.ndarray] = {}
    for column in ("calendar_year", "year"):
        if column not in df.columns:
            continue
        calendar_years = _measurement_coordinates(df[column], column, filepath)
        validated_years[column] = calendar_years
        if len(calendar_years) > 1 and not np.all(np.diff(calendar_years) == 1):
            bad = int(np.flatnonzero(np.diff(calendar_years) != 1)[0])
            raise ValueError(
                f"{column} values in {filepath} must be unique and consecutive; "
                f"CSV rows {bad + 2} and {bad + 3} are {calendar_years[bad]} and {calendar_years[bad + 1]}"
            )
    if "calendar_year" in validated_years and "year" in validated_years:
        if not np.array_equal(validated_years["calendar_year"], validated_years["year"]):
            raise ValueError(f"year and calendar_year columns disagree in {filepath}")

    if "year" not in df.columns:
        if "calendar_year" in df.columns:
            df["year"] = df["calendar_year"]
        else:
            df["year"] = np.arange(1, len(df) + 1, dtype=np.int64)

    keep = [col for col in ["year", "calendar_year", "ring_index", "width"] if col in df.columns]
    return df[keep]


def _measurement_coordinates(values: pd.Series, name: str, filepath: Path) -> np.ndarray:
    numeric = pd.to_numeric(values, errors="coerce").to_numpy(dtype=np.float64)
    if not np.isfinite(numeric).all() or not np.equal(numeric, np.floor(numeric)).all():
        row = int(np.flatnonzero(~np.isfinite(numeric) | (numeric != np.floor(numeric)))[0]) + 2
        raise ValueError(f"Invalid {name} in {filepath} at CSV row {row}: expected an integer")
    if (np.abs(numeric) > 10_000_000).any():
        raise ValueError(f"Invalid {name} in {filepath}: coordinate is outside a supported range")
    return numeric.astype(np.int64)


def load_measurement_session(filepath: str | Path) -> pd.DataFrame:
    """Load canonical widths from a saved measurement session JSON file."""
    filepath = Path(filepath)
    try:
        payload = json.loads(filepath.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"Could not read measurement session {filepath}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"Invalid measurement session {filepath}: expected a JSON object")

    schema_version = payload.get("schema_version", 1)
    if schema_version == 3:
        raise ValueError(
            f"{filepath.name} is a session of the workbench. Open the sample in the workbench, "
            "go to the page Report and create the file 'Ring widths as a table'. "
            "This command reads that CSV file."
        )
    if (
        isinstance(schema_version, bool)
        or not isinstance(schema_version, int)
        or schema_version not in (1, 2)
    ):
        raise ValueError(
            f"Measurement session {filepath} has unsupported schema version "
            f"{schema_version!r}; expected 1 or 2"
        )

    widths = payload.get("exported_widths_mm_oldest_to_newest", [])
    if not isinstance(widths, list) or not widths:
        raise ValueError("Measurement session does not contain exported widths")
    export_orientation = payload.get("export_orientation")
    if export_orientation is not None and export_orientation != "oldest_to_newest":
        raise ValueError(
            f"Measurement session {filepath} has unsupported export orientation "
            f"{export_orientation!r}; expected 'oldest_to_newest'"
        )
    if payload.get("is_finalized") is False:
        raise ValueError(f"Measurement session {filepath} is not finalized")
    measured_orientation = payload.get("measured_orientation")
    if measured_orientation is not None and measured_orientation != "bark_to_pith":
        raise ValueError(
            f"Measurement session {filepath} has unsupported measured orientation "
            f"{measured_orientation!r}; expected 'bark_to_pith'"
        )
    measurement_count = payload.get("measurement_count")
    if measurement_count is not None and measurement_count != len(widths):
        raise ValueError(
            f"Measurement session {filepath} declares {measurement_count} measurements "
            f"but contains {len(widths)} widths"
        )

    try:
        numeric_widths = np.asarray(widths, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Measurement session {filepath} contains non-numeric widths") from exc
    if numeric_widths.ndim != 1 or not np.isfinite(numeric_widths).all() or (numeric_widths < 0).any():
        raise ValueError(f"Measurement session {filepath} must contain finite, non-negative widths")

    bark_to_pith = payload.get("ring_widths_mm_bark_to_pith")
    bark_widths: np.ndarray | None = None
    if bark_to_pith is not None:
        try:
            bark_widths = np.asarray(bark_to_pith, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Measurement session {filepath} contains invalid bark-to-pith widths") from exc
        if bark_widths.ndim != 1 or bark_widths.shape != numeric_widths.shape or not np.isfinite(
            bark_widths
        ).all() or (bark_widths < 0).any():
            raise ValueError(f"Measurement session {filepath} contains invalid bark-to-pith widths")
        if not np.allclose(
            bark_widths[::-1], numeric_widths, rtol=1e-9, atol=1e-12
        ):
            raise ValueError(f"Measurement session {filepath} has inconsistent orientation exports")

    boundaries = payload.get("ring_boundaries_px")
    dpi = payload.get("dpi")
    boundary_positions: np.ndarray | None = None
    if boundaries is not None and boundaries != []:
        try:
            boundary_positions = np.asarray(boundaries, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Measurement session {filepath} contains invalid ring boundaries") from exc
        if (
            boundary_positions.ndim != 1
            or boundary_positions.size != numeric_widths.size + 1
            or not np.isfinite(boundary_positions).all()
            or (boundary_positions < 0).any()
            or not np.equal(boundary_positions, np.floor(boundary_positions)).all()
            or not np.all(np.diff(boundary_positions) > 0)
        ):
            raise ValueError(f"Measurement session {filepath} has inconsistent ring boundaries")

    boundaries_mm = payload.get("ring_boundaries_mm")
    if boundaries_mm == []:
        boundaries_mm = None
    if schema_version == 2 and boundaries_mm is None:
        raise ValueError(
            f"Measurement session {filepath} uses schema version 2 but has no millimeter ring boundaries"
        )
    if boundaries_mm is not None:
        try:
            boundary_positions_mm = np.asarray(boundaries_mm, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Measurement session {filepath} contains invalid millimeter ring boundaries") from exc
        if (
            boundary_positions_mm.ndim != 1
            or boundary_positions_mm.size != numeric_widths.size + 1
            or not np.isfinite(boundary_positions_mm).all()
            or (boundary_positions_mm < 0).any()
            or not np.all(np.diff(boundary_positions_mm) > 0)
        ):
            raise ValueError(f"Measurement session {filepath} has inconsistent millimeter ring boundaries")
        expected_bark_widths = np.diff(boundary_positions_mm)
        if bark_widths is not None and not np.allclose(
            bark_widths, expected_bark_widths, rtol=1e-9, atol=1e-12
        ):
            raise ValueError(
                f"Measurement session {filepath} has bark-to-pith widths inconsistent with its millimeter boundaries"
            )
        exported_from_boundaries = expected_bark_widths[::-1]
        if not np.allclose(
            exported_from_boundaries, numeric_widths, rtol=1e-9, atol=1e-12
        ):
            raise ValueError(
                f"Measurement session {filepath} has exported widths inconsistent with its millimeter boundaries"
            )
    elif boundary_positions is not None and dpi is not None:
        # Schema v1 and older sessions treated profile indices as image pixels.
        # Retain that interpretation only when real cumulative path distances
        # were not saved.
        try:
            dpi_value = float(dpi)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Measurement session {filepath} has invalid scan DPI") from exc
        if not np.isfinite(dpi_value) or dpi_value <= 0:
            raise ValueError(f"Measurement session {filepath} has invalid scan DPI")
        expected_bark_widths = np.diff(boundary_positions) * 25.4 / dpi_value
        if bark_widths is not None and not np.allclose(
            bark_widths,
            expected_bark_widths,
            rtol=1e-7,
            atol=1e-9,
        ):
            raise ValueError(f"Measurement session {filepath} has widths inconsistent with its boundaries")

    return pd.DataFrame(
        {
            "ring_index": range(1, len(numeric_widths) + 1),
            "width": numeric_widths,
        }
    )
