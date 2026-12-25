"""
Property and fuzz tests for the RWL and CRN parsers, with a fixed seed.

The rule: a damaged file raises TucsonFormatError with its path and line, or
gives only right widths on right years, or reports the doubtful reading in
``warnings``. It never raises another exception type.

``render`` and ``random_chronology`` below write Tucson text on their own, so
these tests do not depend on the production writer.
"""

import math
import pickle
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest

from dendro.reference.tucson_parser import TucsonFormatError, parse_crn_file, parse_rwl_file

SEED = 20261224
MARKERS = {0.01: 999, 0.001: -9999}


@dataclass
class Truth:
    """One series: a value per year. None is a gap that a stop marker opens, a negative value is a code."""

    series_id: str
    start: int
    values: list[int | None]
    unit: float

    def widths(self) -> dict[int, float]:
        return {self.start + i: float(v) for i, v in enumerate(self.values) if v is not None and v >= 0}


def random_id(rng: random.Random, longest: int) -> str:
    body = "".join(rng.choice("ABCXYZ0123456789-") for _ in range(rng.randint(1, longest)))
    if len(body) > 4 and rng.random() < 0.2:
        body = body[:2] + " " + body[3:]
    # The last character is never "-": that case has its own tests.
    return (body[:-1] + rng.choice("ABC123")).strip()


def random_truth(rng: random.Random, series_id: str, start: int | None = None) -> Truth:
    unit = rng.choice([0.01, 0.001])
    widest = 900 if unit == 0.01 else 9000
    count = rng.randint(1, 60)
    values: list[int | None] = [rng.choice([0, rng.randint(1, widest)]) if rng.random() < 0.1 else rng.randint(1, widest) for _ in range(count)]
    if count > 12 and rng.random() < 0.4:
        first = rng.randint(3, count - 6)
        values[first:first + rng.randint(1, 4)] = [None] * min(rng.randint(1, 4), count - first - 1)
    elif count > 4 and rng.random() < 0.3:
        values[rng.randint(1, count - 2)] = rng.choice([-999, -8888, -8, -7, -888])
    if start is None:
        start = rng.choice([rng.randint(-4000, -1000), rng.randint(-999, 999), rng.randint(1000, 1960)])
    return Truth(series_id, start, values, unit)


def random_truths(rng: random.Random) -> list[Truth]:
    truths: dict[str, Truth] = {}
    for _ in range(rng.randint(1, 4)):
        truth = random_truth(rng, "")
        # A 5-character negative year needs a space in column 7.
        truth.series_id = random_id(rng, 6 if truth.start < -999 else 8)
        truths.setdefault(truth.series_id, truth)
    return list(truths.values())


def render(truth: Truth) -> list[str]:
    """Independent RWL writer: one line per decade, a stop marker before each gap and at the end."""
    marker = MARKERS[truth.unit]
    lines: list[str] = []
    fields: list[int] = []
    line_year = truth.start

    def flush() -> None:
        nonlocal fields
        if fields:
            year = f"{line_year:>4}" if line_year > -1000 else f"{line_year}"
            lines.append(f"{truth.series_id:<{12 - len(year)}}{year}" + "".join(f"{v:>6}" for v in fields))
        fields = []

    open_segment = False
    for offset, value in enumerate([*truth.values, None]):
        year = truth.start + offset
        if value is None:
            if open_segment:
                if year % 10 == 0:
                    flush()
                if not fields:
                    line_year = year
                fields.append(marker)
                flush()
                open_segment = False
            continue
        if not open_segment or year % 10 == 0:
            flush()
            line_year = year
        fields.append(value)
        open_segment = True
    return lines


def header(rng: random.Random) -> list[str]:
    return rng.choice([
        [],
        ["ABC    1 Test Ridge                                         TSCA",
         "ABC    2 New Hampshire Eastern Hemlock  650M  4412-07130    __    1702 1991",
         "ABC    3 A. Tester"],
        ["855   CC TEST RIDGE 1500", "855   CC MAINE  RED SPRUCE", "855   CC A. TESTER"],
        ["# comment 1234"],
    ])


def write(path: Path, text: str, encoding: str = "utf-8") -> Path:
    path.write_bytes(text.encode(encoding))
    return path


def widths(series) -> dict[int, float]:
    return {int(year): float(value) for year, value in zip(series.years, series.values) if not math.isnan(value)}


def assert_matches(rwl, truths: list[Truth]) -> None:
    expected = {truth.series_id: truth for truth in truths if truth.widths()}
    assert set(rwl.series) == set(expected)
    for series_id, series in rwl.series.items():
        truth = expected[series_id]
        assert widths(series) == truth.widths(), series_id
        assert series.unit_mm == truth.unit
        assert series.length == series.end_year - series.start_year + 1


def test_valid_files_read_back_exactly(tmp_path):
    rng = random.Random(SEED)
    path = tmp_path / "valid.rwl"
    for _ in range(400):
        truths = random_truths(rng)
        text = "\n".join([*header(rng), *(line for truth in truths for line in render(truth))]) + "\n"
        rwl = parse_rwl_file(write(path, text))
        assert_matches(rwl, truths)


@pytest.mark.parametrize("line_end", ["\r\n", "\r", "\r\r\n"])
def test_line_ends_and_padding_do_not_change_the_reading(tmp_path, line_end):
    rng = random.Random(SEED + 1)
    path = tmp_path / "ends.rwl"
    for _ in range(60):
        truths = random_truths(rng)
        lines = [line.ljust(rng.choice([0, 72, 80])) for truth in truths for line in render(truth)]
        text = line_end.join([*header(rng), *lines]) + rng.choice(["", line_end])
        assert_matches(parse_rwl_file(write(path, text)), truths)


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "latin-1", "cp1252"])
def test_accents_in_the_header_do_not_move_columns(tmp_path, encoding):
    truth = Truth("ÉTÉ01", 1955, [120, 130, 140, 150, 160, 170], 0.01)
    lines = ["CAN    1 Lac à l'Écluse                                    PCMA", *render(truth)]
    rwl = parse_rwl_file(write(tmp_path / "accent.rwl", "\n".join(lines) + "\n", encoding))
    assert_matches(rwl, [truth])


def test_header_lines_can_have_numbers(tmp_path):
    truth = Truth("SAM01", 1955, [120, 130, 140, 150, 160, 170], 0.01)
    lines = [
        "SAM    1 1950 Old Forest Road 12                             PCRU",
        "SAM    2 NH  RED SPRUCE  1200 M  44 10 71 30  1955 1960",
        "SAM    2 NH  RED SPRUCE   1200  1955  1960",
        "SAM    3 A. TESTER                                                 06 08 74",
    ]
    rwl = parse_rwl_file(write(tmp_path / "numbers.rwl", "\n".join([*lines, *render(truth)]) + "\n"))
    assert_matches(rwl, [truth])


def damage(rng: random.Random, text: str) -> tuple[str, str]:
    """One random fault of the kind that a bad transfer or a hand edit makes."""
    lines = text.splitlines(keepends=True)
    row = rng.randrange(len(lines))
    spot = rng.randrange(len(text))
    kind = rng.choice(["cut", "drop line", "repeat line", "swap lines", "drop character", "add character", "tabs"])
    if kind == "cut":
        return kind, text[:spot]
    if kind == "drop line":
        return kind, "".join(lines[:row] + lines[row + 1:])
    if kind == "repeat line":
        return kind, "".join(lines[:row + 1] + lines[row:])
    if kind == "swap lines":
        other = rng.randrange(len(lines))
        lines[row], lines[other] = lines[other], lines[row]
        return kind, "".join(lines)
    if kind == "drop character":
        return kind, text[:spot] + text[spot + 1:]
    if kind == "add character":
        return kind, text[:spot] + rng.choice(" 0159-xé\t\x00.") + text[spot:]
    lines[row] = "\t".join(lines[row].split()) + "\n"
    return kind, "".join(lines)


@pytest.mark.parametrize("strict", [True, False])
def test_damage_gives_an_error_a_warning_or_right_widths(tmp_path, strict):
    rng = random.Random(SEED + 2)
    path = tmp_path / "damaged.rwl"
    outcomes = {"error": 0, "warning": 0, "right": 0}
    for _ in range(3000):
        truths = random_truths(rng)
        text = "\n".join([*header(rng), *(line for truth in truths for line in render(truth))]) + "\n"
        kind, damaged = damage(rng, text)
        write(path, damaged)
        try:
            rwl = parse_rwl_file(path, strict=strict)
        except TucsonFormatError as exc:
            assert str(path) in str(exc)
            assert exc.line is not None or exc.reason == "the file has no ring widths"
            outcomes["error"] += 1
            continue
        original = {truth.series_id: truth.widths() for truth in truths}
        wrong = [
            (series_id, year, value)
            for series_id, series in rwl.series.items()
            for year, value in widths(series).items()
            if original.get(series_id, {}).get(year) != value
        ]
        assert not wrong or rwl.warnings, (kind, wrong[:3], damaged)
        outcomes["warning" if rwl.warnings else "right"] += 1
    assert min(outcomes.values()) > 50, outcomes


def test_random_bytes_only_raise_the_format_error(tmp_path):
    rng = random.Random(SEED + 3)
    path = tmp_path / "noise.rwl"
    alphabet = b"  0123456789-9ABCxyz#.\t\n\r\x00\x1a\xe9\xff"
    for _ in range(1500):
        noise = bytes(rng.choice(alphabet) for _ in range(rng.randint(0, 300)))
        if rng.random() < 0.5:
            noise = b"SAMPLE011950   120   130   140   999\n" + noise
        path.write_bytes(noise)
        for strict in (True, False):
            try:
                parse_rwl_file(path, strict=strict)
            except TucsonFormatError as exc:
                assert str(path) in str(exc)


FULL = "".join(f"{100 + i:>6}" for i in range(10))


@pytest.mark.parametrize(
    "content, line, reason",
    [
        ("", None, "no ring widths"),
        ("# only a comment\n", None, "no ring widths"),
        ("ABC    1 Header only\n", None, "no ring widths"),
        ("SAMPLE011950   120   13\n", 1, "ends inside the value '13'"),
        (f"SAMPLE011950{FULL}\nSAMPLE011960   120   130\n", 2, "no stop marker"),
        (f"SAMPLE011950   120   130\nSAMPLE011960{FULL}\nSAMPLE011970   999\n", 2, "continues in 1960 instead of 1952"),
        (f"SAMPLE011950{FULL}\nSAMPLE01196\n", 2, "not a complete measurement line"),
        # In a 0.001 mm series 999 is a width, and here it lost its last digit.
        ("SAMPLE011958  1200  999\nSAMPLE011960  1300 -9999\n", 1, "ends inside the value '999'"),
        ("SAMPLE01\t1950\t120\t130\t999\n", 1, "tabs"),
        ("SAMPLE011950\t120\t130\t999\n", 1, "tabs"),
        (f"SAMPLE011950{FULL}\nSAMPLE011950{FULL}\nSAMPLE011960   999\n", 2, "continues in 1950 instead of 1960"),
        ("SAMPLE011950   120   999\nSAMPLE021950   120   999\nSAMPLE011950   130   999\n", 3, "second value for 1950"),
        ("SAMPLE011950   120123456   999\n", 1, "do not fit"),
        ("SAMPLE011950   120 99999   999\n", 1, "impossible width of 999.99 mm"),
        ("SAMPLE019940   120   130   999\n", 1, "in the future"),
        ("SAMPLE011950   120   1.3   999\n", 1, "'1.3' is not a whole number"),
        ("SAMPLE011950   120   999   130\n", 1, "after its stop marker"),
        ("        1950   120   130   999\n", 1, "no series ID"),
        # One missing space: 1950 would read as the year 950.
        ("SAMPLE1 1950   120   130   999\nSAMPLE1950   120   130   999\n", 2, "not a complete measurement line"),
        ("SAMPLE0119S0   120   130   999\nSAMPLE021950   120   999\n", 1, "not a complete measurement line"),
        # A damaged first line can look like a header line, because of its ID or two wrong letters.
        (f"SAMPLE 1 950{FULL[:-2]} 9\nSAMPLE 1 960   120   999\n", 1, "do not fit"),
        (f"SAMPLE 1 9S0{FULL}\nSAMPLE 1 960   120   999\n", 1, "not a complete measurement line"),
        (f"SAMPLE0119SO{FULL}\nSAMPLE011960   120   999\n", 1, "not a complete measurement line"),
        # The header lost its last line end.
        (f"SAM    3 A. TesterSAMPLE011950{FULL}\nSAMPLE011960   120   999\n", 1, "not a complete measurement line"),
        (f"SAMPLE011950{FULL}\nSAMPLE011960{'     0' * 10}\n" + "".join(
            f"SAMPLE01{year}{'     0' * 10}\n" for year in range(1970, 2020, 10)) + "SAMPLE012020   120   999\n",
         2, "60 zero widths in a row from 1960"),
    ],
)
def test_each_fault_names_the_file_the_line_and_the_reason(tmp_path, content, line, reason):
    path = write(tmp_path / "fault.rwl", content)
    with pytest.raises(TucsonFormatError) as caught:
        parse_rwl_file(path)
    assert caught.value.line == line
    assert str(path) in str(caught.value) and reason in str(caught.value)
    assert (f"line {line}" in str(caught.value)) == (line is not None)


def test_lenient_mode_leaves_out_only_the_damaged_series(tmp_path):
    good = render(Truth("GOOD01", 1950, list(range(100, 125)), 0.01))
    bad = render(Truth("BAD01", 1950, list(range(100, 125)), 0.01))
    path = write(tmp_path / "mixed.rwl", "\n".join([*good, bad[0], bad[2]]) + "\n")
    with pytest.raises(TucsonFormatError, match="line 5: series BAD01 continues in 1970 instead of 1960"):
        parse_rwl_file(path)
    rwl = parse_rwl_file(path, strict=False)
    assert list(rwl.series) == ["GOOD01"]
    assert rwl.warnings == ["line 5: left out series BAD01: series BAD01 continues in 1970 instead of 1960"]


def test_error_survives_a_process_boundary(tmp_path):
    path = write(tmp_path / "empty.rwl", "")
    with pytest.raises(TucsonFormatError) as caught:
        parse_rwl_file(path)
    copy = pickle.loads(pickle.dumps(caught.value))
    assert (str(copy), copy.path, copy.line) == (str(caught.value), path, None)


def test_only_ten_columns_are_data(tmp_path):
    """MD007, MD008 and VA020 print the number of rings of each line after column 72."""
    first = "  3996  1856" + "".join(f"{v:>6}" for v in (221, 181, 283, 200)) + " " * 43 + "4"
    second = f"  3996  1860{FULL}" + " " * 6 + "10"
    last = "  3996  1870   233   999" + " " * 55 + "1"
    rwl = parse_rwl_file(write(tmp_path / "count.rwl", "\n".join([first, second, last]) + "\n"))
    series = rwl.series["3996"]
    assert (series.start_year, series.end_year) == (1856, 1870)
    assert series.values.tolist() == [221.0, 181.0, 283.0, 200.0, *(100.0 + i for i in range(10)), 233.0]
    assert not rwl.warnings


def test_stop_marker_in_an_eleventh_column(tmp_path):
    """Dendro wrote this form for a full last decade before the RWL writer existed."""
    rwl = parse_rwl_file(write(tmp_path / "eleven.rwl", f"OLD01   1950{FULL} -9999\n"))
    assert rwl.series["OLD01"].values.tolist() == [100.0 + i for i in range(10)]
    assert rwl.series["OLD01"].unit_mm == 0.001


def test_line_shifted_by_one_column_is_read_in_order_and_reported(tmp_path):
    """MI036 HMCYB20B has this line. The NOAA table gives 0.28 mm for 2007."""
    content = (
        "HMCYB20B2000    47    89    62    43    52    52    000   28    45    25\n"
        "HMCYB20B2010    31   999\n"
    )
    rwl = parse_rwl_file(write(tmp_path / "shift.rwl", content))
    series = rwl.series["HMCYB20B"].to_series()
    assert series.loc[2000:2010].tolist() == [47, 89, 62, 43, 52, 52, 0, 28, 45, 25, 31]
    assert rwl.warnings == [
        "line 1: the widths of series HMCYB20B do not fit the columns; read as 10 numbers in order"
    ]


@pytest.mark.parametrize("first_year", [-1005, -2375, -1001])
def test_seven_character_id_that_touches_a_negative_year(tmp_path, first_year):
    values = list(range(100, 130))
    lines = []
    for decade in sorted({(first_year + i) // 10 * 10 for i in range(30)}):
        years = [y for y in range(max(decade, first_year), min(decade + 10, first_year + 30))]
        year = f"{years[0]:>5}"
        lines.append(f"ABCDEFG{year}" + "".join(f"{values[y - first_year]:>6}" for y in years))
    lines[-1] += "   999"
    series = parse_rwl_file(write(tmp_path / "touch.rwl", "\n".join(lines) + "\n")).series
    assert list(series) == ["ABCDEFG"]
    assert series["ABCDEFG"].start_year == first_year
    assert series["ABCDEFG"].values.tolist() == values


def test_eight_character_id_that_ends_in_a_hyphen(tmp_path):
    lines = [f"ABCDEFG-1950{FULL}", "ABCDEFG-1960   120   999"]
    series = parse_rwl_file(write(tmp_path / "hyphen.rwl", "\n".join(lines) + "\n")).series
    assert list(series) == ["ABCDEFG-"] and series["ABCDEFG-"].start_year == 1950
    # One line alone fits both readings.
    with pytest.raises(TucsonFormatError, match="the year can be 1005 or -1005"):
        parse_rwl_file(write(tmp_path / "open.rwl", "ABCDEFG-1005   120   130   999\n"))


def test_unit_change_inside_a_series_is_reported(tmp_path):
    """MA023 ACU04A goes from 0.0001 mm to 0.001 mm at a break. The values stay as written."""
    coarse, fine = [27100, 25990, 19100, 21000, 18000], [1092, 1100, 1200, 980, 1010]
    content = (
        "ACU04A  1950" + "".join(f"{v:>6}" for v in coarse) + " -9999\n"
        "ACU04A  1960" + "".join(f"{v:>6}" for v in fine) + " -9999\n"
    )
    rwl = parse_rwl_file(write(tmp_path / "units.rwl", content))
    assert np.array_equal(rwl.series["ACU04A"].values, [*coarse, *[np.nan] * 5, *fine], equal_nan=True)
    assert len(rwl.warnings) == 1 and "changes from 21000 to 1092 at a break" in rwl.warnings[0]


def test_widths_too_large_for_their_marker_are_reported(tmp_path):
    """ME033 uses the 0.01 mm marker, but its widths are 0.001 mm."""
    rwl = parse_rwl_file(write(tmp_path / "wide.rwl", "541-E   1990  1404  1248  1453   999\n"))
    assert rwl.series["541-E"].unit_mm == 0.01
    assert len(rwl.warnings) == 1 and "1 of 1 series have a median width above 10 mm" in rwl.warnings[0]


def test_full_decade_999_and_unknown_codes_are_reported(tmp_path):
    fields = "".join(f"{v:>6}" for v in [100, 110, -1, 120, 130, 140, 150, 160, 170, 999])
    rwl = parse_rwl_file(write(tmp_path / "doubt.rwl", f"AAA01   1950{fields}\nAAA01   1960   120   999\n"))
    series = rwl.series["AAA01"].to_series()
    assert np.isnan(series[1952]) and np.isnan(series[1959]) and series[1960] == 120
    assert any("in 1959 is read as a stop marker" in warning for warning in rwl.warnings)
    assert any("uses -1, read as missing rings" in warning for warning in rwl.warnings)


def random_chronology(rng: random.Random) -> tuple[str, dict[int, tuple[int, int]]]:
    """A CRN file in the forms that NOAA has, and its index values with their numbers of samples."""
    id_width = rng.choice([6, 6, 8])
    series_id = random_id(rng, id_width)
    start = rng.choice([rng.randint(-900, -1), rng.randint(0, 999), rng.randint(1000, 1900)])
    years = range(start, start + rng.randint(1, 90))
    truth = {year: (rng.randint(1, 3000), rng.randint(1, 150)) for year in years if rng.random() < 0.97}
    decade_aligned, label = rng.random() < 0.3, rng.choice(["", "", "  STD", " AZ01234", "WA"])
    lines = header(rng)
    for decade in range(start - start % 10, years[-1] + 1, 10):
        year = decade if decade_aligned else max(start, decade)
        cells = (truth.get(year, (9990, 0)) for year in range(decade, decade + 10))
        pairs = "".join(f"{value:>4}{depth:>3}" for value, depth in cells)
        lines.append(f"{series_id:<{id_width}}{year:>4}{pairs}{label}")
    if rng.random() < 0.3:
        lines.append(f"ABC   {len(truth):>4}  .405  .449  .420 .98377 297.1000")
    return "\n".join(lines) + "\n", truth


def index_values(chronology) -> dict[int, tuple[float, int]]:
    rows = zip(chronology.years, chronology.values, chronology.sample_depth)
    return {int(year): (float(value), int(depth)) for year, value, depth in rows if not math.isnan(value)}


def test_valid_chronologies_read_back_exactly(tmp_path):
    rng = random.Random(SEED + 4)
    path = tmp_path / "valid.crn"
    for _ in range(600):
        text, truth = random_chronology(rng)
        chronology = parse_crn_file(write(path, text))
        assert (index_values(chronology) if chronology else {}) == truth, text


def test_damaged_chronology_gives_an_error_or_right_values(tmp_path):
    rng = random.Random(SEED + 5)
    path = tmp_path / "damaged.crn"
    outcomes = {"error": 0, "right": 0, "shorter": 0}
    for _ in range(3000):
        text, truth = random_chronology(rng)
        kind, damaged = damage(rng, text)
        try:
            chronology = parse_crn_file(write(path, damaged))
        except TucsonFormatError as exc:
            assert exc.path == path and f"line {exc.line}" in str(exc)
            outcomes["error"] += 1
            continue
        values = index_values(chronology) if chronology else {}
        assert values.items() <= truth.items(), (kind, damaged)
        outcomes["right" if values == truth else "shorter"] += 1
    assert outcomes["error"] > 1500 and outcomes["right"] > 500, outcomes


def test_random_bytes_in_a_chronology_only_raise_the_format_error(tmp_path):
    rng = random.Random(SEED + 6)
    path = tmp_path / "noise.crn"
    alphabet = b"  0123456789-9ABCxyz#.\t\n\r\x00\x1a\xe9\xff"
    for _ in range(1500):
        noise = bytes(rng.choice(alphabet) for _ in range(rng.randint(0, 300)))
        path.write_bytes(CRN_LINE.encode() + b"\n" + noise if rng.random() < 0.5 else noise)
        try:
            parse_crn_file(path)
        except TucsonFormatError as exc:
            assert str(path) in str(exc)


CRN_LINE = "STNDRD1950" + "".join(f"{1000 + i:>4}{12:>3}" for i in range(10))
CRN_NEXT = CRN_LINE.replace("1950", "1960", 1)


@pytest.mark.parametrize(("second", "reason"), [
    # The files of all four chronologies of a site, such as co573e_crns.crn, repeat the ID.
    (CRN_LINE, "the values start in 1950, but the line before ends in 1959. A file must have one chronology"),
    (CRN_LINE.replace("1950", "1970", 1), "the values start in 1970, but the line before ends in 1959"),
    (CRN_NEXT.replace("STNDRD", "RESID "), "the ID changes from 'STNDRD' to 'RESID'"),
    (CRN_NEXT.replace("1004 12", "1004   "), "a value has no number of samples"),
    (CRN_NEXT.replace("1004 12", "1004-12"), "'1004-12' is not a value with its number of samples"),
    (CRN_NEXT.replace("1004", "1\x0004"), "is not a value with its number of samples"),
    (CRN_NEXT + "9", "more than ten values"),
    (CRN_NEXT.replace("1960", "19x0"), "cannot read this line of values"),
    ("\t".join(CRN_NEXT.replace("1960", "1960 ", 1).split()), "cannot read this line of values"),
    (CRN_NEXT[:15], "cannot read this line of values"),
    (CRN_NEXT[:8], "cannot read this line of values"),
])
def test_each_fault_of_a_chronology_names_the_line_and_the_reason(tmp_path, second, reason):
    path = write(tmp_path / "fault.crn", f"{CRN_LINE}\n{second}\n")
    with pytest.raises(TucsonFormatError) as caught:
        parse_crn_file(path)
    assert caught.value.line == 2
    assert str(caught.value).startswith(f"{path}, line 2: ") and reason in str(caught.value)


def test_file_without_chronology_data(tmp_path):
    for text in ("", "# only a comment\n", "ABC    1 Test Ridge    TSCA\nABC    2 New Hampshire\n"):
        assert parse_crn_file(write(tmp_path / "empty.crn", text)) is None


@pytest.mark.parametrize("header_line", [
    "855TRWAA MAINE        RED SPRUCE        1097M 04502-07019          1776 1976    ",  # ME005
    "ABC    2                                      04502-07019          1776 1976    ",
    " ABC   1 Test Ridge",
])
def test_header_line_is_not_data(tmp_path, header_line):
    chronology = parse_crn_file(write(tmp_path / "header.crn", f"{header_line}\n{CRN_LINE}\n"))
    assert (chronology.start_year, chronology.end_year) == (1950, 1959)


def test_missing_index_value_can_have_no_number_of_samples(tmp_path):
    text = CRN_LINE.replace("1004 12", "9990   ")
    values = index_values(parse_crn_file(write(tmp_path / "missing.crn", text)))
    assert set(range(1950, 1960)) - values.keys() == {1954}


def test_index_value_without_samples_is_missing(tmp_path):
    text = CRN_LINE.replace("1004 12", "1004  0")
    assert set(range(1950, 1960)) - index_values(parse_crn_file(write(tmp_path / "zero.crn", text))).keys() == {1954}
