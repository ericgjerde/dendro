"""Write-then-read tests for the Tucson .rwl writer, with a fixed seed."""

import random
from datetime import date
from pathlib import Path

import numpy as np
import pytest

from dendro.imaging.path_sampler import widths_to_tucson
from dendro.reference.tucson_parser import RingWidthSeries, parse_rwl_file, parse_rwl_text
from dendro.reference.tucson_writer import RWLHeader, format_rwl, write_rwl_file

SEED = 20261224
NOAA_DIR = Path(__file__).resolve().parents[1] / "data" / "walpole_open_sources" / "noaa"


def in_mm(name: str, start_year: int, widths) -> RingWidthSeries:
    values = np.asarray(widths, dtype=np.float64)
    return RingWidthSeries(name, start_year, start_year + len(values) - 1, values, unit_mm=1.0)


def random_name(rng: random.Random) -> str:
    kind = rng.random()
    if kind < 0.4:
        return "".join(rng.choice("ABCXYZ0189-") for _ in range(rng.randint(1, 8)))
    if kind < 0.8:
        return f"Barn {rng.choice(['east', 'west'])} wall, beam {rng.randint(1, 400)}{rng.choice('ab')}"
    return rng.choice(["Église", "#7", " lead", "trail ", "a  b", "梁", "ITRDB", "ABCDEFG-", "tab\tname"]) + rng.choice(["", "x", "42"])


def random_series(rng: random.Random, name: str) -> RingWidthSeries:
    count = rng.choice([1, 5, 10, 20, rng.randint(1, 120)])
    widths = np.array([rng.choice([0.0, 9.99, rng.uniform(0.01, 12)]) if rng.random() < 0.05 else rng.uniform(0.01, 4) for _ in range(count)])
    if count > 4 and rng.random() < 0.5:
        first = rng.randint(1, count - 3)
        widths[first:first + rng.randint(1, 30)] = np.nan
        widths[-1] = 1.5
    # Full last decades are the case that the old writer got wrong.
    end_year = rng.choice([1959, 1960, 989, -1, -991, -1001, -1009, rng.randint(-3000, 2020)])
    return in_mm(name, end_year - count + 1, widths)


@pytest.mark.parametrize("unit_mm", [None, 0.01, 0.001])
def test_random_files_read_back_within_half_a_unit(tmp_path, unit_mm):
    rng = random.Random(SEED)
    path = tmp_path / "round.rwl"
    for _ in range(150):
        series = {name: random_series(rng, name) for name in {random_name(rng) for _ in range(rng.randint(1, 5))}}
        ids = write_rwl_file(path, series.values(), unit_mm=unit_mm)
        assert list(ids) == list(series)
        assert len(set(ids.values())) == len(ids)
        rwl = parse_rwl_file(path)
        assert list(rwl.series) == list(ids.values())
        for name, source in series.items():
            read = rwl.series[ids[name]]
            assert (read.start_year, read.end_year) == (source.start_year, source.end_year)
            assert read.unit_mm in (0.01, 0.001) if unit_mm != 0.001 else read.unit_mm == 0.001
            # Zero is an absent ring and NaN is a ring that was not measured.
            assert np.array_equal(np.isnan(read.values), np.isnan(source.values))
            assert (read.values[source.values == 0] == 0).all()
            np.testing.assert_allclose(read.values * read.unit_mm, source.values, rtol=0, atol=read.unit_mm / 2 + 1e-9)
        assert all(len(line) <= 72 for line in path.read_text().splitlines())


@pytest.mark.parametrize("path", sorted(NOAA_DIR.glob("*.rwl")), ids=lambda path: path.stem)
def test_itrdb_files_survive_a_round_trip(tmp_path, path):
    source = parse_rwl_file(path)
    ids = write_rwl_file(tmp_path / "copy.rwl", source.series.values())
    copy = parse_rwl_file(tmp_path / "copy.rwl")
    assert ids == {name: name for name in source.series}
    assert list(copy.series) == list(source.series)
    for name, series in source.series.items():
        read = copy.series[name]
        assert (read.start_year, read.end_year, read.unit_mm) == (series.start_year, series.end_year, series.unit_mm)
        assert np.array_equal(read.values, series.values, equal_nan=True)


def test_layout():
    """The stop marker is on a new line after a full decade, and a gap has a code for each ring."""
    text, _ = format_rwl([
        in_mm("FULL01", 1957, [1.2, 1.3, 1.4, *[1.5] * 10]),
        in_mm("GAP01", 1951, [0.5, np.nan, np.nan, 0.0]),
        in_mm("OLD01", -1002, [1.234, 1.235, 1.236]),
    ])
    assert text == (
        "FULL01  1957   120   130   140\n"
        "FULL01  1960" + "   150" * 10 + "\n"
        "FULL01  1970   999\n"
        "GAP01   1951    50  -999  -999     0   999\n"
        "OLD01  -1002  1234  1235\n"
        "OLD01  -1000  1236 -9999\n"
    )


def test_short_ids_depend_only_on_the_name():
    names = ["Barn east wall, beam 1", "Barn east wall, beam 2", "NH001A", "Église", "ABCDEFG-"]
    first = format_rwl([in_mm(name, 1950, [1.0, 1.1]) for name in names])[1]
    other = format_rwl([in_mm(name, 1950, [1.0, 1.1]) for name in ["Another long name", *reversed(names)]])[1]
    assert {name: other[name] for name in names} == first
    assert first["NH001A"] == "NH001A"
    assert all(short.isalnum() and len(short) <= 8 for short in first.values())
    assert len(set(first.values())) == 5
    # A year before -999 takes column 8.
    old = format_rwl([in_mm("ABCDEFG", -1500, [1.0, 1.1]), in_mm("ABCDEF", -1500, [1.0, 1.1])])[1]
    assert old["ABCDEF"] == "ABCDEF" and len(old["ABCDEFG"]) == 6


def test_a_short_id_never_takes_the_name_of_another_series():
    long_name = "Barn east wall, beam 1"
    taken = format_rwl([in_mm(long_name, 1950, [1.0])])[1][long_name]
    ids = format_rwl([in_mm(long_name, 1950, [1.0]), in_mm(taken, 1950, [1.1])])[1]
    assert ids[taken] == taken and ids[long_name] != taken


@pytest.mark.parametrize(
    "series, message",
    [
        ([], "no series"),
        ([in_mm("A", 1950, [1.0]), in_mm("A", 1960, [1.0])], "Two series have the name 'A'"),
        ([RingWidthSeries("A", 1950, 1950, np.array([1.0]))], "has no unit"),
        ([in_mm("A", 1950, [np.nan, np.nan])], "no measured ring"),
        ([in_mm("A", 1950, [1.0, -0.1])], "zero or more"),
        ([in_mm("A", 1950, [1.0, np.inf])], "zero or more"),
        ([in_mm("A", 1950, [1.0, 120.0])], "impossible width of 120 mm in 1951"),
        ([in_mm("A", 1950, [1.0, 120.0004])], "check its unit"),
        ([in_mm("A", 1950, [1.0, *[0.0] * 51, 1.0])], "51 zero widths in a row"),
        ([in_mm("A", date.today().year, [1.0, 1.0])], "in the future"),
        ([in_mm("A", -10_050, [1.0, 1.0])], "cannot be written as a Tucson file"),
    ],
)
def test_a_file_that_would_not_read_back_is_not_written(tmp_path, series, message):
    with pytest.raises(ValueError, match=message):
        write_rwl_file(tmp_path / "bad.rwl", series)
    assert not (tmp_path / "bad.rwl").exists()


def test_header_lines_use_the_noaa_columns(tmp_path):
    header = RWLHeader(
        site_id="NHX01", site_name="Test Ridge", species_code="TSCA", location="New Hampshire",
        species_name="Eastern Hemlock", elevation_m=650, latitude=44.2, longitude=-71.5, investigators="A. Tester",
    )
    path = tmp_path / "header.rwl"
    write_rwl_file(path, [in_mm("NHX01A", 1950, [1.0, 1.1])], header=header)
    first, second, third = path.read_text().splitlines()[:3]
    assert (first[:6], first[9:61].strip(), first[61:65]) == ("NHX01 ", "Test Ridge", "TSCA")
    assert (second[9:22], second[22:40].strip(), second[40:45]) == ("New Hampshire", "Eastern Hemlock", " 650M")
    assert (second[47:57], second[67:76]) == ("4412-07130", "1950 1951")
    assert third == "NHX01  3 A. Tester"
    rwl = parse_rwl_file(path)
    assert list(rwl.series) == ["NHX01A"] and not rwl.warnings


@pytest.mark.parametrize(
    "facts",
    [
        {"site_id": "TOOLONG"},
        {"site_name": "x" * 53},
        {"location": "Prince Edward Island"},
        {"site_name": "two\nlines"},
        {"latitude": 44.0},
        {"latitude": 144.0, "longitude": -71.0},
        # Columns 9-18 of this site name read as the year 185 and a width.
        {"site_name": "185   120   130   140"},
    ],
)
def test_header_text_that_does_not_fit_is_an_error(facts):
    header = RWLHeader(**{"site_id": "NHX01", "site_name": "Test Ridge", **facts})
    with pytest.raises(ValueError):
        format_rwl([in_mm("A", 1950, [1.0, 1.1])], header=header)


def test_unit_must_be_a_tucson_unit():
    with pytest.raises(ValueError, match=r"0\.01 or 0\.001 mm"):
        format_rwl([in_mm("A", 1950, [1.0])], unit_mm=0.1)


@pytest.mark.parametrize("count", [10, 13, 20])
def test_widths_to_tucson_after_a_full_last_decade(count):
    """The old code wrote the stop marker in an 11th column of the last line."""
    text = widths_to_tucson(np.linspace(1, 2, count), series_id="FULL01", end_year=1969)
    assert text.splitlines()[-1] == "FULL01  1970   999"
    series = parse_rwl_text(text).series["FULL01"]
    assert (series.start_year, series.end_year, series.length) == (1970 - count, 1969, count)


def test_widths_to_tucson_does_not_change_the_id_or_the_order():
    with pytest.raises(ValueError, match="does not fit"):
        widths_to_tucson(np.array([1.0, 2.0]), series_id="BARN01-EAST", end_year=1950)
    with pytest.raises(ValueError, match="orientation"):
        widths_to_tucson(np.array([1.0, 2.0]), series_id="A", end_year=1950, orientation="pith_to_bark")
    text = widths_to_tucson(np.array([1.0, 2.0]), series_id="A", end_year=1950, orientation="bark_to_pith")
    assert parse_rwl_text(text).series["A"].values.tolist() == [200.0, 100.0]
