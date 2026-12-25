"""The commands of the network engine, from files to exit codes."""

import json

import numpy as np
import pytest
from click.testing import CliRunner

from dendro.cli.main import cli
from dendro.dating import ReferenceBank
from tests.dating_world import World

PLACE = "43.0,-72.4"


@pytest.fixture(scope="module")
def world():
    return World(seed=7)


@pytest.fixture(autouse=True)
def _same_numbers_for_every_test(world):
    world.restart()


@pytest.fixture(scope="module")
def folder(world, tmp_path_factory):
    path = tmp_path_factory.mktemp("house")
    world.restart()
    world.bank.save(path / "bank.npz")
    for name, year, rings in (("sill", 1786, 130), ("plate", 1788, 90), ("joist", 1787, 60)):
        write_csv(path / f"{name}.csv", world.tree(year, rings))
    return path


def write_csv(path, widths):
    rows = "\n".join(f"{number},{width:.4f}" for number, width in enumerate(widths, start=1))
    path.write_text(f"ring_index,width_mm\n{rows}\n")


def write_rwl(path, series):
    """Tucson file in 0.001 mm with one line per decade."""
    lines = []
    for name, (first, widths) in series.items():
        values = [*np.maximum(1, np.rint(np.asarray(widths) * 1000)).astype(int), -9999]
        year = first
        while values:
            count = 10 - year % 10
            lines.append(f"{name:8s}{year:4d}" + "".join(f"{value:6d}" for value in values[:count]))
            values, year = values[count:], year + count
    path.write_text("\n".join(lines) + "\n")


def run(*arguments):
    return CliRunner().invoke(cli, [str(argument) for argument in arguments])


def test_date_prints_a_result(folder):
    result = run("date", folder / "sill.csv", "-p", "TSCA", "-l", PLACE, "--bank", folder / "bank.npz")
    assert result.exit_code == 0, result.output
    assert "sill (130 rings): RECOMMENDED 1786" in result.output
    assert "Reference T" in result.output and "(eastern hemlock, " in result.output
    assert "The tree was cut in 1786 or later." in result.output
    named = run("date", folder / "sill.csv", "-p", "hemlock", "-l", PLACE, "--bank", folder / "bank.npz")
    assert named.output == result.output


def test_date_json_and_output_agree(folder, tmp_path):
    target = tmp_path / "result.json"
    result = run(
        "date", folder / "sill.csv", "--species", "TSCA", "--location", PLACE, "--bank", folder / "bank.npz",
        "--bark-edge", "--json", "--output", target,
    )  # fmt: skip
    record = json.loads(result.output)
    assert record == json.loads(target.read_text())
    assert (record["status"], record["outer_ring_year"]) == ("recommended", 1786)
    assert record["sample"]["bark_edge"] is True


def test_date_takes_several_files_and_reversed_rings(folder, world, tmp_path):
    write_csv(tmp_path / "reversed.csv", world.tree(1800, 140)[::-1])
    result = run(
        "date", folder / "sill.csv", tmp_path / "reversed.csv", "-p", "TSCA", "-l", PLACE,
        "--bank", folder / "bank.npz", "--json",
    )  # fmt: skip
    reports = json.loads(result.output)["reports"]
    assert [item["outer_ring_year"] for item in reports] == [1786, 1800]
    assert reports[1]["sample"]["orientation"] == "bark_to_pith"


def test_doubts_about_a_tucson_file_are_shown(folder, world, tmp_path):
    path = tmp_path / "unit.rwl"
    write_rwl(path, {"BEAM": (1701, world.tree(1786, 86) * 10)})
    options = ("-p", "TSCA", "-l", PLACE, "--bank", folder / "bank.npz")
    dated = run("date", path, *options, "--json")
    added = run("bank", "check", path, *options)
    parsed = run("parse", path)
    for result in (dated, added, parsed):
        assert "the file may use another unit" in result.stderr
    assert "sample" in json.loads(dated.stdout)


def test_date_building_uses_all_timbers(folder):
    files = [folder / f"{name}.csv" for name in ("sill", "plate", "joist")]
    result = run("date-building", *files, "-l", PLACE, "-p", "TSCA", "--bank", folder / "bank.npz", "--json")
    assert result.exit_code == 0, result.output
    record = json.loads(result.output)
    assert [item["outer_ring_year"] for item in record["timbers"]] == [1786, 1788, 1787]
    text = run("date-building", *files, "-l", PLACE, "-p", "TSCA", "--bank", folder / "bank.npz").output
    assert "ends 2 years after sill" in text or "ends 2 years before plate" in text


def test_date_building_reads_a_table(folder):
    table = folder / "timbers.csv"
    table.write_text(
        "file,name,species,ring_count,bark_edge\nsill.csv,North sill,TSCA,verified,yes\njoist.csv,,,,no\n"
    )
    result = run(
        "date-building", "--table", table, "-l", PLACE, "-p", "TSCA", "--bank", folder / "bank.npz", "--json"
    )
    assert result.exit_code == 0, result.output
    first, second = json.loads(result.output)["timbers"]
    assert (first["sample"]["name"], first["sample"]["ring_count"]) == ("North sill", "verified")
    assert first["sample"]["bark_edge"] is True and second["sample"]["bark_edge"] is False
    assert second["sample"]["name"] == "joist"


def test_the_table_of_a_spreadsheet_is_read(folder):
    table = folder / "timbers.csv"
    table.write_text(
        "File,Name,Species,Ring count,Bark-edge,Notes\n"
        'sill.csv,North sill,Hemlock,Verified,YES,"dark, wet"\n,,,,,\n\njoist.csv\n,,,,,\n'
    )
    result = run("date-building", "--table", table, "-l", PLACE, "--bank", folder / "bank.npz", "--json")
    assert result.exit_code == 0, result.output
    assert "not used: notes" in result.stderr
    first, second = json.loads(result.stdout)["timbers"]
    assert (first["sample"]["name"], first["sample"]["ring_count"]) == ("North sill", "verified")
    assert first["sample"]["bark_edge"] is True and second["sample"]["name"] == "joist"


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("", 'a column named "file"'),
        ("file;name\nsill.csv;Sill\n", 'a column named "file"'),
        ("file,name\n", "lists no timber"),
        ("file,name,file\nsill.csv,Sill,sill.csv\n", "the column file more than once"),
        ("file,name\nsill.csv,Sill,hemlock\n", "line 2 has more values"),
        ("file,name\n\n\n,Sill\n", "line 4: the column file is empty"),
        ("file,name\nroof.csv,Roof\n", "line 2: there is no file"),
        ("file,name\n.,Roof\n", "line 2: there is no file"),
        ("file,ring_count\nsill.csv,checked\n", "line 2: ring_count must be"),
        ("file,bark_edge\nsill.csv,maybe\n", "line 2: bark_edge must be"),
        (
            "file,species\njoist.csv,\nsill.csv,hemlok\n",
            "line 3: Unknown species 'hemlok'. Did you mean hemlock",
        ),
        ("file,name\nsill.csv,A\njoist.csv,A\n", "Used more than once: A."),
        (b"file,name\nsill.csv,Fran\xe7ois\n", "not a CSV file in UTF-8"),
    ],
)
def test_a_mistake_in_the_table_is_located(folder, text, message):
    table = folder / "timbers.csv"
    table.write_bytes(text if isinstance(text, bytes) else text.encode())
    result = run("date-building", "--table", table, "-l", PLACE, "--bank", folder / "bank.npz")
    assert result.exit_code == 1
    assert message in result.output
    assert isinstance(result.exception, SystemExit)


def test_compare_radii_and_date_the_combined_series(world, tmp_path):
    widths = world.tree(1790, 120)
    rng = np.random.default_rng(1)
    for name in ("a", "b"):
        write_csv(tmp_path / f"{name}.csv", widths * np.exp(0.08 * rng.normal(size=120)))
    combined = tmp_path / "beam.csv"
    result = run("compare-radii", tmp_path / "a.csv", tmp_path / "b.csv", "--output", combined)
    assert result.exit_code == 0, result.output
    assert "same ring count" in result.output and "confirmed" in result.output
    world.bank.save(tmp_path / "bank.npz")
    dated = run(
        "date",
        combined,
        "-p",
        "TSCA",
        "-l",
        PLACE,
        "--bank",
        tmp_path / "bank.npz",
        "--ring-count",
        "verified",
        "--json",
    )
    assert json.loads(dated.output)["outer_ring_year"] == 1790


def test_bank_commands(world, tmp_path):
    world.bank.save(tmp_path / "bank.npz")
    listing = run("bank", "info", "--bank", tmp_path / "bank.npz")
    assert "10 sites" in listing.output and "TSCA" in listing.output
    near = json.loads(run("bank", "info", "--bank", tmp_path / "bank.npz", "-l", PLACE, "--json").output)
    distances = [site["distance_km"] for site in near["sites"]]
    assert distances == sorted(distances)
    shares = {kind["name"]: kind["predicted"]["1700"] for kind in near["kinds"]}
    assert shares.keys() == {"eastern hemlock", "eastern white pine", "white oak"}
    assert min(shares.values()) > 0.5
    far = json.loads(run("bank", "info", "--bank", tmp_path / "bank.npz", "-l", "20,-100", "--json").output)
    assert max(kind["predicted"]["1700"] for kind in far["kinds"]) < 0.2
    text = run("bank", "info", "--bank", tmp_path / "bank.npz", "-l", PLACE).output
    assert "eastern hemlock" in text and "1700s" in text and "Nearest sites" in text

    site = {f"W{number:02d}": (1701, world.tree(1880, 180)) for number in range(6)}
    write_rwl(tmp_path / "own.rwl", site)
    options = ("-p", "TSCA", "-l", PLACE, "--bank", tmp_path / "bank.npz")
    checked = run("bank", "check", tmp_path / "own.rwl", *options)
    assert checked.exit_code == 0, checked.output
    assert "confirmed" in checked.output and "6 of 6 series confirmed" in checked.output
    added = run(
        "bank",
        "add",
        tmp_path / "own.rwl",
        *options,
        "--id",
        "OWN",
        "--name",
        "Own site",
        "-o",
        tmp_path / "more.npz",
    )
    assert added.exit_code == 0, added.output
    larger = ReferenceBank.load(tmp_path / "more.npz")
    assert len(larger) == 11 and larger.sites[-1].confirmed

    write_rwl(tmp_path / "shifted.rwl", {name: (first + 3, widths) for name, (first, widths) in site.items()})
    refused = run(
        "bank",
        "add",
        tmp_path / "shifted.rwl",
        *options,
        "--id",
        "BAD",
        "--name",
        "Bad",
        "-o",
        tmp_path / "bad.npz",
    )
    assert refused.exit_code == 1
    assert "fits 3 years earlier" in refused.output
    assert not (tmp_path / "bad.npz").exists()


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        (["date", "sill.csv", "-l", "Boston"], "neither LAT,LON"),
        (["date", "sill.csv", "-l", "143,-72"], "Latitude"),
        (["date", "sill.csv", "-p", "hemlock tree"], "Unknown species"),
        (["date", "sill.csv", "-p", " , "], "at least one species"),
        (["bank", "info", "--bank", "bank.npz", "-p", "hemlok"], "Did you mean hemlock"),
        (["bank", "check", "own.rwl", "--bank", "bank.npz", "-p", "spruce", "-l", "NH"], "several species"),
        (["date", "sill.csv", "--era-start", "1900", "--era-end", "1800"], "earliest year"),
        (["date", "short.csv"], "At least 20"),
        (["date", "broken.csv"], "broken.csv"),
        (["date", "binary.csv"], "binary.csv is not a CSV file in UTF-8"),
        (["date", "binary.txt"], "Could not load measurement series from binary.txt"),
        (["date", "scan.tif"], "scan.tif is an image. Measure its rings first"),
        (["date", "beam.session.json"], "beam.session.json is a session of the workbench."),
        (["date", "sill.csv", "--bank", "sill.csv"], "not a readable reference bank"),
        (["date-building", "-l", "NH"], "measurement files or a --table"),
        (["date-building", "sill.csv", "sill.csv", "-l", "NH"], "own name"),
        (["compare-radii", "sill.csv"], "at least two radii"),
    ],
)
def test_errors_are_short_and_clear(folder, monkeypatch, arguments, message):
    monkeypatch.chdir(folder)
    write_csv(folder / "short.csv", np.ones(8))
    (folder / "broken.csv").write_text("ring_index,width_mm\n1,abc\n2,1.0\n")
    write_rwl(folder / "own.rwl", {"A": (1800, np.ones(60))})
    for name in ("binary.csv", "binary.txt"):
        (folder / name).write_bytes(b"\x92\x00\xff" * 50)
    (folder / "scan.tif").write_bytes(b"II*\x00")
    (folder / "beam.session.json").write_text('{"format": "dendro-session", "schema_version": 3}')
    if arguments[0].startswith("date") and "--bank" not in arguments:
        arguments = [*arguments, "--bank", "bank.npz"]
    result = run(*arguments)
    assert result.exit_code != 0
    assert message in result.output
    assert "Traceback" not in result.output
