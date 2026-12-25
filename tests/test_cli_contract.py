import json
from pathlib import Path

import pytest
from click.testing import CliRunner

from dendro.cli.main import SECTIONS, cli

REF_DIR = Path(__file__).parent.parent / "data" / "reference"
FIXTURE_DIR = Path(__file__).parent / "fixtures"


@pytest.fixture
def runner():
    return CliRunner()


@pytest.fixture
def known_sample_csv(tmp_path: Path) -> Path:
    return FIXTURE_DIR / "known_samples" / "nh001_297031.csv"


@pytest.fixture
def known_sample_expected() -> dict:
    return json.loads((FIXTURE_DIR / "expected" / "nh001_297031.expected.json").read_text())


def test_the_help_names_every_command_once(runner: CliRunner):
    listed = [name for commands in SECTIONS.values() for name in commands]
    assert sorted(listed) == sorted(cli.commands)
    text = runner.invoke(cli, ["--help"]).output
    for commands in SECTIONS.values():
        for name, task in commands.items():
            assert f"{name} " in text and task in text


@pytest.mark.skipif(not REF_DIR.exists(), reason="Reference data missing")
def test_date_json_contract(runner: CliRunner, known_sample_csv: Path, known_sample_expected: dict):
    result = runner.invoke(
        cli,
        [
            "date-classic",
            str(known_sample_csv),
            "--reference",
            str(REF_DIR),
            "--json",
            "--top",
            "3",
            "--era-start",
            "1500",
            "--era-end",
            "2000",
        ],
    )
    assert result.exit_code == 0, result.output

    payload = json.loads(result.output)
    assert set(payload.keys()) == {"status", "policy_version", "sample", "best_candidate", "candidates", "material_inference", "diagnostics", "warnings"}
    assert payload["status"] == known_sample_expected["status"]
    assert payload["material_inference"] is None
    assert payload["sample"]["chosen_orientation"] == known_sample_expected["sample"]["chosen_orientation"]
    assert payload["sample"]["bark_edge"] is False
    assert payload["diagnostics"]["era_start"] == 1500
    assert payload["diagnostics"]["era_end"] == 2000
    assert payload["diagnostics"]["reference_fingerprint"]
    assert payload["best_candidate"]["outer_ring_year"] == known_sample_expected["best_candidate"]["outer_ring_year"]
    assert payload["best_candidate"]["reference_name"] == known_sample_expected["best_candidate"]["reference_name"]
    assert payload["best_candidate"]["reference_species"] == known_sample_expected["best_candidate"]["reference_species"]
    assert payload["best_candidate"]["reference_state"] == known_sample_expected["best_candidate"]["reference_state"]


@pytest.mark.skipif(not REF_DIR.exists(), reason="Reference data missing")
def test_date_normalizes_state_filters(runner: CliRunner, known_sample_csv: Path):
    result = runner.invoke(
        cli,
        [
            "date-classic",
            str(known_sample_csv),
            "--reference",
            str(REF_DIR),
            "--states",
            " nh, NH ",
            "--era-start",
            "1500",
            "--era-end",
            "2000",
            "--json",
        ],
    )
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["diagnostics"]["state_filter"] == ["NH"]


@pytest.mark.skipif(not REF_DIR.exists(), reason="Reference data missing")
def test_cross_verify_requires_all_samples_to_be_comparable(runner: CliRunner, tmp_path: Path):
    short_sample = tmp_path / "short.csv"
    short_sample.write_text("ring_index,width_mm\n1,0.2\n2,0.3\n3,0.2\n4,0.5\n5,0.1\n")
    result = runner.invoke(
        cli,
        [
            "date-classic",
            str(FIXTURE_DIR / "known_samples" / "nh001_297031.csv"),
            str(short_sample),
            "--reference",
            str(REF_DIR),
            "--cross-verify",
            "--json",
            "--era-start",
            "1500",
            "--era-end",
            "2000",
        ],
    )
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["summary"]["comparison_count"] == 1
    assert payload["summary"]["comparison_complete"] is False
    assert payload["summary"]["agreement"] is False
    assert len(payload["samples"]) == 2


@pytest.mark.skipif(not REF_DIR.exists(), reason="Reference data missing")
def test_multiple_inputs_are_all_reported_without_cross_verify(runner: CliRunner, tmp_path: Path):
    short_sample = tmp_path / "short.csv"
    short_sample.write_text("ring_index,width_mm\n1,0.2\n2,0.3\n3,0.2\n4,0.5\n5,0.1\n")
    result = runner.invoke(
        cli,
        [
            "date-classic",
            str(FIXTURE_DIR / "known_samples" / "nh001_297031.csv"),
            str(short_sample),
            "--reference",
            str(REF_DIR),
            "--json",
            "--era-start",
            "1500",
            "--era-end",
            "2000",
        ],
    )
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["summary"]["count"] == 2
    assert [item["sample"]["name"] for item in payload["reports"]] == [
        "nh001_297031",
        "short",
    ]


def test_cross_verify_rejects_a_single_measurement(runner: CliRunner, known_sample_csv: Path):
    result = runner.invoke(cli, ["date-classic", str(known_sample_csv), "--cross-verify"])
    assert result.exit_code != 0
    assert "requires at least two" in result.output


def test_date_rejects_unknown_material_and_conflicting_filters(runner: CliRunner, known_sample_csv: Path):
    unknown = runner.invoke(cli, ["date-classic", str(known_sample_csv), "--material-group", "hemlook"])
    assert unknown.exit_code != 0
    assert "Unknown material group" in unknown.output

    conflict = runner.invoke(
        cli,
        ["date-classic", str(known_sample_csv), "--material-group", "hemlock", "--species", "TSCA"],
    )
    assert conflict.exit_code != 0
    assert "cannot be combined" in conflict.output


@pytest.mark.skipif(not REF_DIR.exists(), reason="Reference data missing")
def test_info_json_contract(runner: CliRunner):
    result = runner.invoke(cli, ["info", "--reference", str(REF_DIR), "--json"])
    assert result.exit_code == 0, result.output

    payload = json.loads(result.output)
    assert payload["entries"] > 0
    assert "rwl" in payload["file_types"]


def test_download_incomplete_returns_nonzero(runner, tmp_path, monkeypatch):
    from dendro.reference.downloader import DownloadFailure, DownloadReport
    partial = DownloadReport(cached=[tmp_path / "cached.rwl"],
                             failed=[DownloadFailure("failed.crn", "timeout")])
    monkeypatch.setattr("dendro.cli.main.download_chronologies", lambda **kwargs: partial)
    result = runner.invoke(cli, ["download", "--output", str(tmp_path)])
    assert result.exit_code == 1
    assert "New 0, cached 1, failed 1" in result.output
    assert "incomplete" in result.output


def test_download_empty_inventory_is_an_error(runner, tmp_path, monkeypatch):
    from dendro.reference.downloader import DownloadReport
    monkeypatch.setattr("dendro.cli.main.download_chronologies", lambda **kwargs: DownloadReport())
    result = runner.invoke(cli, ["download", "--output", str(tmp_path)])
    assert result.exit_code == 1
    assert "No artifacts matched" in result.output


def test_info_identifies_skipped_files(runner, tmp_path):
    (tmp_path / "broken.rwl").write_text("not a chronology")
    result = runner.invoke(cli, ["info", "--reference", str(tmp_path), "--json"])
    assert result.exit_code == 0, result.output
    report = json.loads(result.output)
    assert report["skipped_files"] == ["broken.rwl"]
    assert len(report["reference_fingerprint"]) == 64
