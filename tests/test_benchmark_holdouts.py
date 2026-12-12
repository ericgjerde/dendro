import json
import os
import subprocess
import sys
from pathlib import Path

from dendro.crossdating.benchmark import load_holdout_benchmark_suite

ROOT = Path(__file__).resolve().parents[1]
SUITE = ROOT / "tests" / "fixtures" / "holdouts_v1.json"
REFERENCE_DIR = ROOT / "data" / "reference"


def test_holdout_suite_is_fixed_era_and_has_raw_free_inputs():
    suite = load_holdout_benchmark_suite(SUITE)

    assert (suite.era_start, suite.era_end) == (1500, 2050)
    assert len(suite.cases) == 9
    assert all(Path(case.measurement_artifact).is_file() for case in suite.cases)
    assert all(case.source_site_ids or case.source_site_names for case in suite.cases)
    assert all(case.has_bark_edge is False for case in suite.cases)
    assert next(case for case in suite.cases if case.id == "me037_piri_2014").require_not_recommended is True


def test_holdout_cli_enforces_family_exclusion_dates_and_abstention(tmp_path: Path):
    output_path = tmp_path / "holdout-results.json"
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT / "src")
    completed = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "validate_crossdating.py"),
            "--reference-dir",
            str(REFERENCE_DIR),
            "--holdout-suite",
            str(SUITE),
            "--output-json",
            str(output_path),
        ],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == 0, completed.stdout + completed.stderr
    payload = json.loads(output_path.read_text())
    assert payload["manifest_only"] is True
    assert payload["gate"]["passed"] is True
    assert payload["overall"]["date_case_count"] == 8
    assert payload["overall"]["coverage"] == 1.0
    assert payload["overall"]["within_2_years_accuracy"] == 0.875
    assert payload["overall"]["exact_accuracy"] is not None
    assert payload["overall"]["recommendation_count"] == 1
    assert payload["overall"]["recommendation_precision"] == 1.0
    assert payload["overall"]["family_exclusion_passed"] == payload["overall"]["family_exclusion_cases"]

    regression = next(item for item in payload["results"] if item["case"]["id"] == "me037_piri_2014")
    assert regression["status"] == "passed"
    assert regression["top1_error"] == -8
    assert regression["correct_year_rank"] is not None and regression["correct_year_rank"] <= 10
    assert regression["top1_recommended"] is False

    abstention = next(
        item for item in payload["results"] if item["case"]["mode"] == "auto_material_abstention"
    )
    assert abstention["status"] == "passed"
    assert abstention["recommended_material"] is None
    assert abstention["candidate_count"] == 0


def test_holdout_cli_returns_nonzero_for_a_wrong_required_year(tmp_path: Path):
    payload = json.loads(SUITE.read_text())
    payload["cases"][0]["expected_outer_ring_year"] += 100
    for case in payload["cases"]:
        case["measurement_artifact"] = str((SUITE.parent / case["measurement_artifact"]).resolve())
    modified_suite = tmp_path / "wrong-year.json"
    modified_suite.write_text(json.dumps(payload))
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT / "src")
    completed = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "validate_crossdating.py"),
            "--reference-dir",
            str(REFERENCE_DIR),
            "--holdout-suite",
            str(modified_suite),
        ],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == 1
    assert "Gate: FAIL" in completed.stdout


def test_empty_sweep_cannot_pass_a_release_check(tmp_path):
    output = tmp_path / "empty.json"
    completed = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "validate_crossdating.py"),
            "--reference-dir", str(tmp_path),
            "--corpus-sweep", "--workers", "1",
            "--output-json", str(output),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 1
    assert "No eligible corpus cases" in completed.stdout, completed.stderr
    assert json.loads(output.read_text())["gate"]["passed"] is False


def test_family_exclusion_follows_renamed_sites_in_any_manifest_order():
    from types import SimpleNamespace

    from dendro.crossdating.benchmark import expand_site_family_selectors

    entries = [
        SimpleNamespace(site_id=code, site_name=name)
        for code, name in [
            ("A", "Original"), ("B", "Original Update"), ("B", "Renamed"),
            ("C", "Renamed Recollection"), ("C", "Alias"), ("D", "Alias Core"),
            ("", "Other"), ("E", ""),
        ]
    ]
    for order in [entries, entries[::-1]]:
        ids, names = expand_site_family_selectors(SimpleNamespace(entries=order), site_ids=["A"])
        assert ids == {"A", "B", "C", "D"}
        assert len(names) == 6 and "Alias Core" in names
