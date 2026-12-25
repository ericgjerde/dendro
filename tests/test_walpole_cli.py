import json
from pathlib import Path

import pytest
from click.testing import CliRunner

from dendro.cli.main import cli

REF_DIR = Path(__file__).parent.parent / "data" / "reference"
FIXTURE_DIR = Path(__file__).parent / "fixtures" / "walpole"
SKIP_IF_NO_DATA = pytest.mark.skipif(
    not REF_DIR.exists() or not any(REF_DIR.rglob("*.rwl")),
    reason="Reference data not downloaded. Run 'dendro download' first.",
)


@pytest.fixture
def runner():
    return CliRunner()


@SKIP_IF_NO_DATA
def test_infer_materials_json_recommends_hemlock_for_walpole_holdout(runner: CliRunner):
    result = runner.invoke(
        cli,
        [
            "infer-materials",
            str(FIXTURE_DIR / "bp7s_measurements.csv"),
            "--reference",
            str(REF_DIR),
            "--town",
            "Walpole",
            "--state",
            "NH",
            "--built-year-range",
            "1760:1800",
            "--member-type",
            "frame",
            "--json",
        ],
    )
    assert result.exit_code == 0, result.output

    payload = json.loads(result.output)
    # This profile has no independent known-material validation yet, so the
    # CLI reports exploratory rankings without presenting them as a material
    # recommendation.
    assert payload["status"] == "ranked"
    assert payload["recommended_material"] is None
    assert payload["material_candidates"][0]["material_group"] == "hemlock"
    assert payload["material_candidates"][0]["best_outer_ring_year"] == 1779
    assert payload["diagnostics"]["material_recommendation_available"] is False


@SKIP_IF_NO_DATA
def test_date_auto_material_embeds_material_inference(runner: CliRunner):
    result = runner.invoke(
        cli,
        [
            "date-classic",
            str(FIXTURE_DIR / "bp7s_measurements.csv"),
            "--reference",
            str(REF_DIR),
            "--town",
            "Walpole",
            "--state",
            "NH",
            "--built-year-range",
            "1760:1800",
            "--member-type",
            "frame",
            "--auto-material",
            "--json",
        ],
    )
    assert result.exit_code == 0, result.output

    payload = json.loads(result.output)
    # The current known-date sample is also the material-tuning sample, so it
    # cannot establish independent material evidence for automatic selection.
    assert payload["status"] == "inconclusive"
    assert payload["best_candidate"] is None
    assert payload["material_inference"] is not None
    assert payload["diagnostics"]["material_auto_selection_failed"] is True


@SKIP_IF_NO_DATA
def test_manual_chestnut_constraint_does_not_fall_back_to_another_species(runner: CliRunner):
    result = runner.invoke(
        cli,
        [
            "date-classic",
            str(FIXTURE_DIR / "bp7s_measurements.csv"),
            "--reference",
            str(REF_DIR),
            "--material-group",
            "chestnut",
            "--json",
        ],
    )
    assert result.exit_code == 0, result.output

    payload = json.loads(result.output)
    assert payload["status"] == "inconclusive"
    assert payload["best_candidate"] is None
    assert payload["diagnostics"]["material_group"] == "chestnut"
    assert payload["diagnostics"]["reference_count"] == 0
    assert payload["diagnostics"]["search_lanes"] == []


@SKIP_IF_NO_DATA
def test_context_year_range_sets_effective_material_search_era(runner: CliRunner):
    result = runner.invoke(
        cli,
        [
            "infer-materials",
            str(FIXTURE_DIR / "bp7s_measurements.csv"),
            "--reference",
            str(REF_DIR),
            "--town",
            "Walpole",
            "--state",
            "NH",
            "--built-year-range",
            "1760:1800",
            "--member-type",
            "frame",
            "--json",
        ],
    )
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["diagnostics"]["era_start"] == 1735
    assert payload["diagnostics"]["era_end"] == 1825
