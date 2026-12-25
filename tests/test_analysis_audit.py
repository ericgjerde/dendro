"""Calendar integrity and optional full-search checks against the bundled snapshot."""

import json
from pathlib import Path

import numpy as np
import pytest
from click.testing import CliRunner

from dendro.analysis import analyze_sample
from dendro.cli.main import cli
from dendro.crossdating.audit import _block_controls, audit_date
from dendro.crossdating.matcher import CrossdateMatcher
from dendro.reference.measurements import load_measurement_values

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "data/reference"
NH001 = ROOT / "tests/fixtures/known_samples/nh001_297031.csv"


@pytest.fixture(scope="module")
def matcher():
    return CrossdateMatcher(reference_dir=REFERENCE)


def test_gap_near_bark_does_not_shift_the_calendar(tmp_path):
    data = NH001.read_text().splitlines()
    assert data[409].startswith("409,")
    data[409] = "409,"
    sample = tmp_path / "measured.csv"
    sample.write_text("\n".join(data))
    result = CliRunner().invoke(
        cli,
        [
            "date-classic",
            str(sample),
            "--reference",
            str(REFERENCE),
            "--json",
            "--era-start",
            "1500",
            "--era-end",
            "2000",
        ],
    )
    assert result.exit_code == 0, result.output
    report = json.loads(result.output)
    assert report["sample"]["length"] == 411
    assert report["sample"]["bark_edge"] is False
    assert report["best_candidate"]["outer_ring_year"] == 1971
    assert report["diagnostics"]["missing_width_count"] == 1
    assert any("calendar order" in warning for warning in report["warnings"])


def test_permutations_keep_gaps_blocks_and_original_data():
    widths = np.array([1, 2, 0, 3, np.nan, 4, 5, 6, 7], dtype=float)
    original = widths.copy()
    kwargs = dict(block_size=2, seed=1, trials=6)
    controls = list(_block_controls(widths, **kwargs))
    np.testing.assert_equal(controls, list(_block_controls(widths, **kwargs)))
    assert any(not np.array_equal(c, widths, equal_nan=True) for c in controls)
    for control in controls:
        np.testing.assert_equal(np.sort(control), np.sort(widths))
        assert np.isnan(control[4]) and control[2] == 0
        measured = control[control > 0].tolist()
        assert all(measured.index(x) + 1 == measured.index(x + 1) for x in (1, 3, 5))
    np.testing.assert_equal(widths, original)
    with pytest.raises(ValueError, match="at least three"):
        next(_block_controls(widths, block_size=6, seed=1, trials=1))


def test_audit_preserves_production_decision_and_repeats_search(matcher):
    values = load_measurement_values(NH001)[::-1]
    options = dict(sample_name="reverse", era_start=1500, era_end=2000, species_filter=["PCRU"])
    actual = analyze_sample(matcher, values, **options)
    payload = audit_date(matcher, values, **options, trials=3)
    assert payload["dating"] == actual.to_dict()
    assert actual.chosen_orientation == "bark_to_pith"
    assert payload["grouped_evidence"]["best_candidate"]["outer_ring_year"] == 1971
    assert payload["ring_slip_review"]["applied_correction"] is False
    controls = payload["block_permutation"]
    assert controls["smoothed_exceedance_fraction"] == (controls["ties_or_stronger"] + 1) / 4
    assert controls["trials"] == 3
    json.dumps(payload, allow_nan=False)


def test_inconclusive_audit_skips_experiments(matcher):
    payload = audit_date(matcher, np.ones(5), sample_name="short")
    assert payload["dating"]["status"] == "inconclusive"
    assert payload["block_permutation"] is payload["grouped_evidence"] is None


def test_audit_cli_no_trials():
    result = CliRunner().invoke(
        cli,
        [
            "audit-date",
            str(NH001),
            "--reference",
            str(REFERENCE),
            "--species",
            "pcru",
            "--era-start",
            "1500",
            "--era-end",
            "2000",
            "--trials",
            "0",
        ],
    )
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["experimental"] is True
    assert payload["block_permutation"] is None
    assert payload["dating"]["best_candidate"]["outer_ring_year"] == 1971


@pytest.mark.parametrize("option", ["--material-group", "--species", "--states"])
def test_empty_constraint_cannot_turn_into_unrestricted_search(option):
    result = CliRunner().invoke(cli, ["date-classic", str(NH001), option, " "])
    assert result.exit_code == 2


@pytest.mark.parametrize(
    ("source", "series", "actual_year"),
    [
        ("ma002", "037021", 1980),
        ("ny049", "ehp08ba1", 2002),
        ("ny050", "sag11b", 2015),
    ],
)
def test_previous_unrestricted_errors_cannot_be_recommended(matcher, source, series, actual_year):
    entry = next(e for e in matcher.index.entries if e.site_id.lower() == source)
    family = matcher._normalize_reference_family
    withheld = matcher.index.subset(
        e for e in matcher.index.entries if family(e.site_name) != family(entry.site_name)
    )
    widths = load_measurement_values(ROOT / f"tests/fixtures/holdouts/challenge_{source}_{series}.csv")
    report = analyze_sample(
        CrossdateMatcher(index=withheld), widths, sample_name=series, era_start=1500, era_end=2050
    )
    assert report.best_candidate is not None
    if report.best_candidate.outer_ring_year != actual_year:
        assert report.status == "ranked"
        assert (
            "no_exact_year_same_taxon_corroboration" in report.diagnostics["failed_recommendation_criteria"]
        )
