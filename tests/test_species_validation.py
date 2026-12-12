"""Tests for site-family-held-out species validation summaries."""

from scripts.validate_species import SpeciesResult, summarize_results


def _result(**changes):
    values = dict(
        source_file="nh/nh001.rwl",
        source_family="nancy brook",
        species="PCRU",
        site_id="NH001",
        series_id="TEST1",
        sample_length=50,
        window_group="50 rings",
        true_outer_ring_year=1980,
        mode="species_filtered",
        status="ranked",
        reference_count=5,
        candidate_count=5,
        predicted_outer_ring_year=1980,
        error_years=0,
        top1_species="PCRU",
        top1_site_id="NH002",
        top1_reference="Other hemlock site",
        top1_recommended=False,
        correct_year_rank=1,
        reference_fingerprint="abc123",
    )
    values.update(changes)
    return SpeciesResult(**values)


def test_summary_separates_candidate_accuracy_from_recommendation_precision():
    results = [
        _result(),
        _result(
            source_file="me/me001.rwl",
            source_family="other spruce",
            series_id="TEST2",
            predicted_outer_ring_year=1970,
            error_years=-10,
            top1_recommended=True,
            correct_year_rank=2,
        ),
        _result(
            source_file="ma/ma001.rwl",
            source_family="third spruce",
            series_id="TEST3",
            mode="unrestricted",
            predicted_outer_ring_year=1735,
            error_years=-245,
            correct_year_rank=None,
            top1_recommended=True,
        ),
        _result(
            source_file="me/me002.rwl",
            source_family="fourth spruce",
            series_id="TEST4",
            mode="unrestricted",
            predicted_outer_ring_year=None,
            error_years=None,
            candidate_count=0,
            correct_year_rank=None,
            top1_recommended=False,
        ),
    ]

    summary = summarize_results(results)
    filtered = summary["overall"]["species_filtered"]
    assert filtered["samples"] == 2
    assert filtered["source_files"] == 2
    assert filtered["independent_site_families"] == 2
    assert filtered["top1_exact_rate_of_samples"] == 0.5
    assert filtered["top1_within_2_rate_of_predictions"] == 0.5
    assert filtered["recommendation_coverage"] == 0.5
    assert filtered["wrong_recommendation_count"] == 1
    assert filtered["recommendation_precision_within_2"] == 0.0

    unrestricted = summary["overall"]["unrestricted"]
    assert unrestricted["candidate_coverage"] == 0.5
    assert unrestricted["top1_within_2_rate_of_samples"] == 0.0
    assert unrestricted["recommendation_precision_within_2"] == 0.0
    assert unrestricted["same_species_reference_coverage"] is None
    assert unrestricted["samples_without_same_species_reference"] is None
    assert unrestricted["errors_over_49_years"] == 1


def test_empty_species_group_has_defined_zero_sample_summary():
    summary = summarize_results([])
    assert summary["overall"]["species_filtered"]["samples"] == 0
    assert summary["overall"]["species_filtered"]["top1_within_2_rate_of_samples"] is None


def test_large_error_counts_are_reported_for_both_modes_at_over_49_years():
    results = [
        _result(error_years=-49, predicted_outer_ring_year=1931),
        _result(
            source_file="nh/nh002.rwl",
            source_family="second family",
            error_years=-50,
            predicted_outer_ring_year=1930,
        ),
        _result(mode="unrestricted", error_years=49, predicted_outer_ring_year=2029),
        _result(
            source_file="nh/nh003.rwl",
            source_family="third family",
            mode="unrestricted",
            error_years=50,
            predicted_outer_ring_year=2030,
        ),
    ]

    summary = summarize_results(results)["overall"]
    assert summary["species_filtered"]["errors_over_49_years"] == 1
    assert summary["species_filtered"]["errors_over_49_years_rate"] == 0.5
    assert summary["unrestricted"]["errors_over_49_years"] == 1
    assert summary["unrestricted"]["errors_over_49_years_rate"] == 0.5


def test_deterministic_selection_key_does_not_depend_on_checkout_root():
    from pathlib import Path

    from scripts.validate_species import _selection_key

    first_root = Path("/checkout-one/data/reference")
    second_root = Path("/different/location/data/reference")
    assert _selection_key(first_root, first_root / "nh/nh001.rwl", 50, "TEST") == _selection_key(
        second_root, second_root / "nh/nh001.rwl", 50, "TEST"
    )


def test_historical_challenge_cases_lock_the_three_prior_series_and_dates():
    from pathlib import PurePosixPath

    from scripts.validate_species import CHALLENGE_CASES

    assert [(case.site_id, case.species, case.series_id, case.sample_length) for case in CHALLENGE_CASES] == [
        ("MA002", "TSCA", "037021", 50),
        ("NY049", "PIRI", "EHP08BA1", 100),
        ("NY050", "CHTH", "SAG11B", 50),
    ]
    assert [case.expected_outer_ring_year for case in CHALLENGE_CASES] == [1980, 2002, 2015]
    assert [case.prior_unrestricted_error_years for case in CHALLENGE_CASES] == [-245, -21, -68]
    assert all(not PurePosixPath(case.source_file).is_absolute() for case in CHALLENGE_CASES)
