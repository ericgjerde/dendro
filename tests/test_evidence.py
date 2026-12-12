"""Tests for experimental robust family-level dating evidence."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from dendro.crossdating.evidence import (
    METHOD_VERSION,
    _column_nanmedian,
    _huber_stouffer,
    _normalized_family,
    rank_grouped_year_evidence,
)
from dendro.crossdating.matcher import condition_sample
from dendro.reference.chronology_index import MasterChronology, ReferenceManifestEntry


def _entry(
    *,
    site_id: str,
    site_name: str,
    values: np.ndarray,
    species: str = "TSCA",
    start_year: int = 1500,
) -> ReferenceManifestEntry:
    series = np.asarray(values, dtype=np.float64)
    return ReferenceManifestEntry(
        filepath=f"/refs/{site_id.lower()}.rwl",
        site_id=site_id,
        site_name=site_name,
        species=species,
        state="NH",
        start_year=start_year,
        end_year=start_year + len(series) - 1,
        num_years=len(series),
        num_series=10,
        file_type="rwl",
        master=MasterChronology(
            start_year=start_year,
            end_year=start_year + len(series) - 1,
            values=series.tolist(),
            sample_depth=[10] * len(series),
            build_method="rwl-log-hp20-ar1-biweight",
            detrend_method="crossdate",
            standardized=True,
        ),
    )


def _holdout_fixture() -> tuple[np.ndarray, list[ReferenceManifestEntry]]:
    rng = np.random.default_rng(707)
    sample = rng.lognormal(mean=0.0, sigma=0.22, size=80)
    conditioned = condition_sample(sample)
    target_start = 1700
    references = []
    for index in range(4):
        values = rng.normal(size=300)
        values[target_start - 1500 : target_start - 1500 + len(sample)] = conditioned + rng.normal(
            0.0, 0.16, size=len(sample)
        )
        references.append(
            _entry(
                site_id=f"TS{index:03}",
                site_name=f"Independent Site {index}",
                values=values,
            )
        )
    for index in range(4):
        references.append(
            _entry(
                site_id=f"WN{index:03}",
                site_name=f"Unrelated Site {index}",
                values=rng.normal(size=300),
            )
        )
    # Two updates for one site must count as one evidence unit.
    references.append(
        _entry(
            site_id="TS000U",
            site_name="Independent Site 0 update",
            values=references[0].master_values,
        )
    )
    return sample, references


def test_grouped_evidence_recovers_a_replicated_held_out_year():
    sample, references = _holdout_fixture()

    report = rank_grouped_year_evidence(
        sample,
        references,
        sample_name="held-out",
        era_start=1600,
        era_end=1800,
        min_overlap=50,
        top_n=5,
    )

    assert report.method_version == METHOD_VERSION
    assert report.best_year == 1779
    assert report.diagnostics["reference_count"] == 9
    assert report.diagnostics["family_count"] == 8
    assert report.best_candidate.supporting_families >= 4


def test_grouped_evidence_filters_species_and_limits_reported_years():
    sample, references = _holdout_fixture()
    references.append(
        _entry(
            site_id="PI000",
            site_name="Pine Site",
            values=np.random.default_rng(9).normal(size=300),
            species="PIST",
        )
    )

    report = rank_grouped_year_evidence(
        sample,
        references,
        era_start=1750,
        era_end=1785,
        species_filter=["TSCA"],
        min_overlap=50,
    )

    assert report.diagnostics["reference_count"] == 9
    assert all(1750 <= row.outer_ring_year <= 1785 for row in report.candidates)


def test_auto_orientation_selects_the_reverse_match():
    sample, references = _holdout_fixture()

    report = rank_grouped_year_evidence(
        sample[::-1],
        references,
        orientation="auto",
        era_start=1600,
        era_end=1800,
        min_overlap=50,
    )

    assert report.orientation == "bark_to_pith"
    assert report.best_year == 1779


def test_empty_reference_set_returns_an_explanation():
    report = rank_grouped_year_evidence(
        np.arange(20.0) + 1,
        [],
        era_start=1700,
        era_end=1750,
    )

    assert report.best_candidate is None
    assert report.diagnostics["family_count"] == 0
    assert report.warnings


def test_flat_reference_evidence_does_not_choose_an_arbitrary_year():
    sample = np.random.default_rng(11).lognormal(size=60)
    flat_reference = _entry(
        site_id="FLAT",
        site_name="Flat Site",
        values=np.ones(300),
    )

    report = rank_grouped_year_evidence(
        sample,
        [flat_reference],
        era_start=1600,
        era_end=1800,
        min_overlap=30,
    )

    assert report.best_candidate is None
    assert report.warnings


def test_huber_stouffer_limits_single_family_dominance():
    values = np.array(
        [
            [20.0, 3.0],
            [0.0, 3.0],
            [0.0, 3.0],
            [0.0, 3.0],
        ]
    )
    combined = _huber_stouffer(values)

    assert combined[0] < 10.0
    assert combined[1] == pytest.approx(6.0)


def test_empty_family_columns_are_nan_without_warning():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = _column_nanmedian(np.array([[np.nan, 2.0], [np.nan, 4.0]]))

    assert np.isnan(result[0])
    assert result[1] == pytest.approx(3.0)
    assert not caught


def test_family_normalization_matches_matcher_policy():
    assert _normalized_family("North Pond Core update") == "north pond"
    assert _normalized_family("Update / Historical / Core") == "update historical core"


@pytest.mark.parametrize(
    ("values", "kwargs", "message"),
    [
        (np.ones((3, 3)), {}, "one-dimensional"),
        (np.arange(10.0), {"era_start": 1800, "era_end": 1700}, "era_end"),
        (np.arange(10.0), {"min_overlap": 2}, "min_overlap"),
    ],
)
def test_invalid_search_inputs_are_rejected(values, kwargs, message):
    with pytest.raises(ValueError, match=message):
        rank_grouped_year_evidence(values, [], **kwargs)
