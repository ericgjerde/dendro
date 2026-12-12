"""Regression checks for exploratory material inference policy."""

from pathlib import Path

import numpy as np
import pytest

from dendro.materials.inference import (
    MaterialInferenceContext,
    MaterialInferenceEngine,
    _adjusted_alignment_p_value,
    _reference_family_key,
    _screening_score,
)
from dendro.reference.tucson_parser import load_measurements_csv

REF_DIR = Path(__file__).parent.parent / "data" / "reference"
SAMPLE_PATH = Path(__file__).parent / "fixtures" / "walpole" / "bp7s_measurements.csv"


def _engine_and_sample() -> tuple[MaterialInferenceEngine, np.ndarray, MaterialInferenceContext]:
    values = np.asarray(load_measurements_csv(SAMPLE_PATH)["width"], dtype=np.float64)
    engine = MaterialInferenceEngine(reference_dir=REF_DIR)
    context = MaterialInferenceContext(
        town="Walpole",
        state="NH",
        built_year_range=(1760, 1800),
        member_type="frame",
    )
    return engine, values, context


def test_reference_pool_size_adjustment_penalizes_more_search_opportunities():
    single_alignment_p = 0.001
    few_references = _adjusted_alignment_p_value(single_alignment_p, 12)
    many_references = _adjusted_alignment_p_value(single_alignment_p, 120)

    assert few_references == pytest.approx(0.012)
    assert many_references == pytest.approx(0.12)
    assert _screening_score(few_references) > _screening_score(many_references)


def test_reference_files_from_the_same_site_share_one_multiplicity_family():
    assert _reference_family_key("Porters Creek historical", "TN012") == "porters creek"
    assert _reference_family_key("PORTERS_CREEK update", "TN012") == "porters creek"


def test_bp7s_material_rank_is_explicitly_exploratory():
    engine, values, context = _engine_and_sample()

    report = engine.infer(
        values,
        sample_name="bp7s",
        context=context,
        era_start=1600,
        era_end=1900,
    )

    assert report.status == "ranked"
    assert report.recommended_material is None
    assert report.candidates
    assert report.candidates[0].best_outer_ring_year == 1779
    assert report.diagnostics["material_recommendation_available"] is False
    assert report.diagnostics["effective_era"] == [1735, 1825]
    assert any("exploratory" in warning for warning in report.warnings)
    total_trials = report.diagnostics["total_reference_files_searched"] * 91 * 2
    for candidate in report.candidates:
        assert candidate.tested_alignment_count == total_trials
        assert 0.0 <= candidate.score <= 1.0


def test_shuffled_ring_sequences_never_receive_material_recommendations():
    engine, values, context = _engine_and_sample()
    rng = np.random.default_rng(20261211)

    for index in range(12):
        report = engine.infer(
            rng.permutation(values),
            sample_name=f"shuffled-{index}",
            context=context,
            era_start=1600,
            era_end=1900,
        )
        assert report.recommended_material is None


def test_state_filter_is_clamped_to_supported_states():
    engine, values, context = _engine_and_sample()

    report = engine.infer(
        values,
        sample_name="bp7s-ma-only",
        context=context,
        era_start=1600,
        era_end=1900,
        state_filter=["me", "CA"],
    )

    assert report.diagnostics["effective_state_filter"] == ["ME"]
    assert any("CA" in warning for warning in report.warnings)


def test_unsupported_state_filter_returns_inconclusive_without_broadening():
    engine, values, context = _engine_and_sample()

    report = engine.infer(
        values,
        sample_name="unsupported-state",
        context=context,
        state_filter=["CA"],
    )

    assert report.status == "inconclusive"
    assert report.candidates == []
    assert report.diagnostics["effective_state_filter"] == []


def test_outside_context_era_returns_inconclusive():
    engine, values, context = _engine_and_sample()

    report = engine.infer(
        values,
        sample_name="outside-era",
        context=context,
        era_start=1850,
        era_end=1900,
    )

    assert report.status == "inconclusive"
    assert report.recommended_material is None
    assert report.support_status == "outside_context_era"
    assert report.candidates == []


def test_nonfinite_or_invalid_p_values_do_not_create_evidence():
    assert _adjusted_alignment_p_value(None, 100) is None
    assert _adjusted_alignment_p_value(float("nan"), 100) is None
    assert _adjusted_alignment_p_value(float("inf"), 100) is None
    assert _adjusted_alignment_p_value(-0.1, 100) is None
    assert _adjusted_alignment_p_value(0.5, 100) == 1.0
    assert _screening_score(None) == 0.0
    assert _screening_score(0.05) == 0.0
