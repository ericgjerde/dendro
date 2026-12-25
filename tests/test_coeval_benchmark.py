"""Focused tests for deterministic co-terminal sample selection and metrics."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from dendro.reference.chronology_index import ChronologyIndex
from scripts.validate_coeval import (
    _family_matcher_cache,
    _select_anchor_group,
    _selection_key,
    discover_coeval_cases,
    summarize,
)


def test_anchor_selection_uses_largest_group_then_latest_year_and_hash_order():
    groups = {
        1800: ["A", "B", "C"],
        1780: ["A", "B", "C", "D"],
        1790: ["A", "B", "C", "D"],
    }

    selected = _select_anchor_group("nh/nh001.rwl", groups)
    reversed_input = _select_anchor_group(
        "nh/nh001.rwl",
        {year: list(reversed(ids)) for year, ids in reversed(list(groups.items()))},
    )

    expected = tuple(
        sorted(groups[1790], key=lambda series_id: _selection_key("nh/nh001.rwl", series_id))[:3]
    )
    assert selected is not None
    assert reversed_input == selected
    assert selected.end_year == 1790
    assert selected.eligible_count == 4
    assert selected.series_ids == expected
    assert len(set(selected.series_ids)) == 3


def test_selection_hash_depends_only_on_relative_path_and_series_id():
    expected = hashlib.sha256(b"nh/nh001.rwl:ABC123").digest()
    assert _selection_key("nh/nh001.rwl", "ABC123") == expected
    assert _selection_key("nh/nh001.rwl", "ABC123") == _selection_key("nh/nh001.rwl", "ABC123")
    assert _selection_key("me/me001.rwl", "ABC123") != expected


def _write_rwl(
    path: Path, *, first_year: int = 1651, series_ids: tuple[str, ...] = ("A001", "B001", "C001", "D001")
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for series_number, series_id in enumerate(series_ids):
        for offset in range(0, 150, 10):
            values = [
                1100 + series_number * 73 + ((year * 7 + series_number * 13) % 401)
                for year in range(first_year + offset, first_year + offset + 10)
            ]
            lines.append(
                f"{series_id:<8}{first_year + offset:>4}" + "".join(f"{value:>6}" for value in values)
            )
        lines.append(f"{series_id:<8}{first_year + 150:>4}{-9999:>6}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    sidecar = path.with_name(f"{path.stem}-rwl-noaa.txt")
    sidecar.write_text(
        "\n".join(
            [
                "# Cook - Coeval Site - PCRU - ITRDB NH999",
                "# NOAA_Landing_Page: https://www.ncei.noaa.gov/access/paleo-search/study/1",
                "# Site_Information",
                "#   Site_Name: Coeval Site",
                "#   Location: New Hampshire",
                "# Species",
                "#   Tree_Species_Code: PCRU",
                "",
            ]
        ),
        encoding="utf-8",
    )


def test_discovery_extracts_one_three_series_triple_per_file_and_length(tmp_path: Path):
    reference_dir = tmp_path / "reference"
    source = reference_dir / "nh" / "nh999.rwl"
    _write_rwl(source)
    index = ChronologyIndex(reference_dir)

    cases, diagnostics = discover_coeval_cases(reference_dir, index)

    assert len(cases) == 3
    assert {case.sample_length for case in cases} == {50, 100, 150}
    assert {case.source_file for case in cases} == {"nh/nh999.rwl"}
    assert {case.source_family for case in cases} == {"coeval site"}
    assert {case.species for case in cases} == {"PCRU"}
    assert all(case.true_outer_ring_year == 1800 for case in cases)
    assert all(case.eligible_group_size == 4 for case in cases)
    assert all(len(set(case.series_ids)) == 3 for case in cases)

    for case in cases:
        assert case.series_ids[0] == case.baseline_series_id
        assert len(case.member_values) == 3
        assert all(len(widths) == case.sample_length for widths in case.member_values)
        assert len(case.pooled_values) == case.sample_length
        assert np.isfinite(case.pooled_values).all()
        assert np.all(np.asarray(case.pooled_values) > 0)
    assert diagnostics["selected_cases"] == 3
    assert diagnostics["selected_files"] == 1
    assert diagnostics["selected_families"] == 1

    matchers = _family_matcher_cache(index, cases)
    assert set(matchers) == {"coeval site"}
    assert matchers["coeval site"].index.entries == []


def _method(
    *,
    predicted: int | None,
    true_year: int,
    recommended: bool = False,
) -> dict:
    return {
        "method": "test",
        "status": "recommended" if recommended else "ranked",
        "predicted_outer_ring_year": predicted,
        "error_years": predicted - true_year if predicted is not None else None,
        "is_recommended": recommended,
        "candidate_count": 1 if predicted is not None else 0,
        "reference_count": 4,
        "top1_reference": "fixture",
        "top1_species": "PCRU",
        "top1_site_id": "NH001",
        "top1_score": 0.5 if predicted is not None else None,
        "top1_correlation": 0.6 if predicted is not None else None,
        "top1_overlap": 50 if predicted is not None else None,
        "reference_fingerprint": "fixture",
    }


def test_summary_reports_coverage_wrong_recommendations_and_paired_outcomes():
    rows = [
        {
            "source_file": "nh/nh001.rwl",
            "source_family": "family one",
            "species": "PCRU",
            "sample_length": 50,
            "true_outer_ring_year": 1800,
            "single": _method(predicted=1789, true_year=1800),
            "pooled": _method(predicted=1801, true_year=1800, recommended=True),
        },
        {
            "source_file": "me/me001.rwl",
            "source_family": "family two",
            "species": "PCRU",
            "sample_length": 50,
            "true_outer_ring_year": 1850,
            "single": _method(predicted=1850, true_year=1850),
            "pooled": _method(predicted=None, true_year=1850),
        },
    ]

    result = summarize(rows)
    pooled = result["overall"]["pooled"]
    assert pooled["candidate_coverage_count"] == 1
    assert pooled["candidate_coverage_rate"] == 0.5
    assert pooled["within_2_count"] == 1
    assert pooled["recommendation_count"] == 1
    assert pooled["recommendation_coverage_rate"] == 0.5
    assert pooled["recommended_within_2_count"] == 1
    assert pooled["wrong_recommendation_count"] == 0
    paired = result["by_length"]["50"]["paired_absolute_year_error"]
    assert paired == {"pairs": 2, "pooled_wins": 1, "pooled_losses": 1}
    assert result["by_species"]["PCRU"]["pooled"]["source_family_count"] == 2


def test_cluster_bootstrap_preserves_pairs_and_weights_family_sizes():
    from scripts.validate_coeval import family_bootstrap

    def row(family, gain):
        return {
            "source_family": family,
            "single": {"error_years": 1 if gain else 0},
            "pooled": {"error_years": 0 if gain else 1},
        }

    rows = [row("A", True), row("A", True), row("B", False)]
    result = family_bootstrap(rows, repeats=200)
    assert result == family_bootstrap(rows[::-1], repeats=200)
    assert result["paired_exact_rate_change"] == 1 / 3
    assert result["percentile_interval_95"] == [-1, 1]
    assert family_bootstrap(rows[:2])["percentile_interval_95"] is None



def test_vote_compares_the_same_three_series_without_using_their_true_year():
    from scripts.validate_coeval import vote_year

    assert vote_year([1851, 1779, 1779]) == 1779
    assert vote_year([1851, 1779, 1660]) == 1851
    assert vote_year([None, 1779, 1660]) == 1779
    assert vote_year([None] * 3) is None
