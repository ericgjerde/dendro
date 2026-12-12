#!/usr/bin/env python3
"""Species- and length-stratified, site-family-held-out dating evaluation.

The evaluation is a deterministic audit of the local reference snapshot. Each
eligible source file contributes at most one sample at each window length.
Every reference with the same normalized site name as the source is withheld.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from dendro.crossdating.matcher import CrossdateMatcher
from dendro.reference.chronology_index import ChronologyIndex
from dendro.reference.tucson_parser import parse_rwl_file

DEFAULT_REFERENCE_DIR = Path("data/reference")
DEFAULT_ERA = (1500, 2050)
# Windows are intentionally separated by sample length. A file contributes no
# more than one independently selected ring series at each size.
WINDOW_LENGTHS = ((50, "50 rings"), (100, "100 rings"), (150, "150 rings"))
MATCH_MODES = ("species_filtered", "unrestricted")


@dataclass(frozen=True)
class SpeciesCase:
    source_file: str
    source_family: str
    species: str
    site_id: str
    site_name: str
    series_id: str
    sample_length: int
    window_group: str
    true_outer_ring_year: int
    values: tuple[float, ...]
    challenge_id: str | None = None


@dataclass(frozen=True)
class SpeciesResult:
    source_file: str
    source_family: str
    species: str
    site_id: str
    series_id: str
    sample_length: int
    window_group: str
    true_outer_ring_year: int
    mode: str
    status: str
    reference_count: int
    candidate_count: int
    predicted_outer_ring_year: int | None
    error_years: int | None
    top1_species: str
    top1_site_id: str
    top1_reference: str
    top1_recommended: bool
    correct_year_rank: int | None
    reference_fingerprint: str
    challenge_id: str | None = None


@dataclass(frozen=True)
class ChallengeCaseSpec:
    challenge_id: str
    source_file: str
    site_id: str
    species: str
    series_id: str
    sample_length: int
    expected_outer_ring_year: int
    prior_unrestricted_year: int
    prior_unrestricted_error_years: int


CHALLENGE_CASES = (
    ChallengeCaseSpec(
        challenge_id="legacy_tsca_ma002_037021_50",
        source_file="ma/ma002.rwl",
        site_id="MA002",
        species="TSCA",
        series_id="037021",
        sample_length=50,
        expected_outer_ring_year=1980,
        prior_unrestricted_year=1735,
        prior_unrestricted_error_years=-245,
    ),
    ChallengeCaseSpec(
        challenge_id="legacy_piri_ny049_ehp08ba1_100",
        source_file="ny/ny049.rwl",
        site_id="NY049",
        species="PIRI",
        series_id="EHP08BA1",
        sample_length=100,
        expected_outer_ring_year=2002,
        prior_unrestricted_year=1981,
        prior_unrestricted_error_years=-21,
    ),
    ChallengeCaseSpec(
        challenge_id="legacy_chth_ny050_sag11b_50",
        source_file="ny/ny050.rwl",
        site_id="NY050",
        species="CHTH",
        series_id="SAG11B",
        sample_length=50,
        expected_outer_ring_year=2015,
        prior_unrestricted_year=1947,
        prior_unrestricted_error_years=-68,
    ),
)


def _stable_key(value: str) -> bytes:
    return hashlib.sha256(value.encode("utf-8")).digest()


def _selection_key(reference_dir: Path, rwl_path: Path, length: int, series_id: str) -> bytes:
    relative_path = rwl_path.relative_to(reference_dir).as_posix()
    return _stable_key(f"{relative_path}:{length}:{series_id}")


def discover_species_cases(
    reference_dir: str | Path = DEFAULT_REFERENCE_DIR,
    *,
    window_lengths: tuple[tuple[int, str], ...] = WINDOW_LENGTHS,
) -> tuple[list[SpeciesCase], dict[str, Any]]:
    """Select reproducible end-aligned windows from distinct source files."""
    reference_dir = Path(reference_dir).resolve()
    index = ChronologyIndex(reference_dir)
    name_by_file = {str(Path(entry.filepath).resolve()): entry for entry in index.entries}
    normalizer = CrossdateMatcher(index=index)._normalize_reference_family
    cases: list[SpeciesCase] = []
    skipped: Counter[str] = Counter()

    for rwl_path in sorted(reference_dir.rglob("*.rwl")):
        entry = name_by_file.get(str(rwl_path.resolve()))
        if entry is None or not entry.species:
            skipped["unindexed_or_unknown_species"] += 1
            continue
        try:
            rwl = parse_rwl_file(rwl_path)
        except OSError, ValueError, UnicodeError:
            skipped["unparseable_file"] += 1
            continue
        family = normalizer(entry.site_name or entry.site_id)
        candidates_by_length: dict[int, list[tuple[str, int, np.ndarray]]] = defaultdict(list)
        for series_id, series in rwl.series.items():
            for length, _label in window_lengths:
                start = series.length - length
                if start < 0:
                    continue
                values = np.asarray(series.values[start:], dtype=np.float64)
                # Missing years cannot silently move the endpoint. Such samples
                # are assessed separately by the parser/input integrity tests.
                if len(values) != length or not np.isfinite(values).all() or np.any(values <= 0):
                    continue
                end_year = int(series.end_year)
                if not DEFAULT_ERA[0] <= end_year <= DEFAULT_ERA[1]:
                    continue
                candidates_by_length[length].append((series_id, end_year, values))

        for length, label in window_lengths:
            options = candidates_by_length.get(length, [])
            if not options:
                skipped[f"no_complete_{length}_ring_window"] += 1
                continue
            # Hash selection avoids systematic dependence on Tucson series ID
            # ordering while remaining reproducible across processes.
            series_id, end_year, values = min(
                options,
                key=lambda item: _selection_key(reference_dir, rwl_path, length, item[0]),
            )
            cases.append(
                SpeciesCase(
                    source_file=rwl_path.relative_to(reference_dir).as_posix(),
                    source_family=family,
                    species=entry.species,
                    site_id=entry.site_id,
                    site_name=entry.site_name,
                    series_id=series_id,
                    sample_length=length,
                    window_group=label,
                    true_outer_ring_year=end_year,
                    values=tuple(float(value) for value in values),
                )
            )

    metadata = {
        "reference_files": len([path for path in reference_dir.rglob("*.rwl")]),
        "indexed_entries": len(index.entries),
        "reference_fingerprint": index.fingerprint,
        "indexed_species": sorted({entry.species for entry in index.entries if entry.species}),
        "unique_site_families": len({case.source_family for case in cases}),
        "skipped_counts": dict(sorted(skipped.items())),
        "fixed_era": list(DEFAULT_ERA),
        "window_lengths": [{"rings": n, "label": label} for n, label in window_lengths],
        "family_rule": "Exclude entries whose matcher-normalized site name matches the sample source.",
        "selection_rule": "At most one deterministic series per source file and window length.",
    }
    return cases, metadata


def discover_challenge_cases(
    reference_dir: str | Path = DEFAULT_REFERENCE_DIR,
) -> tuple[list[SpeciesCase], dict[str, Any]]:
    """Load fixed historical error cases without hash-selecting other series."""
    reference_dir = Path(reference_dir).resolve()
    index = ChronologyIndex(reference_dir)
    entry_by_file = {Path(entry.filepath).resolve(): entry for entry in index.entries}
    normalizer = CrossdateMatcher(index=index)._normalize_reference_family
    cases = []

    for spec in CHALLENGE_CASES:
        rwl_path = reference_dir / spec.source_file
        entry = entry_by_file.get(rwl_path.resolve())
        if entry is None or entry.site_id != spec.site_id or entry.species != spec.species:
            raise ValueError(f"Challenge source metadata does not match {spec.source_file}")
        rwl = parse_rwl_file(rwl_path)
        series = rwl.series.get(spec.series_id)
        if series is None:
            raise ValueError(f"Challenge series {spec.series_id} is missing from {spec.source_file}")
        if series.length < spec.sample_length:
            raise ValueError(f"Challenge series {spec.series_id} is shorter than {spec.sample_length} rings")
        values = np.asarray(series.values[-spec.sample_length :], dtype=np.float64)
        if len(values) != spec.sample_length or not np.isfinite(values).all() or np.any(values <= 0):
            raise ValueError(f"Challenge series {spec.series_id} has an incomplete or invalid window")
        if int(series.end_year) != spec.expected_outer_ring_year:
            raise ValueError(
                f"Challenge series {spec.series_id} ends in {series.end_year}, expected "
                f"{spec.expected_outer_ring_year}"
            )
        family = normalizer(entry.site_name or entry.site_id)
        cases.append(
            SpeciesCase(
                source_file=spec.source_file,
                source_family=family,
                species=entry.species,
                site_id=entry.site_id,
                site_name=entry.site_name,
                series_id=spec.series_id,
                sample_length=spec.sample_length,
                window_group=f"{spec.sample_length} rings",
                true_outer_ring_year=spec.expected_outer_ring_year,
                values=tuple(float(value) for value in values),
                challenge_id=spec.challenge_id,
            )
        )

    metadata = {
        "reference_files": len([path for path in reference_dir.rglob("*.rwl")]),
        "indexed_entries": len(index.entries),
        "reference_fingerprint": index.fingerprint,
        "indexed_species": sorted({entry.species for entry in index.entries if entry.species}),
        "unique_site_families": len({case.source_family for case in cases}),
        "skipped_counts": {},
        "fixed_era": list(DEFAULT_ERA),
        "window_lengths": [
            {"rings": length, "label": f"{length} rings"}
            for length in sorted({spec.sample_length for spec in CHALLENGE_CASES})
        ],
        "family_rule": "Exclude entries whose matcher-normalized site name matches the sample source.",
        "selection_rule": "Use the exact fixed historical source series and end-aligned window in each challenge case.",
        "challenge_cases": [asdict(spec) for spec in CHALLENGE_CASES],
    }
    return cases, metadata


def _family_excluded_index(
    base_index: ChronologyIndex,
    source_family: str,
    normalizer,
) -> ChronologyIndex:
    return base_index.subset(
        entry for entry in base_index.entries if normalizer(entry.site_name or entry.site_id) != source_family
    )


def evaluate_cases(
    cases: list[SpeciesCase],
    reference_dir: str | Path = DEFAULT_REFERENCE_DIR,
    *,
    top_n: int = 10,
    min_overlap: int = 30,
) -> list[SpeciesResult]:
    """Run family-held-out matching with a fixed, source-independent era."""
    base_index = ChronologyIndex(reference_dir)
    base_matcher = CrossdateMatcher(index=base_index)
    normalizer = base_matcher._normalize_reference_family
    matcher_by_family: dict[str, CrossdateMatcher] = {}
    results: list[SpeciesResult] = []

    for case in cases:
        matcher = matcher_by_family.get(case.source_family)
        if matcher is None:
            matcher = CrossdateMatcher(
                index=_family_excluded_index(base_index, case.source_family, normalizer)
            )
            matcher_by_family[case.source_family] = matcher

        values = np.asarray(case.values, dtype=np.float64)
        for mode in MATCH_MODES:
            species_filter = [case.species] if mode == "species_filtered" else None
            report = matcher.date_sample(
                values,
                sample_name=f"{case.site_id}/{case.series_id}/{case.sample_length}",
                has_bark_edge=False,
                orientation="auto",
                species_filter=species_filter,
                era_start=DEFAULT_ERA[0],
                era_end=DEFAULT_ERA[1],
                min_overlap=min_overlap,
                top_n=top_n,
            )
            candidates = report.candidates
            best = report.best_candidate
            correct_year_rank = next(
                (
                    rank
                    for rank, candidate in enumerate(candidates, start=1)
                    if abs(candidate.outer_ring_year - case.true_outer_ring_year) <= 2
                ),
                None,
            )
            results.append(
                SpeciesResult(
                    source_file=case.source_file,
                    source_family=case.source_family,
                    species=case.species,
                    site_id=case.site_id,
                    series_id=case.series_id,
                    sample_length=case.sample_length,
                    window_group=case.window_group,
                    true_outer_ring_year=case.true_outer_ring_year,
                    mode=mode,
                    status=report.status,
                    reference_count=int(report.diagnostics.get("reference_count", 0)),
                    candidate_count=len(candidates),
                    predicted_outer_ring_year=best.outer_ring_year if best else None,
                    error_years=(best.outer_ring_year - case.true_outer_ring_year) if best else None,
                    top1_species=best.reference_species if best else "",
                    top1_site_id=best.reference_id if best else "",
                    top1_reference=best.reference_name if best else "",
                    top1_recommended=bool(best.is_recommended) if best else False,
                    correct_year_rank=correct_year_rank,
                    reference_fingerprint=matcher.index.fingerprint,
                    challenge_id=case.challenge_id,
                )
            )
    return results


def _rate(numerator: int, denominator: int) -> float | None:
    return round(numerator / denominator, 4) if denominator else None


def summarize_results(results: list[SpeciesResult]) -> dict[str, Any]:
    """Report independent-site counts, date accuracy, coverage and wrong calls."""

    def summarize(group: list[SpeciesResult]) -> dict[str, Any]:
        count = len(group)
        predictions = [row for row in group if row.error_years is not None]
        recommended = [row for row in group if row.top1_recommended]
        within_2 = [row for row in predictions if abs(row.error_years) <= 2]
        exact = [row for row in predictions if row.error_years == 0]
        top5 = [row for row in group if row.correct_year_rank is not None and row.correct_year_rank <= 5]
        top_species_matches = [row for row in predictions if row.top1_species == row.species]
        is_filtered = bool(group) and group[0].mode == "species_filtered"
        same_species_coverage = [row for row in group if is_filtered and row.reference_count > 0]
        long_error_count = sum(1 for row in predictions if abs(row.error_years) > 49)
        correct_recommended = [
            row for row in recommended if row.error_years is not None and abs(row.error_years) <= 2
        ]
        return {
            "samples": count,
            "source_files": len({row.source_file for row in group}),
            "independent_site_families": len({row.source_family for row in group}),
            "candidate_coverage": _rate(len(predictions), count),
            "same_species_reference_coverage": (
                _rate(len(same_species_coverage), count) if is_filtered else None
            ),
            "samples_without_same_species_reference": (
                count - len(same_species_coverage) if is_filtered else None
            ),
            "errors_over_49_years": long_error_count,
            "errors_over_49_years_rate": _rate(long_error_count, len(predictions)),
            "top1_exact_rate_of_samples": _rate(len(exact), count),
            "top1_within_2_rate_of_samples": _rate(len(within_2), count),
            "top1_within_2_rate_of_predictions": _rate(len(within_2), len(predictions)),
            "correct_year_top5_rate": _rate(len(top5), count),
            "top1_reference_species_match_rate": _rate(len(top_species_matches), len(predictions)),
            "recommended_count": len(recommended),
            "recommendation_coverage": _rate(len(recommended), count),
            "wrong_recommendation_count": sum(
                1 for row in recommended if row.error_years is None or abs(row.error_years) > 2
            ),
            "recommendation_precision_within_2": _rate(
                len(correct_recommended),
                len(recommended),
            ),
            "recommended_exact_count": sum(1 for row in recommended if row.error_years == 0),
            "mean_absolute_error_years": (
                round(float(np.mean([abs(row.error_years) for row in predictions])), 2)
                if predictions
                else None
            ),
        }

    overall = {mode: summarize([row for row in results if row.mode == mode]) for mode in MATCH_MODES}
    species_groups: dict[str, dict[str, Any]] = {}
    length_groups: dict[str, dict[str, Any]] = {}
    species_length_groups: dict[str, dict[str, Any]] = {}
    for species in sorted({row.species for row in results}):
        species_groups[species] = {
            mode: summarize([row for row in results if row.species == species and row.mode == mode])
            for mode in MATCH_MODES
        }
    for length in sorted({row.window_group for row in results}):
        length_groups[length] = {
            mode: summarize([row for row in results if row.window_group == length and row.mode == mode])
            for mode in MATCH_MODES
        }
    for species in sorted({row.species for row in results}):
        species_length_groups[species] = {}
        for length in sorted({row.window_group for row in results if row.species == species}):
            species_length_groups[species][length] = {
                mode: summarize(
                    [
                        row
                        for row in results
                        if row.species == species and row.window_group == length and row.mode == mode
                    ]
                )
                for mode in MATCH_MODES
            }
    return {
        "overall": overall,
        "by_species": species_groups,
        "by_window_length": length_groups,
        "by_species_and_window_length": species_length_groups,
    }


def run_species_validation(
    reference_dir: str | Path = DEFAULT_REFERENCE_DIR,
    *,
    output_json: str | Path | None = None,
    top_n: int = 10,
    min_overlap: int = 30,
    challenge_cases: bool = False,
) -> dict[str, Any]:
    cases, metadata = (
        discover_challenge_cases(reference_dir) if challenge_cases else discover_species_cases(reference_dir)
    )
    results = evaluate_cases(cases, reference_dir, top_n=top_n, min_overlap=min_overlap)
    payload = {
        "schema_version": 1,
        "evaluation_kind": "historical_challenge" if challenge_cases else "species_stratified",
        "method": metadata,
        "case_count": len(cases),
        "modes": list(MATCH_MODES),
        "summary": summarize_results(results),
        "results": [asdict(row) for row in results],
    }
    if output_json:
        Path(output_json).parent.mkdir(parents=True, exist_ok=True)
        Path(output_json).write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    return payload


def print_summary(payload: dict[str, Any]) -> None:
    print("Species and length validation")
    print(f"Cases: {payload['case_count']} from {payload['method']['reference_files']} RWL files")
    print(f"Independent site families: {payload['method']['unique_site_families']}")
    print(f"Fixed outer-ring search era: {DEFAULT_ERA[0]}–{DEFAULT_ERA[1]}")
    print("\nOverall")
    print("Mode               Samples  Sites  Within ±2  Rec. coverage  Wrong rec.  >49 y error")
    for mode, title in (("species_filtered", "Known species"), ("unrestricted", "Unrestricted")):
        row = payload["summary"]["overall"][mode]
        print(
            f"{title:<19} {row['samples']:>7} {row['independent_site_families']:>6} "
            f"{row['top1_within_2_rate_of_samples']:>9.1%} "
            f"{(row['recommendation_coverage'] or 0):>13.1%} "
            f"{row['wrong_recommendation_count']:>11} "
            f"{row['errors_over_49_years']:>12}"
        )
    print("\nBy species and window, top-1 within ±2 years / samples, known-species filter")
    print("Species  Sites  50 rings   100 rings   150 rings   species refs")
    for species, by_length in payload["summary"]["by_species_and_window_length"].items():
        n_sites = max(
            by_length[length]["species_filtered"]["independent_site_families"] for length in by_length
        )
        cells = []
        for label in ("50 rings", "100 rings", "150 rings"):
            stats = by_length.get(label, {}).get("species_filtered")
            cells.append(
                f"{stats['top1_within_2_rate_of_samples']:.0%} ({stats['samples']})"
                if stats and stats["samples"]
                else "—"
            )
        overall = payload["summary"]["by_species"][species]["species_filtered"]
        ref_coverage = overall["same_species_reference_coverage"]
        ref_text = f"{ref_coverage:.1%}" if ref_coverage is not None else "n/a"
        print(f"{species:<8} {n_sites:>5}  {cells[0]:>9}  {cells[1]:>10}  {cells[2]:>10}  {ref_text:>11}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-dir", default=str(DEFAULT_REFERENCE_DIR))
    parser.add_argument("--output-json", default=None)
    parser.add_argument("--top-n", type=int, default=10)
    parser.add_argument("--min-overlap", type=int, default=30)
    parser.add_argument(
        "--challenge-cases",
        action="store_true",
        help="Evaluate the three fixed historical error series instead of selecting the full study sample.",
    )
    args = parser.parse_args()
    result_payload = run_species_validation(
        args.reference_dir,
        output_json=args.output_json,
        top_n=args.top_n,
        min_overlap=args.min_overlap,
        challenge_cases=args.challenge_cases,
    )
    if not result_payload["case_count"]:
        parser.error("No study cases found. The full validation requires raw RWL files.")
    print_summary(result_payload)
