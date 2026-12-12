"""Compare experimental grouped evidence with the production matcher.

Runs strict source site-family holdouts over short and sparse-species RWL series
in one fixed calendar window. It reports ranking accuracy only; it does not tune
the experimental method or change release policy.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

from dendro.crossdating.benchmark import discover_benchmark_cases
from dendro.crossdating.evidence import rank_grouped_year_evidence
from dendro.crossdating.matcher import CrossdateMatcher
from dendro.reference.chronology_index import ChronologyIndex
from dendro.reference.tucson_parser import parse_rwl_file


def _accuracy(rows: list[tuple[int, int | None]]) -> dict[str, int]:
    return {
        "cases": len(rows),
        "exact": sum(error == 0 for _, error in rows if error is not None),
        "within_2": sum(abs(error) <= 2 for _, error in rows if error is not None),
        "within_5": sum(abs(error) <= 5 for _, error in rows if error is not None),
        "no_candidate": sum(error is None for _, error in rows),
    }


def _print_comparison(
    label: str, baseline: list[tuple[int, int | None]], grouped: list[tuple[int, int | None]]
) -> None:
    base = _accuracy(baseline)
    experiment = _accuracy(grouped)
    print(
        f"{label}: n={base['cases']} | matcher exact/±2/±5="
        f"{base['exact']}/{base['within_2']}/{base['within_5']} | "
        f"grouped exact/±2/±5={experiment['exact']}/{experiment['within_2']}/{experiment['within_5']} | "
        f"no candidate={base['no_candidate']}/{experiment['no_candidate']}"
    )


def run(
    reference_dir: Path, era_start: int, era_end: int, sparse_max_refs: int, short_max_length: int
) -> None:
    base_index = ChronologyIndex(reference_dir)
    normalizer = CrossdateMatcher(index=base_index)
    cases = discover_benchmark_cases(reference_dir, min_length=50)
    selected = []
    for case in cases:
        if not era_start <= case.true_end_year <= era_end:
            continue
        source_family = normalizer._normalize_reference_family(case.site_name)
        heldout_entries = [
            entry
            for entry in base_index.entries
            if normalizer._normalize_reference_family(entry.site_name) != source_family
        ]
        matcher = CrossdateMatcher(index=base_index.subset(heldout_entries))
        species_filter = [case.species] if case.species else None
        search_plan = matcher.search_plan(
            sample_length=case.length,
            species_filter=species_filter,
            era_start=era_start,
            era_end=era_end,
            min_overlap=30,
            max_references=250,
        )
        if case.length <= short_max_length or search_plan.reference_count <= sparse_max_refs:
            selected.append((case, matcher, search_plan))
    if not selected:
        print("No benchmark cases matched the short-series or sparse-species selection.")
        return

    rwl_cache = {}
    baseline: list[tuple[int, int | None]] = []
    grouped: list[tuple[int, int | None]] = []
    by_length: dict[str, tuple[list[tuple[int, int | None]], list[tuple[int, int | None]]]] = {}
    by_species: dict[str, tuple[list[tuple[int, int | None]], list[tuple[int, int | None]]]] = defaultdict(
        lambda: ([], [])
    )

    for case_number, (case, matcher, search) in enumerate(selected, start=1):
        rwl = rwl_cache.get(case.test_file)
        if rwl is None:
            rwl = parse_rwl_file(case.test_file)
            rwl_cache[case.test_file] = rwl
        series = rwl.series[case.series_id]

        species_filter = [case.species] if case.species else None
        evidence_entries = []
        seen = set()
        for lane in search.lanes:
            for entry in lane.entries:
                key = entry.filepath
                if key not in seen:
                    evidence_entries.append(entry)
                    seen.add(key)

        matcher_report = matcher.date_sample(
            values=series.values,
            sample_name=case.series_id,
            has_bark_edge=True,
            species_filter=species_filter,
            era_start=era_start,
            era_end=era_end,
            min_overlap=30,
            top_n=10,
        )
        evidence_report = rank_grouped_year_evidence(
            series.values,
            evidence_entries,
            sample_name=case.series_id,
            era_start=era_start,
            era_end=era_end,
            orientation="auto",
            min_overlap=30,
            top_n=10,
        )

        match_year = matcher_report.best_candidate.outer_ring_year if matcher_report.best_candidate else None
        evidence_year = evidence_report.best_year
        match_error = match_year - case.true_end_year if match_year is not None else None
        evidence_error = evidence_year - case.true_end_year if evidence_year is not None else None
        baseline.append((case.length, match_error))
        grouped.append((case.length, evidence_error))

        bucket = "50-99" if case.length < 100 else "100+"
        if bucket not in by_length:
            by_length[bucket] = ([], [])
        by_length[bucket][0].append((case.length, match_error))
        by_length[bucket][1].append((case.length, evidence_error))
        by_species[case.species][0].append((case.length, match_error))
        by_species[case.species][1].append((case.length, evidence_error))
        if case_number % 25 == 0:
            print(f"Processed {case_number}/{len(selected)} selected cases", flush=True)

    print(f"Protocol: fixed era {era_start}–{era_end}; source site family excluded; min overlap 30")
    print(
        f"Selection: {len(selected)} cases with length <= {short_max_length} or <= {sparse_max_refs} same-species references"
    )
    print(
        "Grouped lane union uses the production matcher’s resolved reference lanes; fallback lane penalties are not modeled."
    )
    _print_comparison("all", baseline, grouped)
    for bucket in sorted(by_length):
        _print_comparison(f"length {bucket}", *by_length[bucket])
    for species in sorted(by_species):
        _print_comparison(f"species {species}", *by_species[species])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-dir", type=Path, default=Path("data/reference"))
    parser.add_argument("--era-start", type=int, default=1500)
    parser.add_argument("--era-end", type=int, default=2050)
    parser.add_argument("--sparse-max-refs", type=int, default=8)
    parser.add_argument("--short-max-length", type=int, default=100)
    args = parser.parse_args()
    run(args.reference_dir, args.era_start, args.era_end, args.sparse_max_refs, args.short_max_length)


if __name__ == "__main__":
    main()
