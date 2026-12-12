#!/usr/bin/env python3
"""Compare single-series dating with pooled co-terminal RWL series.

For each source RWL file, this selects at most one group of three series for
each 50, 100, and 150-ring suffix. The selected series share a measured end
year, and all references from their normalized source-site family are withheld.
Compare a hash-selected single series, a vote between three separate searches,
and one search using the geometric mean of the synchronized widths.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from dendro.analysis import analyze_sample
from dendro.crossdating.coeval import pool_coeval
from dendro.crossdating.matcher import POLICY_VERSION, CrossdateMatcher
from dendro.reference.chronology_index import ChronologyIndex, ReferenceManifestEntry
from dendro.reference.tucson_parser import RingWidthSeries, parse_rwl_file

DEFAULT_REFERENCE_DIR = Path("data/reference")
DEFAULT_OUTPUT = Path(tempfile.gettempdir()) / "dendro-coeval-validation.json"
DEFAULT_ERA = (1500, 2050)
WINDOW_LENGTHS = (50, 100, 150)
POOL_SIZE = 3


@dataclass(frozen=True)
class AnchorGroup:
    end_year: int
    eligible_count: int
    series_ids: tuple[str, str, str]


@dataclass(frozen=True)
class CoevalCase:
    source_file: str
    source_family: str
    species: str
    site_id: str
    site_name: str
    sample_length: int
    true_outer_ring_year: int
    eligible_group_size: int
    series_ids: tuple[str, str, str]
    baseline_series_id: str
    member_values: tuple[tuple[float, ...], ...]
    pooled_values: tuple[float, ...]


@dataclass(frozen=True)
class MethodObservation:
    method: str
    status: str
    predicted_outer_ring_year: int | None
    error_years: int | None
    is_recommended: bool
    candidate_count: int
    reference_count: int
    top1_reference: str
    top1_species: str
    top1_site_id: str
    top1_score: float | None
    top1_correlation: float | None
    top1_overlap: int | None
    reference_fingerprint: str


def _selection_key(relative_path: str, series_id: str) -> bytes:
    """Stable series ordering, intentionally independent of years and widths."""
    return hashlib.sha256(f"{relative_path}:{series_id}".encode()).digest()


def _select_anchor_group(
    relative_path: str,
    eligible_by_end_year: dict[int, Iterable[str]],
    *,
    pool_size: int = POOL_SIZE,
) -> AnchorGroup | None:
    """Select the largest co-terminal group; break size ties by latest year.

    If more than ``pool_size`` series are eligible at that endpoint, choose
    the lowest SHA-256 ordered IDs. Thus input ordering cannot change the trio.
    """
    candidates: list[tuple[int, tuple[str, ...]]] = []
    for end_year, raw_ids in eligible_by_end_year.items():
        ids = tuple(sorted(set(raw_ids), key=lambda series_id: _selection_key(relative_path, series_id)))
        if len(ids) >= pool_size:
            candidates.append((int(end_year), ids))
    if not candidates:
        return None

    end_year, ids = min(candidates, key=lambda item: (-len(item[1]), -item[0]))
    selected = ids[:pool_size]
    return AnchorGroup(end_year=end_year, eligible_count=len(ids), series_ids=selected)


def _site_family(entry: ReferenceManifestEntry, matcher: CrossdateMatcher) -> str:
    return matcher._normalize_reference_family(entry.site_name or entry.site_id)


def _complete_positive_suffix(series: RingWidthSeries, length: int) -> np.ndarray | None:
    if series.length < length:
        return None
    suffix = np.asarray(series.values[-length:], dtype=np.float64)
    if suffix.shape != (length,) or not np.isfinite(suffix).all() or np.any(suffix <= 0):
        return None
    return suffix


def discover_coeval_cases(
    reference_dir: str | Path,
    index: ChronologyIndex,
    *,
    lengths: tuple[int, ...] = WINDOW_LENGTHS,
    era: tuple[int, int] = DEFAULT_ERA,
) -> tuple[list[CoevalCase], dict]:
    """Extract deterministic co-terminal triples from known-species RWL files."""
    reference_dir = Path(reference_dir).resolve()
    index_root = Path(index.data_dir).resolve() if index.data_dir else reference_dir
    matcher_for_family = CrossdateMatcher(index=index)
    entries_by_relative_path: dict[str, ReferenceManifestEntry] = {}
    for entry in index.entries:
        try:
            relative_path = Path(entry.filepath).resolve().relative_to(index_root).as_posix()
        except ValueError:
            continue
        entries_by_relative_path[relative_path] = entry

    cases: list[CoevalCase] = []
    skipped: Counter[str] = Counter()
    selected_group_sizes: Counter[int] = Counter()

    for rwl_path in sorted(reference_dir.rglob("*.rwl")):
        relative_path = rwl_path.relative_to(reference_dir).as_posix()
        entry = entries_by_relative_path.get(relative_path)
        if entry is None:
            skipped["unindexed_source_file"] += 1
            continue
        if not entry.species:
            skipped["unknown_species"] += 1
            continue

        try:
            parsed = parse_rwl_file(rwl_path)
        except OSError, UnicodeError, ValueError:
            skipped["unparseable_source_file"] += 1
            continue
        if not parsed.series:
            skipped["empty_source_file"] += 1
            continue

        # For each length, form common endpoint groups only from series with a
        # complete, positive suffix and an endpoint inside the fixed era.
        for length in lengths:
            by_end_year: dict[int, list[str]] = defaultdict(list)
            suffixes: dict[str, np.ndarray] = {}
            for series_id, series in parsed.series.items():
                end_year = int(series.end_year)
                if not era[0] <= end_year <= era[1]:
                    continue
                suffix = _complete_positive_suffix(series, length)
                if suffix is None:
                    continue
                by_end_year[end_year].append(series_id)
                suffixes[series_id] = suffix

            group = _select_anchor_group(relative_path, by_end_year)
            if group is None:
                skipped[f"no_three_co_terminal_{length}_ring_series"] += 1
                continue

            selected = [suffixes[series_id] for series_id in group.series_ids]
            pooled = pool_coeval(selected)
            if pooled.shape != (length,) or not np.isfinite(pooled).all() or np.any(pooled <= 0):
                skipped[f"invalid_pooled_{length}_ring_sample"] += 1
                continue

            source_family = _site_family(entry, matcher_for_family)
            cases.append(
                CoevalCase(
                    source_file=relative_path,
                    source_family=source_family,
                    species=entry.species.upper(),
                    site_id=entry.site_id,
                    site_name=entry.site_name,
                    sample_length=length,
                    true_outer_ring_year=group.end_year,
                    eligible_group_size=group.eligible_count,
                    series_ids=group.series_ids,
                    baseline_series_id=group.series_ids[0],
                    member_values=tuple(tuple(map(float, values)) for values in selected),
                    pooled_values=tuple(float(value) for value in pooled),
                )
            )
            selected_group_sizes[group.eligible_count] += 1

    cases.sort(key=lambda case: (case.source_file, case.sample_length))
    return cases, {
        "source_files_seen": len(list(reference_dir.rglob("*.rwl"))),
        "selected_cases": len(cases),
        "selected_files": len({case.source_file for case in cases}),
        "selected_families": len({case.source_family for case in cases}),
        "selected_group_sizes": {str(size): count for size, count in sorted(selected_group_sizes.items())},
        "skipped_counts": dict(sorted(skipped.items())),
        "selection": {
            "series_per_pool": POOL_SIZE,
            "largest_eligible_group_then_latest_end_year": True,
            "trio_order": "SHA256(relative_path:series_id), ascending; independent of width/year",
            "tie_rule": "for equal group sizes, choose the latest shared end year",
            "per_file_per_length_limit": 1,
        },
    }


def _family_matcher_cache(index: ChronologyIndex, cases: list[CoevalCase]) -> dict[str, CrossdateMatcher]:
    """Create one matcher for each source family with that family withheld."""
    family_normalizer = CrossdateMatcher(index=index)
    entries_by_family: dict[str, list[ReferenceManifestEntry]] = defaultdict(list)
    for entry in index.entries:
        family = _site_family(entry, family_normalizer)
        if family:
            entries_by_family[family].append(entry)

    cache: dict[str, CrossdateMatcher] = {}
    index_root = Path(index.data_dir).resolve() if index.data_dir else Path.cwd()
    requested_families = sorted({case.source_family for case in cases})
    for family in requested_families:
        family_entries = entries_by_family.get(family, [])
        family_files = [entry.filepath for entry in family_entries]
        family_files.extend(
            str(index_root / case.source_file) for case in cases if case.source_family == family
        )
        site_ids = [entry.site_id for entry in family_entries]
        site_names = [entry.site_name for entry in family_entries]
        filtered = index.subset_excluding(
            filepaths=family_files,
            site_ids=site_ids,
            site_names=site_names,
        )
        # Verify the source family was actually removed. A cached index that
        # fails this check would leak the held-out source into its own trial.
        remaining = [entry for entry in filtered.entries if _site_family(entry, family_normalizer) == family]
        if remaining:
            raise RuntimeError(f"Source family exclusion failed for {family!r}.")
        cache[family] = CrossdateMatcher(index=filtered)
    return cache


def _observe(
    matcher: CrossdateMatcher,
    case: CoevalCase,
    values: tuple[float, ...],
    *,
    method: str,
) -> MethodObservation:
    report = analyze_sample(
        matcher,
        np.asarray(values, dtype=np.float64),
        sample_name=f"{case.source_file}:{case.sample_length}:{method}",
        orientation="oldest_to_newest",
        species_filter=[case.species],
        era_start=DEFAULT_ERA[0],
        era_end=DEFAULT_ERA[1],
        top_n=10,
    )
    best = report.best_candidate
    predicted = int(best.outer_ring_year) if best is not None else None
    return MethodObservation(
        method=method,
        status=report.status,
        predicted_outer_ring_year=predicted,
        error_years=(predicted - case.true_outer_ring_year) if predicted is not None else None,
        is_recommended=bool(best.is_recommended) if best is not None else False,
        candidate_count=len(report.candidates),
        reference_count=int(report.diagnostics.get("reference_count", 0)),
        top1_reference=best.reference_name if best is not None else "",
        top1_species=best.reference_species if best is not None else "",
        top1_site_id=best.reference_id if best is not None else "",
        top1_score=float(best.composite_score) if best is not None else None,
        top1_correlation=float(best.correlation) if best is not None else None,
        top1_overlap=int(best.overlap) if best is not None else None,
        reference_fingerprint=str(report.diagnostics.get("reference_fingerprint", matcher.index.fingerprint)),
    )


def _observation_metrics(rows: list[dict], method_key: str, *, family_key: str = "source_family") -> dict:
    observations = [(row, row[method_key]) for row in rows]
    sample_count = len(observations)
    predicted = [(row, obs) for row, obs in observations if obs["predicted_outer_ring_year"] is not None]
    recommendations = [(row, obs) for row, obs in observations if obs["is_recommended"]]
    exact = [(row, obs) for row, obs in predicted if obs["error_years"] == 0]
    within2 = [(row, obs) for row, obs in predicted if abs(obs["error_years"]) <= 2]
    recommended_exact = [(row, obs) for row, obs in recommendations if obs["error_years"] == 0]
    recommended_within2 = [(row, obs) for row, obs in recommendations if abs(obs["error_years"]) <= 2]
    wrong_recommendations = [(row, obs) for row, obs in recommendations if abs(obs["error_years"]) > 2]
    wrong_top1 = [(row, obs) for row, obs in predicted if abs(obs["error_years"]) > 2]

    def rate(numerator: int, denominator: int) -> float | None:
        return numerator / denominator if denominator else None

    return {
        "sample_count": sample_count,
        "source_file_count": len({row["source_file"] for row, _ in observations}),
        "source_family_count": len({row[family_key] for row, _ in observations}),
        "candidate_coverage_count": len(predicted),
        "candidate_coverage_rate": rate(len(predicted), sample_count),
        "exact_count": len(exact),
        "exact_rate_of_samples": rate(len(exact), sample_count),
        "within_2_count": len(within2),
        "within_2_rate_of_samples": rate(len(within2), sample_count),
        "within_2_rate_of_predictions": rate(len(within2), len(predicted)),
        "recommendation_count": len(recommendations),
        "recommendation_coverage_rate": rate(len(recommendations), sample_count),
        "recommended_exact_count": len(recommended_exact),
        "recommended_within_2_count": len(recommended_within2),
        "recommendation_precision_within_2": rate(len(recommended_within2), len(recommendations)),
        "wrong_recommendation_count": len(wrong_recommendations),
        "wrong_top1_count": len(wrong_top1),
        "errors_at_least_50_years": sum(abs(obs["error_years"]) >= 50 for _, obs in predicted),
    }


def _paired_summary(rows: list[dict]) -> dict:
    outcomes = Counter()
    for row in rows:
        single_error = row["single"]["error_years"]
        pooled_error = row["pooled"]["error_years"]
        single_abs = abs(single_error) if single_error is not None else float("inf")
        pooled_abs = abs(pooled_error) if pooled_error is not None else float("inf")
        if pooled_abs < single_abs:
            outcomes["pooled_wins"] += 1
        elif pooled_abs > single_abs:
            outcomes["pooled_losses"] += 1
        else:
            outcomes["ties"] += 1
    return {"pairs": len(rows), **dict(sorted(outcomes.items()))}


def vote_year(years: Iterable[int | None]) -> int | None:
    """Vote on top years only. Counter resolves ties by input order, fixed before dating."""
    counts = Counter(year for year in years if year is not None)
    return counts.most_common(1)[0][0] if counts else None


def family_bootstrap(
    rows: list[dict], *, baseline: str = "single", repeats: int = 10000, seed: int = 421
) -> dict:
    """Estimate the paired change in exact recovery, keeping whole families together."""
    groups = defaultdict(list)
    for row in rows:
        gain = int(row["pooled"]["error_years"] == 0) - int(row[baseline]["error_years"] == 0)
        groups[row["source_family"]].append(gain)
    result = {
        "unit": "normalized_source_family",
        "family_count": len(groups),
        "paired_exact_rate_change": None,
        "percentile_interval_95": None,
        "seed": seed,
        "repeats": repeats,
    }
    if not groups:
        return result
    sizes = np.array([len(groups[key]) for key in sorted(groups)])
    gains = np.array([sum(groups[key]) for key in sorted(groups)])
    result["paired_exact_rate_change"] = int(gains.sum()) / len(rows)
    if len(groups) >= 2:
        picks = np.random.default_rng(seed).integers(len(groups), size=(repeats, len(groups)))
        estimates = gains[picks].sum(axis=1) / sizes[picks].sum(axis=1)
        result["percentile_interval_95"] = np.quantile(estimates, [0.025, 0.975]).tolist()
    return result


def summarize(rows: list[dict]) -> dict:
    """Summarize accuracy, coverage, recommendation quality, and paired errors."""
    by_length: dict[str, list[dict]] = defaultdict(list)
    by_species: dict[str, list[dict]] = defaultdict(list)
    by_length_species: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_length[str(row["sample_length"])].append(row)
        by_species[row["species"]].append(row)
        by_length_species[f"{row['sample_length']}:{row['species']}"].append(row)

    def controls(group: list[dict]) -> dict:
        if not group or "vote" not in group[0]:
            return {}
        return {
            "individual_search_count": sum(len(row["member_years"]) for row in group),
            "individual_exact_count": sum(
                year == row["true_outer_ring_year"] for row in group for year in row["member_years"]
            ),
            "vote_exact_count": sum(row["vote"]["error_years"] == 0 for row in group),
            "vote_errors_at_least_50_years": sum(
                row["vote"]["error_years"] is not None and abs(row["vote"]["error_years"]) >= 50
                for row in group
            ),
        }

    def method_summaries(grouped: dict[str, list[dict]]) -> dict:
        result = {}
        for key, group in sorted(grouped.items()):
            result[key] = {
                "single": _observation_metrics(group, "single"),
                "pooled": _observation_metrics(group, "pooled"),
                "paired_absolute_year_error": _paired_summary(group),
                **controls(group),
            }
        return result

    return {
        "overall": {
            "single": _observation_metrics(rows, "single"),
            "pooled": _observation_metrics(rows, "pooled"),
            "paired_absolute_year_error": _paired_summary(rows),
            "paired_exact_bootstrap": family_bootstrap(rows),
            **controls(rows),
            **({"pooled_vs_vote_bootstrap": family_bootstrap(rows, baseline="vote")}
               if rows and "vote" in rows[0] else {}),
        },
        "by_length": method_summaries(by_length),
        "by_species": method_summaries(by_species),
        "by_length_and_species": method_summaries(by_length_species),
    }


def run(reference_dir: str | Path = DEFAULT_REFERENCE_DIR) -> dict:
    """Run the benchmark with a temporary reference snapshot to avoid writes."""
    source_dir = Path(reference_dir).resolve()
    if not source_dir.is_dir():
        raise FileNotFoundError(f"Reference directory not found: {source_dir}")

    with tempfile.TemporaryDirectory(prefix="dendro-coeval-reference-") as scratch:
        snapshot = Path(scratch) / "reference"
        shutil.copytree(source_dir, snapshot)
        index = ChronologyIndex(snapshot)
        cases, selection = discover_coeval_cases(source_dir, index)
        matchers = _family_matcher_cache(index, cases)

        rows = []
        for case in cases:
            matcher = matchers[case.source_family]
            individuals = [
                _observe(matcher, case, values, method="single") for values in case.member_values
            ]
            member_years = [result.predicted_outer_ring_year for result in individuals]
            voted = vote_year(member_years)
            pooled = _observe(matcher, case, case.pooled_values, method="pooled_geometric_mean")
            rows.append(
                {
                    "source_file": case.source_file,
                    "source_family": case.source_family,
                    "site_id": case.site_id,
                    "site_name": case.site_name,
                    "species": case.species,
                    "sample_length": case.sample_length,
                    "true_outer_ring_year": case.true_outer_ring_year,
                    "eligible_group_size": case.eligible_group_size,
                    "series_ids": list(case.series_ids),
                    "baseline_series_id": case.baseline_series_id,
                    "orientation": "oldest_to_newest",
                    "single": asdict(individuals[0]),
                    "member_years": member_years,
                    "vote": {
                        "predicted_outer_ring_year": voted,
                        "error_years": voted - case.true_outer_ring_year if voted is not None else None,
                    },
                    "pooled": asdict(pooled),
                }
            )

        summary = summarize(rows)
        return {
            "schema_version": 2,
            "policy_version": POLICY_VERSION,
            "generated_at_utc": datetime.now(UTC).isoformat(),
            "reference_dir": str(source_dir),
            "reference_fingerprint": index.fingerprint,
            "config": {
                "era_start": DEFAULT_ERA[0],
                "era_end": DEFAULT_ERA[1],
                "sample_lengths": list(WINDOW_LENGTHS),
                "pool_size": POOL_SIZE,
                "pool_method": "geometric_mean_of_positive_synchronized_widths",
                "orientation": "oldest_to_newest",
                "species_filter": "source RWL metadata species code",
                "top_n": 10,
                "family_holdout": "all references with the source normalized site family, plus source file paths",
                "single_baseline": "lowest SHA-256 ordered series ID from the selected triple",
                "vote_baseline": "most common individual first year, ties by first available in hash order",
            },
            "selection": selection,
            "summary": summary,
            "samples": rows,
            "interpretation_limits": [
                "Series from one RWL file may share a tree, core, or collection history; a selected triple is not three independent sites.",
                "At most one triple per length and source file is retained; 50/100/150-ring trials from a file are dependent.",
                "This benchmark uses known species and source-site-family exclusion; it does not establish performance for buildings or unknown materials.",
                "Small species and family denominators can produce unstable rates; report counts alongside rates.",
            ],
        }


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-dir", type=Path, default=DEFAULT_REFERENCE_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    output = args.output.expanduser().resolve()
    report = run(args.reference_dir)
    if not report["samples"]:
        parser.error("No complete co-terminal triples. This study requires raw RWL files.")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(output)


if __name__ == "__main__":
    main()
