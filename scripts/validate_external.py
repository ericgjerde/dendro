"""Reproduce the external Dendro 0.3 study without adding evaluation data to the index."""

import argparse
import csv
import hashlib
import json
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from itertools import batched
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from dendro.analysis import analyze_sample
from dendro.crossdating.audit import _block_controls
from dendro.crossdating.coeval import pool_coeval
from dendro.crossdating.matcher import POLICY_VERSION, CrossdateMatcher
from dendro.reference.chronology_index import ChronologyIndex
from dendro.reference.metadata import excluded_rwl_channel, parse_noaa_template, reference_species
from dendro.reference.tucson_parser import parse_rwl_file

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "data/external_validation"
REFERENCE_DIR = ROOT / "data/reference"
# Each published study replays against its own frozen catalog. The live manifest
# in REFERENCE_DIR can gain metadata or sites without changing either study.
ORIGINAL_SNAPSHOT = STUDY / "reference-v1.json"
CORRECTED_SNAPSHOT = STUDY / "reference-v2.json"
DEFAULT_DIR = ROOT / "data/local_validation/external-v1"
ERA = (1500, 2050)
MIN_RINGS = 50
WINDOW = 30


@dataclass(frozen=True)
class Sample:
    study: str
    series: str
    species: str
    end: int
    widths: np.ndarray
    tree: str = ""

    @property
    def key(self) -> str:
        return f"{self.study}/{self.series}"

    @property
    def cohort(self) -> str:
        if self.study.startswith("HF"):
            return "living"
        return "historic_oak" if self.study in {"NJ008", "NJ009"} else "other_noaa"


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def asset(item: dict, cache: Path, fetch: bool) -> Path:
    """Only cache files whose bytes match the study's original catalog."""
    path = cache / Path(item["url"]).name
    if path.is_file():
        if digest(path.read_bytes()) != item["sha256"]:
            raise ValueError(f"Checksum mismatch for {path}. Keep revised data in a new study.")
    elif fetch:
        response = requests.get(item["url"], timeout=60)
        response.raise_for_status()
        if digest(response.content) != item["sha256"]:
            raise ValueError(f"Archive changed at {item['url']}")
        cache.mkdir(parents=True, exist_ok=True)
        path.write_bytes(response.content)
    else:
        raise FileNotFoundError(f"Missing {path}. Run with --fetch to populate the cache.")
    return path


def load_reference(catalog: dict, *, corrected: bool = False) -> ChronologyIndex:
    index = ChronologyIndex()
    lock = json.loads((STUDY / "corrections-v2.json").read_bytes()) if corrected else catalog
    index.load_manifest(CORRECTED_SNAPSHOT if corrected else ORIGINAL_SNAPSHOT, frozen=True)
    if index.fingerprint != lock["reference_fingerprint"] or POLICY_VERSION != catalog["policy"]:
        raise ValueError("Reference snapshot or decision policy differs from the frozen baseline.")
    normalize = CrossdateMatcher._normalize_reference_family
    for study in catalog["studies"]:
        for entry in index.entries:
            if (
                study["id"] == entry.site_id
                or study["url"] == entry.provenance_url
                or normalize(study["site"]) == normalize(entry.site_name)
            ):
                raise ValueError(f"Source overlap with {entry.site_id}")
    return index


def noaa_samples(study: dict, rwl: Path, table: Path):
    """Cross-check every Tucson series against the archive's calendar-indexed mm table."""
    metadata = parse_noaa_template(table.read_text(encoding="latin1"), site_id=study["id"], source="sidecar")
    if channel := excluded_rwl_channel(digest(rwl.read_bytes()), metadata.parameter_keywords):
        raise ValueError(f"Expected whole-ring measurements for {rwl.name}, found {channel}")
    if (metadata.provenance_url, metadata.species, metadata.title_site) != (
        study["url"],
        study["taxon"],
        study["site"],
    ):
        raise ValueError(f"Metadata mismatch for {rwl.name}")
    matrix = pd.read_csv(table, sep="\t", comment="#", encoding="latin1", index_col="age_CE")
    matrix.columns = matrix.columns.str.removesuffix("_raw")
    series = parse_rwl_file(rwl).series
    if set(matrix.columns) != set(series) or not matrix.columns.is_unique or not matrix.index.is_unique:
        raise ValueError(f"Inconsistent NOAA series identifiers in {rwl.name}")
    for key, raw in series.items():
        column = matrix[key]
        years = column.first_valid_index(), column.last_valid_index()
        if years != (raw.start_year, raw.end_year):
            raise ValueError(f"Calendar mismatch for {rwl.name}/{key}")
        # The template sometimes uses 0 for the Tucson missing-value sentinel.
        widths = column.loc[raw.start_year : raw.end_year].fillna(0).to_numpy(dtype=float)
        native = np.nan_to_num(raw.values)
        if len(widths) != raw.length or not any(
            np.allclose(widths * scale, native, rtol=0, atol=1e-6) for scale in (100, 1000)
        ):
            raise ValueError(f"Width mismatch for {rwl.name}/{key}")
        yield Sample(study["id"], key, study["taxon"], raw.end_year, widths)


def living_samples(study: dict, trees: Path, cores: Path, rings: Path, excluded: Counter):
    """Match total-width series to a unique field tree and a unique core record."""
    inventory = pd.read_csv(trees, encoding="latin1", keep_default_na=False)
    inventory.columns = inventory.columns.str.lower().str.replace("tree.number", "tree", regex=False)
    inventory = inventory.set_index(["site", "tree"])
    if not inventory.index.is_unique:
        raise ValueError(f"Duplicate field tree IDs in {trees.name}")
    notes = pd.read_csv(cores, encoding="latin1")
    notes.index = notes.site + notes.tree.astype(str).str.zfill(3) + notes.core
    measurements = pd.read_csv(rings, encoding="latin1")
    # HF410 also contains an unlabelled copy of hemlock data. Never concatenate it.
    total = measurements[(measurements.type == "rwl") & measurements.species.notna()]
    for code, group in total.groupby("core"):
        key = f"{study['id']}/{code}"
        if code not in notes.index or not isinstance(row := notes.loc[code], pd.Series):
            excluded["missing_or_ambiguous_core"] += 1
            continue
        group = group.sort_values("year")
        if not group.species.eq(row.species).all() or not np.all(np.diff(group.year) == 1):
            excluded["conflicting_species_or_years"] += 1
            continue
        start, end = int(group.year.iloc[0]), int(group.year.iloc[-1])
        if (start, end) != (row.meas_inner, row.meas_outer):
            excluded["measured_span_disagrees"] += 1
            continue
        if (row.site, row.tree) not in inventory.index:
            excluded["absent_from_tree_inventory"] += 1
            continue
        tree = inventory.loc[(row.site, row.tree), :]
        if tree.status != "Li" or tree.species != row.species:
            excluded["nonliving_or_unconfirmed_species"] += 1
            continue
        if not tree.date[:4].isdigit() or int(tree.date[:4]) - end not in (0, 1):
            excluded["outside_collection_year_or_previous_year"] += 1
            continue
        widths = group.rw.to_numpy(dtype=float)
        if not np.isfinite(widths).all():
            raise ValueError(f"Missing widths in {key}")
        yield Sample(study["id"], code, row.species, end, widths, f"{row.site}-{row.tree}")


def signatures(widths: np.ndarray) -> set[bytes]:
    """Find shared runs, even with different outer years, lengths, units or directions."""
    if len(widths) < WINDOW:
        return set()
    scaled = np.rint(np.nan_to_num(widths) * 1000).astype(np.int64)
    runs = np.lib.stride_tricks.sliding_window_view(scaled, WINDOW)
    runs = runs[((runs > 0).sum(axis=1) >= 25) & (np.ptp(runs, axis=1) > 0)]
    runs //= np.gcd.reduce(runs, axis=1, keepdims=True)
    return {min(row.tobytes(), row[::-1].tobytes()) for row in runs.astype("<i4")}


def screen_history(samples: list[Sample]) -> dict:
    """Screen archived raw inputs once. The replay binds the result to all input hashes."""
    hashes = json.loads(ORIGINAL_SNAPSHOT.read_bytes())["source_fingerprints"]
    old_files = []
    for rel, expected in hashes.items():
        path = REFERENCE_DIR / rel
        if digest(path.read_bytes()) != expected:
            raise ValueError(f"Reference bytes changed for {rel}")
        old_files.append(path)
    old_files.extend(sorted((ROOT / "data/walpole_open_sources/noaa").glob("*.rwl")))
    candidate_runs = set().union(*(signatures(sample.widths) for sample in samples))
    shared = set()
    count = 0
    for path in old_files:
        for series in parse_rwl_file(path).series.values():
            shared.update(candidate_runs.intersection(signatures(series.values)))
            count += 1
    collisions = [s.key for s in samples if shared.intersection(signatures(s.widths))]
    return {"reference_files": len(old_files), "series_including_repeats": count, "collisions": collisions}


def prepare(catalog: dict, cache: Path, fetch: bool, *, history: dict | None = None):
    excluded = Counter()
    eligible = []
    for study in catalog["studies"]:
        files = [asset(item, cache, fetch) for item in study["files"]]
        if study["id"].startswith("HF"):
            records = living_samples(study, *files, excluded)
        else:
            records = noaa_samples(study, *files)
        for sample in records:
            x = sample.widths
            if np.any(x < 0) or not np.isfinite(x).all():
                raise ValueError(f"Invalid widths for {sample.key}")
            if np.count_nonzero(x) < MIN_RINGS:
                excluded["short"] += 1
            elif not x[0] or not x[-1]:
                excluded["missing_endpoint"] += 1
            elif not ERA[0] <= sample.end <= ERA[1]:
                excluded["outside_era"] += 1
            else:
                eligible.append(sample)
    if history is None:
        history = screen_history(eligible)

    selected, seen, trees, duplicate_ids = [], set(), set(), []
    # Keep a single core per tree. Earlier NOAA collection numbers take priority
    # when the same run occurs in more than one submission.
    for sample in sorted(eligible, key=lambda s: (s.study, digest(s.key.encode()))):
        if sample.key in history["collisions"]:
            excluded["prior_data_overlap"] += 1
            continue
        tree = (sample.study, sample.tree)
        if sample.tree and tree in trees:
            excluded["other_core_of_tree"] += 1
            continue
        runs = signatures(sample.widths)
        if seen.intersection(runs):
            duplicate_ids.append(sample.key)
            excluded["shared_run_in_study"] += 1
            continue
        seen.update(runs)
        trees.add(tree)
        selected.append(sample)
    if not selected:
        raise ValueError("No samples passed the external checks")
    lock = {
        "catalog_sha256": digest(json.dumps(catalog, sort_keys=True).encode()),
        "selection_sha256": selection_digest(selected),
        "history": history,
        "excluded": dict(sorted(excluded.items())),
        "duplicate_ids": sorted(duplicate_ids),
        "selected": len(selected),
        "by_study": dict(Counter(s.study for s in selected)),
    }
    return selected, lock


def selection_digest(samples: list[Sample]) -> str:
    identities = [
        (s.key, s.species, s.tree, s.end, digest(s.widths.astype("<f8").tobytes())) for s in samples
    ]
    return digest(json.dumps(identities).encode())


def harmonize_species(samples: list[Sample]) -> list[Sample]:
    """Translate only after checking the source labels, IDs, years and widths."""
    return [replace(s, species=reference_species(s.species, collection=s.study)) for s in samples]


def predict(matcher, widths, species=None, *, orientation="auto") -> dict:
    """The analysis receives no specimen ID, study, location, calendar labels or bark claim."""
    report = analyze_sample(
        matcher,
        widths,
        sample_name="unknown",
        species_filter=[species] if species else None,
        era_start=ERA[0],
        era_end=ERA[1],
        orientation=orientation,
        has_bark_edge=False,
        top_n=10,
        min_overlap=30,
    )
    best = report.best_candidate
    return {
        "year": best.outer_ring_year if best else None,
        "status": report.status,
        "reference": best.reference_id if best else None,
    }


_worker_matcher: CrossdateMatcher
_worker_catalog: dict


def _init_worker(catalog: dict, fingerprint: str) -> None:
    """Require each worker to use the same verified snapshot as its parent."""
    global _worker_catalog, _worker_matcher
    index = load_reference(catalog, corrected=fingerprint != catalog["reference_fingerprint"])
    if index.fingerprint != fingerprint:
        raise ValueError("Worker snapshot differs from the parent index.")
    _worker_catalog = catalog
    _worker_matcher = CrossdateMatcher(index=index)


def score_batch(batch: tuple[Sample, ...], catalog: dict, matcher: CrossdateMatcher) -> list[dict]:
    index = matcher.index
    omitted = {
        study["id"]: tuple(catalog["shared_publications"].get(study.get("doi"), []))
        for study in catalog["studies"]
    }
    reduced = {}
    rows = []
    for sample in batch:
        ids = omitted[sample.study]
        if ids and ids not in reduced:
            reduced[ids] = CrossdateMatcher(index=index.subset_excluding(site_ids=ids))
        known = predict(matcher, sample.widths, sample.species)
        blind = predict(matcher, sample.widths)
        strict = predict(reduced[ids], sample.widths, sample.species) if ids else known
        seed = int(digest(("421:" + sample.key).encode())[:16], 16)
        control = next(_block_controls(sample.widths, block_size=5, trials=1, seed=seed))
        shuffled = predict(matcher, control, sample.species)
        rows.append(
            {
                "study": sample.study,
                "series": sample.series,
                "tree": sample.tree,
                "cohort": sample.cohort,
                "species": sample.species,
                "length": len(sample.widths),
                "expected": sample.end,
                "taxon_represented": any(e.species == sample.species for e in index.entries),
                "omitted": len(ids),
                **{
                    f"{mode}_{key}": value
                    for mode, result in (
                        ("known", known),
                        ("blind", blind),
                        ("strict", strict),
                        ("shuffle", shuffled),
                    )
                    for key, value in result.items()
                },
            }
        )
    return rows


def triples(samples: list[Sample], length: int):
    """Make disjoint triples at each length in the frozen selection order."""
    groups = defaultdict(list)
    for sample in samples:
        if len(sample.widths) >= length and np.all(sample.widths[-length:] > 0):
            groups[sample.study, sample.species, sample.end].append(sample)
    for group in groups.values():
        for start in range(0, len(group) - 2, 3):
            yield group[start : start + 3]


def score_triple(matcher: CrossdateMatcher, length: int, triple: list[Sample]) -> dict:
    first = triple[0]
    series = [s.widths[-length:] for s in triple]
    outcomes = [
        predict(matcher, x, first.species, orientation="oldest_to_newest")
        for x in [*series, pool_coeval(series)]
    ]
    years = [result["year"] for result in outcomes[:3]]
    votes = Counter(y for y in years if y is not None)
    return {
        "study": first.study,
        "cohort": first.cohort,
        "species": first.species,
        "length": length,
        "expected": first.end,
        **{f"id_{key}": s.series for key, s in zip("abc", triple, strict=True)},
        **{f"{key}_year": y for key, y in zip("abc", years, strict=True)},
        "vote_year": votes.most_common(1)[0][0] if votes else None,
        "pooled_year": outcomes[3]["year"],
        "pooled_status": outcomes[3]["status"],
    }


def _score_samples(batch: tuple[Sample, ...]) -> list[dict]:
    return score_batch(batch, _worker_catalog, _worker_matcher)


def _score_replicates(job: tuple[int, list[Sample]]) -> dict:
    return score_triple(_worker_matcher, *job)


def score_study(
    samples: list[Sample], catalog: dict, index: ChronologyIndex, workers: int
) -> tuple[list[dict], list[dict]]:
    # Form triples *before* partitioning. Worker boundaries must never determine
    # the members, vote tie-breaks or order of the published comparisons.
    jobs = [(length, triple) for length in (50, 100, 150) for triple in triples(samples, length)]
    if workers == 1:
        matcher = CrossdateMatcher(index=index)
        rows = score_batch(tuple(samples), catalog, matcher)
        pooled = [score_triple(matcher, *job) for job in jobs]
    else:
        with ProcessPoolExecutor(
            max_workers=workers,
            initializer=_init_worker,
            initargs=(catalog, index.fingerprint),
        ) as executor:
            # Small batches share the work even when unrestricted searches cost
            # much more than known-taxon ones. Both maps preserve input order.
            batches = executor.map(_score_samples, batched(samples, 8))
            replicates = executor.map(_score_replicates, jobs, chunksize=8)
            rows = [row for batch in batches for row in batch]
            pooled = list(replicates)
    rows.sort(key=lambda r: (r["study"], r["series"]))
    return rows, pooled


def metrics(rows: list[dict], mode: str) -> dict:
    """Use all cases as denominator, including those without a candidate."""
    errors = [row[f"{mode}_year"] - row["expected"] for row in rows if row[f"{mode}_year"] is not None]
    result = {
        "cases": len(rows),
        "candidates": len(errors),
        "exact": errors.count(0),
        "within_two": sum(abs(e) <= 2 for e in errors),
        "off_by_50_or_more": sum(abs(e) >= 50 for e in errors),
    }
    if rows and f"{mode}_status" in rows[0]:
        recommended = [r for r in rows if r[f"{mode}_status"] == "recommended"]
        result.update(
            recommended=len(recommended),
            recommended_exact=sum(r[f"{mode}_year"] == r["expected"] for r in recommended),
        )
    return result


def summarize(rows: list[dict], pooled: list[dict]) -> dict:
    def score(group):
        return {
            **{mode: metrics(group, mode) for mode in ("known", "blind", "strict")},
            "shuffle_recommendations": sum(r["shuffle_status"] == "recommended" for r in group),
        }

    def by(key):
        return {
            str(value): score([r for r in rows if r[key] == value])
            for value in sorted({r[key] for r in rows})
        }

    def compare(group):
        return {mode: metrics(group, mode) for mode in ("a", "vote", "pooled")}

    return {
        "all": score(rows),
        "no_identified_publication_overlap": score([r for r in rows if not r["omitted"]]),
        "shared_publication": score([r for r in rows if r["omitted"]]),
        "by_cohort": by("cohort"),
        "by_species": by("species"),
        "by_study": by("study"),
        "by_taxon_represented": by("taxon_represented"),
        "by_length": {
            label: score([r for r in rows if lo <= r["length"] < hi])
            for label, lo, hi in [("50-99", 50, 100), ("100-149", 100, 150), ("150+", 150, np.inf)]
        },
        "replicates": {
            "all": compare(pooled),
            "living": compare([r for r in pooled if r["cohort"] == "living"]),
            **{str(n): compare([r for r in pooled if r["length"] == n]) for n in (50, 100, 150)},
        },
    }


def export_samples(samples: list[Sample], directory: Path) -> None:
    """Write ordinary Dendro CSVs. Keep every date, site and taxon out of the input files."""
    target = directory / "samples"
    target.mkdir(exist_ok=True)
    rows = []
    for sample in sorted(samples, key=lambda s: digest(s.key.encode())):
        name = f"sample-{digest(sample.key.encode())[:16]}.csv"
        with (target / name).open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(["ring_index", "width_mm"])
            writer.writerows(enumerate(sample.widths, 1))
        rows.append(
            {
                "file": name,
                "study": sample.study,
                "series": sample.series,
                "tree": sample.tree,
                "cohort": sample.cohort,
                "species": sample.species,
                "rings": len(sample.widths),
                "outer_ring_year": sample.end,
            }
        )
    key = directory / "answer-key.csv"
    pd.DataFrame(rows).to_csv(key, index=False)
    with zipfile.ZipFile(directory / "external-samples.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for row in rows:
            archive.write(target / row["file"], "samples/" + row["file"])
        archive.write(key, key.name)
        for doc in ("README.md", "collections.json", "selection.json", "corrections-v2.json"):
            archive.write(STUDY / doc, doc)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--study", choices=("v1", "width-only", "v2"), default="v1",
        help="Original replay, corrected bank alone, or corrected bank and taxon codes.",
    )
    parser.add_argument("--directory", type=Path, help="Isolated cache and results directory")
    parser.add_argument("--inputs", type=Path, help="Reuse an existing directory of pinned input files")
    parser.add_argument("--fetch", action="store_true", help="Fetch missing files from the pinned catalog")
    parser.add_argument(
        "--screen-history", action="store_true", help="Recheck overlap with all local RWL files"
    )
    parser.add_argument(
        "--verify-only", action="store_true", help="Check the locked selection without scoring"
    )
    parser.add_argument(
        "--export-samples", action="store_true", help="Export anonymous width CSVs and a separate answer key"
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Processes for both individual and replicate searches (1 to 16, default 1).",
    )
    args = parser.parse_args()
    if not 1 <= args.workers <= 16:
        parser.error("Choose 1 to 16 worker processes.")
    if args.directory is None:
        args.directory = DEFAULT_DIR.with_name(f"external-{args.study}")
    inputs = args.inputs or args.directory / "inputs"
    if any(path.resolve().is_relative_to(REFERENCE_DIR.resolve()) for path in (args.directory, inputs)):
        parser.error("Keep evaluation inputs outside the reference bank.")
    catalog = json.loads((STUDY / "collections.json").read_bytes())
    index = load_reference(catalog, corrected=args.study != "v1")
    lock = json.loads((STUDY / "selection.json").read_bytes())
    samples, actual = prepare(
        catalog,
        inputs,
        args.fetch,
        history=None if args.screen_history else lock["history"],
    )
    if actual != lock:
        raise ValueError("External cohort differs from the frozen study. Check inputs and parser versions.")
    extra = {} if args.study == "v1" else {"study": args.study}
    if args.study == "v2":
        samples = harmonize_species(samples)
        extra["effective_selection_sha256"] = selection_digest(samples)
        corrections = json.loads((STUDY / "corrections-v2.json").read_bytes())
        if extra["effective_selection_sha256"] != corrections["effective_selection_sha256"]:
            raise ValueError("Translated taxon codes differ from the v2 lock.")
    args.directory.mkdir(parents=True, exist_ok=True)
    print(f"Verified {len(samples)} samples across {len(lock['by_study'])} collections.", flush=True)
    if args.export_samples:
        export_samples(samples, args.directory)
    if args.verify_only:
        return
    rows, pooled = score_study(samples, catalog, index, args.workers)
    summary = {
        "policy": POLICY_VERSION,
        "reference_fingerprint": index.fingerprint,
        "selection_sha256": lock["selection_sha256"],
        **extra,
        **summarize(rows, pooled),
    }
    for name, records in [("predictions", rows), ("replicates", pooled)]:
        pd.DataFrame(records, dtype=object).to_csv(args.directory / f"{name}.csv", index=False)
    (args.directory / "results.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(json.dumps(summary["all"], indent=2))


if __name__ == "__main__":
    main()
