"""Build the reference bank of the network engine from public archive files.

  fetch   download the files listed in data/network/catalog.json and check them
  audit   compare every site and series with all others and record dating problems
  build   apply data/network/corrections.json and write the bank

The archive files stay outside version control. The catalog holds their URLs and
SHA-256 values, so the bank can be rebuilt byte for byte. Until the blind test is
published, audit and build need --held-out and do not open the sealed files.
"""

import argparse
import hashlib
import json
import re
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import requests
from validate_external import harmonize_species, living_samples, signatures

from dendro.dating import NetworkModel, ReferenceBank, ReferenceSite, check_site
from dendro.dating.bank import FIRST_YEAR, reduce_series
from dendro.reference.metadata import (
    decode_text,
    excluded_rwl_channel,
    parse_embedded_metadata,
    parse_noaa_template,
)
from dendro.reference.tucson_parser import TucsonFormatError, parse_rwl_file

ROOT = Path(__file__).resolve().parents[1]
NETWORK = ROOT / "data/network"
FILES = NETWORK / "files"
BANK = ROOT / "src/dendro/dating/data/northeast.npz"
BLIND_LOG = ROOT / "docs/validation/network-1/sealed-log.jsonl"
MIN_SERIES = 3
MIN_RINGS = 20
YEARS = (900, 2025)
# A series needs at least this log likelihood ratio at its stated date.
SUPPORT = 1.0


def read(name: str) -> dict:
    return json.loads((NETWORK / name).read_text(encoding="utf-8"))


def write(name: str, value: dict) -> None:
    (NETWORK / name).write_text(json.dumps(value, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def table_url(url: str) -> str:
    return f"{url.removesuffix('.rwl')}-rwl-noaa.txt"


def downloads(catalog: dict):
    for site in catalog["sites"]:
        yield site["url"], site["sha256"]
        yield table_url(site["url"]), site["table_sha256"]
    for study in catalog["harvard_forest"]:
        for item in study["files"]:
            yield item["url"], item["sha256"]


def fetch(items) -> None:
    """Download what is missing. Never replace a file or keep one that differs from the catalog."""
    FILES.mkdir(parents=True, exist_ok=True)

    def one(item):
        url, expected = item
        path = FILES / url.rsplit("/", 1)[-1]
        if path.exists():
            content = path.read_bytes()
        else:
            response = requests.get(url, headers={"User-Agent": "dendro-client"}, timeout=60)
            response.raise_for_status()
            content = response.content
        if hashlib.sha256(content).hexdigest() != expected:
            return f"{url} differs from the catalog"
        if not path.exists():
            path.write_bytes(content)
        return None

    with ThreadPoolExecutor(6) as pool:
        problems = [problem for problem in pool.map(one, items) if problem]
    if problems:
        raise SystemExit("\n".join(problems))


def checked(url: str, expected: str) -> Path:
    path = FILES / url.rsplit("/", 1)[-1]
    if not path.exists():
        raise SystemExit(f"{path} is missing. Run this script with fetch first.")
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise SystemExit(f"{path} differs from the catalog.")
    return path


def load_noaa(entry: dict) -> tuple[dict, dict, str, list[str]]:
    """Read one archive file.

    Returns the site, its series, the reason if it cannot be used, and a note on
    each series that was left out or that the reader doubts.
    """
    template = decode_text(checked(table_url(entry["url"]), entry["table_sha256"]).read_bytes())
    path = checked(entry["url"], entry["sha256"])
    # The template and the file header together show wrong species codes and hidden channels.
    metadata = parse_noaa_template(template, site_id=entry["id"], source="sidecar")
    metadata = metadata.merge(parse_embedded_metadata(path))
    variables = re.findall(r"^##[^\t\n]*\t([^,\n]*)", template, re.MULTILINE)
    measured = {name.strip() for name in variables if not name.startswith("age")}
    if measured != {"total ring width"}:
        return entry, {}, f"measures {', '.join(sorted(measured)) or 'nothing known'}", []
    if channel := excluded_rwl_channel(entry["sha256"], metadata.parameter_keywords):
        return entry, {}, f"measures {channel}", []
    if not metadata.has_calendar_years:
        return entry, {}, f"its years are {metadata.time_unit}", []
    try:
        parsed = parse_rwl_file(path, strict=False)
    except TucsonFormatError as problem:
        return entry, {}, f"cannot be read: {problem.reason}", []
    series, notes = {}, [f"{entry['id']} {warning}" for warning in parsed.warnings]
    for name, item in parsed.series.items():
        widths = np.asarray(item.values, dtype=float)
        last = item.start_year + len(widths) - 1
        if len(widths) < MIN_RINGS:
            notes.append(f"{entry['id']} {name} is left out: {len(widths)} rings")
        elif item.start_year < YEARS[0] or last > YEARS[1]:
            notes.append(f"{entry['id']} {name} is left out: its years are {item.start_year} to {last}")
        elif (widths < 0).any():
            notes.append(f"{entry['id']} {name} is left out: a width is negative")
        else:
            series[name] = (item.start_year, widths)
    return {**entry, "species": metadata.species or entry["species"]}, series, "", notes


def load_forest(study: dict) -> list[tuple[dict, dict, str, list[str]]]:
    """Read one Harvard Forest data set. Every species becomes a site of its own."""
    files = [checked(item["url"], item["sha256"]) for item in study["files"]]
    sites: dict[str, dict] = {}
    for sample in harmonize_species(list(living_samples(study, *files, Counter()))):
        if len(sample.widths) >= MIN_RINGS:
            first = sample.end - len(sample.widths) + 1
            sites.setdefault(sample.species, {})[sample.series] = (first, sample.widths)
    shared = {key: study[key] for key in ("name", "latitude", "longitude", "investigators", "url")}
    return [
        (
            {**shared, "id": f"{study['id']}-{species}", "species": species, "elevation_m": None},
            series,
            "",
            [],
        )
        for species, series in sorted(sites.items())
    ]


def cut(first: int, widths: np.ndarray, before: int) -> tuple[int, np.ndarray]:
    """Leave out the rings before a calendar year."""
    drop = max(0, before - first)
    return first + drop, widths[drop:]


def choose(catalog: dict, *, held_out: bool) -> tuple[list[dict], list[dict]]:
    """NOAA files and Harvard Forest studies to read, with or without the test collections."""
    entries, forest = catalog["sites"], catalog["harvard_forest"]
    if held_out:
        external = json.loads(
            (ROOT / "data/external_validation/collections.json").read_text(encoding="utf-8")
        )
        closed = {code.upper() for code in read("sealed.json")}
        closed |= {study["id"] for study in external["studies"]}
        entries = [entry for entry in entries if entry["id"] not in closed]
        forest = [study for study in forest if study["id"] not in closed]
    return entries, forest


def load_sites(
    entries, forest, corrections: dict, *, jobs: int, seen: dict | None = None, least: int = MIN_SERIES
):
    """Read sites, apply the corrections and drop series that occur twice.

    ``seen`` holds the 30-year runs of earlier series. Pass it on to compare a
    later group of sites with an earlier one. The notes name every site and series
    that was left out.
    """
    if jobs > 1:
        with ProcessPoolExecutor(jobs) as pool:
            loaded = list(pool.map(load_noaa, entries, chunksize=8))
    else:
        loaded = [load_noaa(entry) for entry in entries]
    loaded += [site for study in forest for site in load_forest(study)]
    left_out = {item["site"]: item["reason"] for item in corrections["excluded_sites"]}
    shifts = {(item["site"], item.get("series")): item["years"] for item in corrections["shifts"]}
    cuts = {item["site"]: item["before"] for item in corrections["cuts"]}
    excluded = {(item["site"], item["series"]) for item in corrections["excluded_series"]}
    seen = {} if seen is None else seen
    sites, notes = [], []
    for entry, series, problem, remarks in loaded:
        site = entry["id"]
        notes += remarks
        problem = problem or left_out.get(site, "")
        kept = {}
        for name, (first, widths) in ({} if problem else series).items():
            if (site, name) in excluded:
                continue
            first, widths = cut(first, widths, cuts.get(site, first))
            if len(widths) < MIN_RINGS:
                continue
            runs = signatures(widths)
            copy = next((seen[run] for run in runs if run in seen), None)
            if copy is not None and copy != (site, name):
                notes.append(f"{site} {name} repeats {copy[0]} {copy[1]}")
                continue
            seen.update(dict.fromkeys(runs, (site, name)))
            kept[name] = (first + shifts.get((site, name), shifts.get((site, None), 0)), widths)
        if problem or len(kept) < least:
            notes.append(f"{site} is left out: {problem or f'{len(kept)} usable series'}")
        else:
            sites.append((entry, kept))
    return sites, notes


def reduce_site(site):
    entry, series = site
    index, depth, coherence, count = reduce_series(series.values())
    years = np.flatnonzero(depth) + FIRST_YEAR
    return entry, index, depth, coherence, int(years[0]), int(years[-1]), count


def make_bank(sites, *, version: str, unconfirmed: set[str], jobs: int) -> ReferenceBank:
    with ProcessPoolExecutor(jobs) as pool:
        rows = list(pool.map(reduce_site, sites, chunksize=8))
    described = [
        ReferenceSite(
            entry["id"],
            entry["name"],
            entry["species"],
            entry["latitude"],
            entry["longitude"],
            first,
            last,
            count,
            entry["elevation_m"],
            entry["url"],
            entry["investigators"],
            entry["id"] not in unconfirmed,
        )
        for entry, _, _, _, first, last, count in rows
    ]
    index, depth, coherence = (np.array([row[column] for row in rows]) for column in (1, 2, 3))
    return ReferenceBank(described, index, depth, coherence, version=version)


def _audit_worker(bank: ReferenceBank) -> None:
    global _bank
    _bank = bank


def audit_site(site):
    entry, series = site
    place = entry["latitude"], entry["longitude"]
    model = NetworkModel(_bank, ~_bank.related(entry["name"], *place))
    try:
        return entry["id"], *check_site(model, entry["species"], *place, series)
    except ValueError:
        return entry["id"], None, [], []


def describe(check) -> dict:
    return {
        "shift": check.shift,
        "probability": round(check.probability, 4),
        "best": round(check.evidence, 1),
        "stated": round(check.stated, 1),
    }


def audit(sites, bank: ReferenceBank, corrections: dict, jobs: int) -> dict:
    """List problems that remain after the known corrections."""
    with ProcessPoolExecutor(jobs, initializer=_audit_worker, initargs=(bank,)) as pool:
        results = list(pool.map(audit_site, sites, chunksize=2))
    report = {
        "misdated_sites": [],
        "misdated_segments": [],
        "contradicted_sites": [],
        "unconfirmed_sites": [],
        "series": [],
    }
    for site, whole, segments, checks in results:
        if whole is None:
            report["unconfirmed_sites"].append({"site": site, "reason": "too short to check"})
            continue
        if whole.verdict == "misdated":
            report["misdated_sites"].append({"site": site, **describe(whole)})
        elif whole.verdict == "unconfirmed":
            kind = "contradicted_sites" if whole.stated < 0 else "unconfirmed_sites"
            report[kind].append({"site": site, **describe(whole)})
        for part in segments:
            if part.verdict == "misdated" and whole.verdict != "misdated":
                years = [part.first_year, part.last_year]
                report["misdated_segments"].append({"site": site, "years": years, **describe(part)})
        for check in checks:
            if check.verdict == "misdated" or check.stated < SUPPORT:
                reason = "fits another date" if check.verdict == "misdated" else "no support at its date"
                report["series"].append(
                    {"site": site, "series": check.name, "reason": reason, **describe(check)}
                )
    return report


def published() -> bool:
    """Whether the blind test is over, so that the sealed files may be opened."""
    return BLIND_LOG.exists() and '"finished"' in BLIND_LOG.read_text(encoding="utf-8")


def check_held_out(bank: ReferenceBank) -> None:
    """Stop if a bank for a test holds a test site."""
    closed = {code.upper() for code in read("sealed.json")}
    external = json.loads((ROOT / "data/external_validation/collections.json").read_text(encoding="utf-8"))
    studies = {study["id"] for study in external["studies"]}
    wrong = [
        site.site_id
        for site in bank.sites
        if site.site_id in closed | studies or site.site_id.rsplit("-", 1)[0] in studies
    ]
    if wrong:
        raise SystemExit(f"The bank holds test sites: {', '.join(wrong)}. Build it with --held-out.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("command", choices=("fetch", "audit", "build"))
    parser.add_argument(
        "--held-out", action="store_true", help="leave out the sealed and the external test collections"
    )
    parser.add_argument("--output", type=Path, default=BANK, help="where build writes the bank")
    parser.add_argument("--version", default="northeast-1", help="name of the bank")
    parser.add_argument("--record", action="store_true", help="add the findings of audit to corrections.json")
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    catalog = read("catalog.json")
    if args.command == "fetch":
        fetch([*downloads(catalog), *downloads({**read("elsewhere.json"), "harvard_forest": []})])
        return
    if not (args.held_out or published()):
        raise SystemExit(
            "The blind test is not published yet. Use --held-out to leave the sealed files closed."
        )
    corrections = read("corrections.json")
    sites, notes = load_sites(*choose(catalog, held_out=args.held_out), corrections, jobs=args.jobs)
    unconfirmed = {item["site"] for item in corrections["unconfirmed_sites"]}
    bank = make_bank(sites, version=args.version, unconfirmed=unconfirmed, jobs=args.jobs)
    print(
        f"{len(bank)} sites, {sum(site.series for site in bank.sites)} series, fingerprint {bank.fingerprint}"
    )
    if args.held_out:
        check_held_out(bank)
    if args.command == "build":
        args.output.parent.mkdir(parents=True, exist_ok=True)
        bank.save(args.output)
        print(*notes, sep="\n")
        return
    report = audit(sites, bank, corrections, args.jobs)
    print(json.dumps(report, indent=1))
    if args.record:
        reason = "The site does not follow the network at its stated dates."
        corrections["excluded_sites"] += [
            {"site": item.pop("site"), "reason": reason, **item} for item in report["contradicted_sites"]
        ]
        corrections["excluded_sites"].sort(key=lambda item: item["site"])
        corrections["excluded_series"] += report["series"]
        corrections["excluded_series"].sort(key=lambda item: (item["site"], item["series"]))
        corrections["unconfirmed_sites"] = report["unconfirmed_sites"]
        write("corrections.json", corrections)


if __name__ == "__main__":
    main()
