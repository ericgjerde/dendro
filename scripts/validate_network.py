"""Measure how often the network engine is right.

  external   the 1,634 measurements of data/external_validation
  windows    random windows of the open archive series
  stress     external measurements with a wrong or incomplete description
  buildings  simulated groups of timbers from the open sites
  freeze     record the engine, the bank and the rules in data/network/protocol.json
  sealed     score the sealed sites with the frozen protocol, once

Every sample is dated without the references of its own site, of sites with the
same name, of sites within 15 km and of sites that hold some of the same trees.
The dates in the archive count as true.
data/network/README.md describes the rules.
"""

import argparse
import hashlib
import json
import math
import re
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field, replace
from datetime import date
from itertools import batched
from pathlib import Path

import numpy as np
import pandas as pd
from build_network_bank import ROOT, choose, load_sites, read, write
from scipy.stats import beta
from validate_external import DEFAULT_DIR, STUDY, harmonize_species, prepare

from dendro.dating import NetworkModel, ReferenceBank, Timber, check_site, date_building, date_series
from dendro.dating.bank import distance_km
from dendro.dating.model import Prediction, wood_group

HELD_OUT = ROOT / "data/local_validation/network-1/heldout.npz"
RESULTS = ROOT / "docs/validation/network-1"
SEED = 20261225
WINDOWS = (50, 65, 80, 100, 130, 170, 240)
# How the same rings can reach the engine, and what the user would say about the count.
VERSIONS = {
    "archive": "verified",  # absent rings stand in their places
    "counted": "reviewed",  # nobody noticed the absent rings
    "miscounted": "reviewed",  # one ring in 170 was also overlooked or read as two
}
FROZEN = (
    "src/dendro/crossdating/detrend.py",
    "src/dendro/reference/metadata.py",
    "src/dendro/reference/tucson_parser.py",
    "scripts/build_network_bank.py",
    "scripts/validate_external.py",
    "scripts/validate_network.py",
    "data/network/catalog.json",
    "data/network/corrections.json",
    "data/network/sealed.json",
)


@dataclass(frozen=True)
class Site:
    id: str
    name: str
    species: str
    latitude: float
    longitude: float
    series: dict[str, tuple[int, np.ndarray]]  # first year and widths
    same_trees: frozenset[str] = frozenset()  # sites that hold some of its trees

    @property
    def place(self) -> tuple[float, float]:
        return self.latitude, self.longitude

    def references(self, bank: ReferenceBank) -> np.ndarray:
        """The sites of the bank that may date a sample of this site."""
        shared = np.array([site.site_id in self.same_trees for site in bank.sites])
        return ~(shared | bank.related(self.name, *self.place))


@dataclass(frozen=True)
class Case:
    """One question to the engine. A control has no true year, so every claim is wrong."""

    kind: str
    series: str
    widths: np.ndarray
    true_year: int | None
    options: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Scenario:
    timbers: int = 6
    spread: int = 30  # years between the first and the last felling
    version: str = "archive"
    stranger: bool = False  # one more timber from a site at least 300 km away
    remote: float = 0.0  # no references within this distance in km
    cores: int = 1  # how many timbers come from one tree


SCENARIOS = {
    "archive": Scenario(),
    "counted": Scenario(version="counted"),
    "miscounted": Scenario(version="miscounted"),
    "spread-150": Scenario(spread=150),
    "three-timbers": Scenario(timbers=3),
    "stranger": Scenario(timbers=5, stranger=True),
    "remote-700": Scenario(remote=700.0),
    "same-trees": Scenario(cores=2),
}


def generator(*key: str) -> np.random.Generator:
    """Random numbers that depend only on the sample, never on the order of the work."""
    return np.random.default_rng([SEED, *"/".join(key).encode()])


# Samples


def as_sites(loaded, notes=()) -> list[Site]:
    """Describe the sites. The notes of the loader name every series that repeats one of another site."""
    groups: dict[str, frozenset[str]] = {}
    for note in notes:
        if " repeats " in note:
            joined = frozenset()
            for part in note.split(" repeats "):
                code = part.split()[0]
                joined |= groups.get(code, frozenset([code]))
            groups.update(dict.fromkeys(joined, joined))
    keys = ("id", "name", "species", "latitude", "longitude")
    return [
        Site(*(entry[key] for key in keys), series, groups.get(entry["id"], frozenset()))
        for entry, series in loaded
    ]


def open_sites(jobs: int) -> list[Site]:
    """All open sites, with those that the audit keeps out of the bank.

    A test on audited samples only would look better than it is. Corrections that
    the audit recorded carry a "stated" value and do not apply here.
    """
    corrections = read("corrections.json")
    for key in ("excluded_sites", "excluded_series"):
        corrections[key] = [item for item in corrections[key] if "stated" not in item]
    return as_sites(*load_sites(*choose(read("catalog.json"), held_out=True), corrections, jobs=jobs))


def external_sites() -> list[Site]:
    """The frozen selection of the external study, with the places from the catalog."""
    collections, lock = (
        json.loads((STUDY / name).read_bytes()) for name in ("collections.json", "selection.json")
    )
    samples, selection = prepare(collections, DEFAULT_DIR / "inputs", False, history=lock["history"])
    if selection != lock:
        raise SystemExit("The external samples differ from their frozen selection.")
    catalog = read("catalog.json")
    places = {item["id"]: item for item in catalog["sites"] + catalog["harvard_forest"]}
    groups: dict[tuple[str, str], dict] = {}
    for sample in harmonize_species(samples):
        first = sample.end - len(sample.widths) + 1
        groups.setdefault((sample.study, sample.species), {})[sample.series] = (first, sample.widths)
    return as_sites(
        ({**places[study], "species": species}, series) for (study, species), series in groups.items()
    )


def sealed_sites(jobs: int) -> tuple[list[Site], list[str]]:
    """The sealed sites as published. Series that repeat an open series are left out."""
    catalog, seen = read("catalog.json"), {}
    load_sites(*choose(catalog, held_out=True), read("corrections.json"), jobs=jobs, seen=seen)
    closed = {code.upper() for code in read("sealed.json")}
    entries = [entry for entry in catalog["sites"] if entry["id"] in closed]
    nothing = dict.fromkeys(("shifts", "cuts", "excluded_series", "excluded_sites"), ())
    sites, notes = load_sites(entries, [], nothing, jobs=jobs, seen=seen)
    return as_sites(sites, notes), notes


def trimmed(first: int, widths: np.ndarray) -> tuple[np.ndarray, int]:
    """Cut both ends back to a measured ring. Returns the widths and the last year."""
    measured = np.flatnonzero(widths > 0)
    if not measured.size:
        return widths[:0], first
    return widths[measured[0] : measured[-1] + 1], first + int(measured[-1])


def observe(widths: np.ndarray, version: str, rng: np.random.Generator) -> np.ndarray:
    """What a measurement of these rings would contain."""
    if version == "archive":
        return widths
    rings = widths[widths != 0]
    if version == "counted":
        return rings
    out, position = [], 0
    while position < len(rings):
        ring, draw = rings[position], rng.random()
        inside = 0 < position < len(rings) - 1
        if inside and draw < 0.003:
            position += 1
            out.append(ring + rings[position])
        elif inside and draw < 0.006:
            share = rng.uniform(0.3, 0.7)
            out += [ring * share, ring * (1 - share)]
        else:
            out.append(ring)
        position += 1
    return np.array(out)


def versions(part: str, name: str, first: int, widths: np.ndarray, rng, chosen=VERSIONS) -> Iterator[Case]:
    widths, last = trimmed(first, widths)
    for version in chosen:
        options = {"ring_count": VERSIONS[version], "orientation": "auto"}
        yield Case(f"{part}, {version}", name, observe(widths, version, rng), last, options)


def external_cases(site: Site) -> Iterator[Case]:
    for name, (first, widths) in site.series.items():
        yield from versions("whole", name, first, widths, None, ("archive", "counted"))


def window_cases(site: Site) -> Iterator[Case]:
    rng, names = generator(site.id), sorted(site.series)
    for length in WINDOWS:
        name = names[rng.integers(len(names))]
        first, widths = site.series[name]
        if len(widths) >= length:
            start = int(rng.integers(len(widths) - length + 1))
            yield from versions("window", name, first + start, widths[start : start + length], rng)


def sealed_cases(site: Site) -> Iterator[Case]:
    """Every series whole, one window of 50 to 150 rings, and the reversed series as a control."""
    for name, (first, widths) in sorted(site.series.items()):
        rng = generator(site.id, name)
        yield from versions("whole", name, first, widths, None, ("archive", "counted"))
        length = int(rng.integers(50, 151))
        if len(widths) > length:
            start = int(rng.integers(len(widths) - length + 1))
            window = widths[start : start + length]
            yield from versions("window", name, first + start, window, None, ("archive", "counted"))
        backwards = trimmed(first, widths)[0][::-1]
        yield Case("control, reversed", name, backwards, None, {"ring_count": "verified"})


def stress_cases(site: Site) -> Iterator[Case]:
    """The errors a user can make in the description of a sample."""
    group = wood_group(site.species)
    codes, counts = np.unique(_bank.species, return_counts=True)
    common = [str(code) for code in codes[counts >= 5] if code != site.species]
    for name, (first, widths) in site.series.items():
        rng = generator(site.id, name)
        widths, last = trimmed(first, widths)
        turn, lat, lon = rng.uniform(0, 2 * np.pi), *site.place
        away = 200 / 111.2
        far = lat + away * np.sin(turn), lon + away * np.cos(turn) / np.cos(np.radians(lat))
        similar = str(rng.choice([code for code in common if wood_group(code) == group]))
        other = str(rng.choice([code for code in common if wood_group(code) != group]))
        for kind, options in {
            "right description": {},
            "direction not given": {"orientation": "auto"},
            "place 200 km off": {"location": far},
            "no place": {"location": None},
            "wood group only": {"species": group},
            "no species": {"species": None},
            "similar species": {"species": similar},
            "wrong wood group": {"species": other},
        }.items():
            yield Case(kind, name, widths, last, {"ring_count": "verified", **options})
        yield Case("absent rings denied", name, widths[widths != 0], last, {"ring_count": "verified"})
        yield Case("wrong direction", name, widths[::-1], None, {"ring_count": "verified"})


# Scoring


def _start(bank: ReferenceBank, sites: list[Site]) -> None:
    global _bank, _sites
    _bank, _sites = bank, sites


def score(job) -> list[dict]:
    site, cases = job
    model = NetworkModel(_bank, site.references(_bank))
    rows = []
    for case in cases(site):
        options = {"species": site.species, "location": site.place, **case.options}
        row = {"kind": case.kind, "site": site.id, "series": case.series, "species": site.species}
        row |= {"rings": len(case.widths), "true_year": case.true_year}
        try:
            result = date_series(case.widths, model=model, **options)
        except ValueError:
            rows.append({**row, "status": "refused"})
            continue
        low, high = result.year_range or (None, None)
        rows.append(
            {
                **row,
                "status": result.status,
                "year": result.outer_ring_year,
                "probability": round(result.probability, 4),
                "placement": round(result.placement_probability, 4),
                "range_first": low,
                "range_last": high,
            }
        )
    return rows


def run(sites: list[Site], cases, bank: ReferenceBank, jobs: int) -> pd.DataFrame:
    # Small portions keep all processes busy until the end.
    work = [
        (replace(site, series=dict(part)), cases)
        for site in sites
        for part in ([site.series.items()] if cases is window_cases else batched(site.series.items(), 8))
    ]
    with ProcessPoolExecutor(jobs, initializer=_start, initargs=(bank, [])) as pool:
        rows = [row for part in pool.map(score, work) for row in part]
    years = ("true_year", "year", "range_first", "range_last")
    return pd.DataFrame(rows).astype(dict.fromkeys(years, "Int64"))


def tree(core: str) -> str:
    """The tree of a core. Most names end with a letter or two for the core, or with one more digit."""
    found = re.fullmatch(r"(.*\d)[A-Za-z]{1,2}\d{0,2}", core)
    return found[1] if found else core[:-1]


def simulate(site: Site, scenario: Scenario, rng: np.random.Generator):
    """Pick timbers of different trees that were cut within some years of each other."""
    trees: dict[str, list[str]] = {}
    for name, (_, widths) in sorted(site.series.items()):
        if len(widths) >= 55:
            trees.setdefault(tree(name), []).append(name)
    trees = {key: cores[: scenario.cores] for key, cores in trees.items() if len(cores) >= scenario.cores}
    if len(trees) < scenario.timbers // scenario.cores + 2:
        return [], {}
    picked = rng.permutation(sorted(trees))[: scenario.timbers // scenario.cores]
    chosen = [name for key in picked for name in trees[key]]
    firsts = [site.series[name][0] for name in chosen]
    lasts = [site.series[name][0] + len(site.series[name][1]) - 1 for name in chosen]
    if min(lasts) < max(firsts) + 50:
        return [], {}
    newest = int(rng.integers(max(firsts) + 50, min(lasts) + 1))
    timbers, truth = [], {}
    for name, first, last in zip(chosen, firsts, lasts, strict=True):
        cut = int(np.clip(newest - rng.integers(scenario.spread + 1), first + 49, last))
        count = int(rng.integers(50, 81))
        piece = site.series[name][1][max(0, cut - first + 1 - count) : cut - first + 1]
        rings, last_ring = trimmed(cut - len(piece) + 1, piece)
        rings = observe(rings, scenario.version, rng)
        if len(rings) >= 30:
            timbers.append(Timber(name, rings, site.species, ring_count=VERSIONS[scenario.version]))
            truth[name] = last_ring
    while scenario.stranger:
        other = _sites[rng.integers(len(_sites))]
        name = sorted(other.series)[rng.integers(len(other.series))]
        widths, last_ring = trimmed(*other.series[name])
        if distance_km(*other.place, *site.place) >= 300 and len(widths) >= 80:
            timbers.append(Timber("stranger", widths[-80:], site.species, ring_count="verified"))
            truth["stranger"] = last_ring
            break
    return timbers, truth


def score_building(job) -> tuple[list[dict], list[dict]]:
    site, kind = job
    scenario = SCENARIOS[kind]
    timbers, truth = simulate(site, scenario, generator(site.id, kind))
    use = site.references(_bank)
    if scenario.remote:
        use &= distance_km(_bank.latitude, _bank.longitude, *site.place) > scenario.remote
    if len(timbers) < 2 or use.sum() < 5:
        return [], []
    building = date_building(timbers, location=site.place, model=NetworkModel(_bank, use))
    shared = {"kind": kind, "site": site.id, "species": site.species}
    rows = [
        {
            **shared,
            "series": timber.name,
            "rings": timber.rings,
            "true_year": truth.get(timber.name),
            "status": timber.status,
            "year": timber.outer_ring_year,
            "probability": round(timber.probability, 4),
            "placement": round(timber.placement_probability, 4),
            "range_first": timber.year_range[0] if timber.year_range else None,
            "range_last": timber.year_range[1] if timber.year_range else None,
            "alone_year": timber.alone[0] if timber.alone else None,
            "alone_probability": round(timber.alone[1], 4) if timber.alone else None,
        }
        for timber in building.timbers
    ]
    matches = [
        {
            **shared,
            "first": match.first,
            "second": match.second,
            "true_offset": truth[match.second] - truth[match.first]
            if {match.first, match.second} <= truth.keys()
            else None,
            "offset": match.offset,
            "probability": round(match.probability, 4),
            "t": round(match.t, 2),
        }
        for match in building.matches
    ]
    return rows, matches


def run_buildings(sites, kinds, bank: ReferenceBank, jobs: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    work = [(site, kind) for kind in kinds for site in sites]
    with ProcessPoolExecutor(jobs, initializer=_start, initargs=(bank, sites)) as pool:
        parts = list(pool.map(score_building, work, chunksize=2))
    rows = pd.DataFrame([row for part, _ in parts for row in part])
    years = ("true_year", "year", "range_first", "range_last", "alone_year")
    matches = pd.DataFrame([row for _, part in parts for row in part])
    return rows.astype(dict.fromkeys(years, "Int64")), matches.astype({"true_offset": "Int64"})


# Results


def lower_bound(right: int, total: int) -> float:
    """One-sided 95 % Clopper-Pearson bound for the share of right claims, rounded down."""
    return math.floor(beta.ppf(0.05, right, total - right + 1) * 1e4) / 1e4 if right else 0.0


def summarize(rows: pd.DataFrame) -> dict:
    error = (rows.year - rows.true_year).abs().astype("Float64").fillna(np.inf)
    ranged = rows[rows.range_first.notna() & rows.true_year.notna()]
    covered = (ranged.range_first <= ranged.true_year) & (ranged.true_year <= ranged.range_last)
    out = {
        "samples": len(rows),
        "refused": int((rows.status == "refused").sum()),
        "exact": round(float((error == 0).mean()), 4),
        "within_2": round(float((error <= 2).mean()), 4),
        "range_covers": round(float(covered.mean()), 4) if len(ranged) else None,
    }
    for claim, statuses, tolerance, column in (
        ("recommended", ["recommended"], 0, "probability"),
        ("placed", ["recommended", "placed"], 2, "placement"),
    ):
        made = rows.status.isin(statuses)
        wrong = made & (error > tolerance)
        sites, bad = rows.site[made].nunique(), rows.site[wrong].nunique()
        out[claim] = {
            "claims": int(made.sum()),
            "share": round(float(made.mean()), 4),
            "wrong": int(wrong.sum()),
            "expected_wrong": round(float((1 - rows[column][made]).sum()), 2),
            "right_at_least": lower_bound(int((made & ~wrong).sum()), int(made.sum())),
            "sites": int(sites),
            "sites_with_a_wrong_claim": int(bad),
            "sites_right_at_least": lower_bound(sites - bad, sites),
        }
    return out


def summarize_matches(matches: pd.DataFrame) -> dict:
    sure = matches[(matches.probability >= 0.99) & matches.true_offset.notna()]
    wrong = (sure.offset - sure.true_offset).abs()
    return {
        "pairs": len(matches),
        "claims": len(sure),
        "wrong": int((wrong > 0).sum()),
        "wrong_by_more_than_2_years": int((wrong > 2).sum()),
    }


def by_kind(rows: pd.DataFrame, summary=summarize) -> dict:
    return {str(kind): summary(part) for kind, part in rows.groupby("kind", sort=False)}


def table(kinds: dict) -> str:
    lines = [
        f"{'':24}{'samples':>8}{'exact':>7}{'range':>7}   recommended, wrong (expected)   placed, wrong (expected)"
    ]
    for kind, row in kinds.items():
        claims = "".join(
            f"{part['claims']:8d} {part['share']:6.1%} {part['wrong']:3d} ({part['expected_wrong']:.1f})   "
            for part in (row["recommended"], row["placed"])
        )
        lines.append(
            f"{kind:24}{row['samples']:8d}{row['exact']:7.3f}{row['range_covers'] or 0:7.3f}{claims}"
        )
    return "\n".join(lines)


def wrong_claims(rows: pd.DataFrame) -> pd.DataFrame:
    error = (rows.year - rows.true_year).abs().astype("Float64").fillna(np.inf)
    return rows[((rows.status == "recommended") & (error > 0)) | ((rows.status == "placed") & (error > 2))]


def contested(sites: list[Site], rows: pd.DataFrame) -> dict[tuple[str, str | None], int]:
    """Archive dates that the archive itself makes doubtful, with the years they are off.

    A site is contested if the audit of the bank puts all its trees together at
    another date with a probability of 99 %. A series is contested if the other
    trees of its own site, without the network, put it at the year that the
    engine claims, with the same probability.
    """
    out: dict[tuple[str, str | None], int] = {}
    claims = rows[rows.true_year.notna() & rows.status.isin(("recommended", "placed"))]
    for site in sites:
        options = (site.species, *site.place, site.series)
        try:
            whole = check_site(NetworkModel(_bank, site.references(_bank)), *options)[0]
        except ValueError:  # too short to check
            continue
        if whole.verdict == "misdated":
            out[site.id, None] = whole.shift
            continue
        part = claims[claims.site == site.id]
        shifts = (part.year - part.true_year).astype(int)
        if shifts.any():
            checks = {check.name: check for check in check_site(_NoNetwork(), *options)[2]}
            for name, shift in zip(part.series, shifts, strict=True):
                check = checks.get(name)
                if shift and check and check.verdict == "misdated" and check.shift == shift:
                    out[site.id, name] = int(shift)
    return out


def without(rows: pd.DataFrame, doubts: dict) -> pd.DataFrame:
    keep = [
        (site, None) not in doubts and (site, name) not in doubts
        for site, name in zip(rows.site, rows.series, strict=True)
    ]
    return rows[np.array(keep, dtype=bool)]


class _NoNetwork:
    """Stands in for the network where only the trees of one site may speak."""

    def predict(self, targets) -> Prediction:
        years = np.zeros((len(targets), _bank.index.shape[1]))
        return Prediction(years, years)


def frozen_files() -> dict[str, str]:
    engine = sorted(str(path.relative_to(ROOT)) for path in (ROOT / "src/dendro/dating").glob("*.py"))
    return {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in (*engine, *FROZEN)}


def freeze(bank: ReferenceBank) -> None:
    value = {
        "format": "dendro-network-protocol-1",
        "frozen": date.today().isoformat(),
        "seed": SEED,
        "bank": bank.fingerprint,
        "files": frozen_files(),
    }
    write("protocol.json", value)


def sealed(bank: ReferenceBank, jobs: int) -> dict:
    """Score the sealed sites. A second run compares with the published result and changes nothing."""
    published = RESULTS / "sealed.csv"
    if not published.exists():
        protocol = read("protocol.json")
        if protocol["bank"] != bank.fingerprint or protocol["files"] != frozen_files():
            raise SystemExit("The engine, the bank or the rules differ from the frozen protocol.")
    sites, notes = sealed_sites(jobs)
    rows = run(sites, sealed_cases, bank, jobs)
    groups, matches = run_buildings(sites, ("archive", "counted"), bank, jobs)
    if published.exists():
        for name, new in (("sealed", rows), ("sealed-buildings", groups)):
            old = pd.read_csv(RESULTS / f"{name}.csv", dtype={"series": str})
            same = [
                len(old) == len(new) and old[key].fillna(-1).tolist() == new[key].fillna(-1).tolist()
                for key in ("series", "status", "year")
            ]
            print(f"{name}: {'as published' if all(same) else 'DIFFERS from the published result'}")
        raise SystemExit
    _start(bank, sites)
    doubts = contested(sites, rows)
    dates = rows[rows.true_year.notna()]
    summary = {
        "sites": len(sites),
        "series": sum(len(site.series) for site in sites),
        "left_out": notes,
        "all": summarize(dates),
        "by_kind": by_kind(rows),
        "contested": [
            {"site": site, "series": name, "years": years} for (site, name), years in doubts.items()
        ],
        "without_contested": summarize(without(dates, doubts)),
        "buildings": by_kind(groups),
        "buildings_without_contested": by_kind(without(groups, doubts)),
        "building_matches": by_kind(matches, summarize_matches),
    }
    save("sealed", rows)
    save("sealed-buildings", groups)
    return summary


def save(name: str, rows: pd.DataFrame) -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    rows.to_csv(RESULTS / f"{name}.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = ("external", "windows", "stress", "buildings", "freeze", "sealed")
    parser.add_argument("command", choices=commands)
    parser.add_argument("--bank", type=Path, default=HELD_OUT, help="bank without the test collections")
    parser.add_argument("--every", type=int, default=1, help="use every n-th site, or series for stress")
    parser.add_argument("--scenario", action="append", choices=SCENARIOS, help="buildings: only these")
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--dry-run", action="store_true", help="print the summary and write no files")
    args = parser.parse_args()
    bank = ReferenceBank.load(args.bank)
    if args.command == "freeze":
        freeze(bank)
        return
    if args.command == "sealed":
        summary = sealed(bank, args.jobs)
    elif args.command == "buildings":
        sites = open_sites(args.jobs)
        kinds = args.scenario or SCENARIOS
        # The strangers come from all sites, so choose the buildings afterwards.
        rows, matches = run_buildings(sites[:: args.every], kinds, bank, args.jobs)
        summary = by_kind(rows)
        for kind, part in by_kind(matches, summarize_matches).items():
            summary[kind]["matches"] = part
    else:
        cases = {"external": external_cases, "windows": window_cases, "stress": stress_cases}[args.command]
        sites = open_sites(args.jobs) if args.command == "windows" else external_sites()
        if args.command == "stress":
            sites = [replace(s, series=dict(list(s.series.items())[:: args.every])) for s in sites]
        else:
            sites = sites[:: args.every]
        rows = run(sites, cases, bank, args.jobs)
        summary = by_kind(rows)
    print(table(summary.get("by_kind", summary)))
    if args.command != "sealed":
        print(wrong_claims(rows).to_string(index=False))
        if args.dry_run:
            return
        save(args.command, rows)
    path = RESULTS / "results.json"
    results = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    results[args.command] = {"bank": bank.fingerprint, **summary}
    path.write_text(json.dumps(results, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
