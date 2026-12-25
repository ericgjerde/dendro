"""Measure on open data how often the network engine is right.

  pieces     the open archive series, cut into pieces of 50 to 150 rings
  external   the 1,634 measurements of data/external_validation
  historic   timbers of old buildings, one by one and together
  buildings  simulated groups of timbers from the open sites
  stress     external measurements with a wrong or incomplete description
  distance   New England pieces without references nearby
  elsewhere  wood from other parts of the world
  radii      one core of a tree, and the average of two cores
  classic    the external measurements with the sites of the classic engine, next to its results

Every sample is dated without the references of its own site, of sites with the
same name, of sites within 15 km and of sites that hold some of the same trees.
The dates in the archive count as true. blind_test.py holds the test on sites
that nobody has looked at.
"""

import argparse
import json
import math
import re
from collections.abc import Iterable, Iterator
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field, replace
from functools import lru_cache
from itertools import batched
from pathlib import Path

import numpy as np
import pandas as pd
from build_network_bank import ROOT, choose, load_sites, read
from scipy.stats import beta
from validate_external import DEFAULT_DIR, STUDY, harmonize_species, prepare

from dendro.dating import NetworkModel, ReferenceBank, Timber, combine_radii, date_building, date_series
from dendro.dating.alignment import RING_COUNT
from dendro.dating.bank import distance_km
from dendro.dating.model import wood_group

HELD_OUT = ROOT / "data/local_validation/network-1/heldout.npz"
RESULTS = ROOT / "docs/validation/network-1"
SEED = 20261225
SHORTEST, LONGEST = 50, 150
NO_ERRORS = ((1.0, 0.0, 0.0),)
# How the same rings can reach the engine: the counting errors that a person or a detector adds,
# and what the user says about the count. Only "archive" keeps the absent rings in their places.
VERSIONS = {
    "archive": (NO_ERRORS, "verified"),
    "counted": (NO_ERRORS, "reviewed"),
    "miscounted": (RING_COUNT["reviewed"], "reviewed"),  # as often as the engine assumes
    "automatic": (RING_COUNT["automatic"], "automatic"),
    "careless": (RING_COUNT["automatic"], "reviewed"),  # the user trusts a poor count
}
# Open sites that hold the timbers of one building each, by their names in the catalog.
HOUSES = (
    *("MA004", "MA006", "MA007", "MA008", "MA009", "MA010", "MA011", "MA012", "MA013"),
    *("NY044", "NY046", "VA041", "VT009", "VT010", "VT011", "VT012", "VT013", "VT014", "WV012"),
    *(f"WV0{number}" for number in range(15, 32)),
)
# The years that the engine searches by default end today. A fixed end makes the studies repeatable.
SEARCH = (None, 2026)
WINDOW = 150  # years that a user searches who knows the history of a house
CORE_LENGTHS = (60, 80, 100, 130)  # rings in the comparison of one core with two
NEW_ENGLAND = (41.0, 45.5, -73.6, -69.0)  # south, north, west, east
WALPOLE = (43.08, -72.43)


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

    @property
    def last_year(self) -> int:
        return max(first + len(widths) - 1 for first, widths in self.series.values())

    def references(self, bank: ReferenceBank, beyond: float = 0.0) -> np.ndarray:
        """The sites of the bank that may date a sample of this site, and lie ``beyond`` this many km."""
        shared = np.array([site.site_id in self.same_trees for site in bank.sites])
        near = distance_km(bank.latitude, bank.longitude, *self.place) < beyond
        return ~(shared | near | bank.related(self.name, *self.place))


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
    mixed: bool = False  # half of the timbers are another species from a site within 60 km
    remote: float = 0.0  # no references within this distance in km
    displaced: float = 0.0  # the stated place is this many km off
    cores: int = 1  # how many timbers come from one tree
    window: str = ""  # search only WINDOW years that hold all true years ("right") or none ("wrong")


SCENARIOS = {
    "archive": Scenario(),
    "counted": Scenario(version="counted"),
    "miscounted": Scenario(version="miscounted"),
    "automatic": Scenario(version="automatic"),
    "two species": Scenario(version="counted", mixed=True),
    "fellings over 150 years": Scenario(version="counted", spread=150),
    "three timbers": Scenario(version="counted", timbers=3),
    "one stranger": Scenario(version="counted", timbers=5, stranger=True),
    "place 200 km off": Scenario(version="counted", displaced=200.0),
    "two timbers per tree": Scenario(version="counted", cores=2),
    "no reference in 700 km": Scenario(version="counted", remote=700.0),
    "search of 150 years": Scenario(version="counted", window="right"),
    "search of 150 wrong years": Scenario(version="counted", window="wrong"),
    "two timbers, 150 wrong years": Scenario(version="counted", timbers=2, window="wrong"),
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


def open_sites(jobs: int, *, least: int = 3) -> list[Site]:
    """All open sites, with those that the audit keeps out of the bank.

    A test on audited samples only would look better than it is. Corrections that
    the audit recorded carry a "stated" value and do not apply here.
    """
    corrections = read("corrections.json")
    for key in ("excluded_sites", "excluded_series"):
        corrections[key] = [item for item in corrections[key] if "stated" not in item]
    chosen = choose(read("catalog.json"), held_out=True)
    return as_sites(*load_sites(*chosen, corrections, jobs=jobs, least=least))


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


def elsewhere_sites(jobs: int) -> list[Site]:
    """Sites from other regions, as published."""
    nothing = dict.fromkeys(("shifts", "cuts", "excluded_series", "excluded_sites"), ())
    return as_sites(*load_sites(read("elsewhere.json")["sites"], [], nothing, jobs=jobs))


def trimmed(first: int, widths: np.ndarray) -> tuple[np.ndarray, int]:
    """Cut both ends back to a measured ring. Returns the widths and the last year."""
    measured = np.flatnonzero(widths > 0)
    if not measured.size:
        return widths[:0], first
    return widths[measured[0] : measured[-1] + 1], first + int(measured[-1])


def pieces(first: int, widths: np.ndarray, rng: np.random.Generator) -> Iterator[tuple[int, np.ndarray]]:
    """Cut a series into pieces of 50 to 150 rings, from the bark inwards. No ring is used twice."""
    end = len(widths)
    while end >= SHORTEST:
        start = max(0, end - int(rng.integers(SHORTEST, LONGEST + 1)))
        yield first + start, widths[start:end]
        end = start


def observe(widths: np.ndarray, version: str, rng: np.random.Generator | None = None) -> np.ndarray:
    """What a measurement of these rings would contain."""
    if version == "archive":
        return widths
    rings = widths[widths != 0]
    classes = VERSIONS[version][0]
    if classes is NO_ERRORS:
        return rings
    _, missed, extra = classes[rng.choice(len(classes), p=[weight for weight, _, _ in classes])]
    out, position = [], 0
    while position < len(rings):
        ring, draw = rings[position], rng.random()
        inside = 0 < position < len(rings) - 1
        if inside and draw < missed:
            position += 1
            out.append(ring + rings[position])
        elif inside and draw < missed + extra:
            share = rng.uniform(0.3, 0.7)
            out += [ring * share, ring * (1 - share)]
        else:
            out.append(ring)
        position += 1
    return np.array(out)


def miscount(rings: np.ndarray, missed: bool, rng: np.random.Generator) -> np.ndarray:
    """One error among the last ten rings: two rings taken for one, or one ring taken for two."""
    at = len(rings) - int(rng.integers(2, 11))
    if missed:
        return np.concatenate([rings[:at], [rings[at] + rings[at + 1]], rings[at + 2 :]])
    share = rng.uniform(0.3, 0.7)
    return np.concatenate([rings[:at], [rings[at] * share, rings[at] * (1 - share)], rings[at + 1 :]])


def versions(part: str, name: str, first: int, widths, rng=None, chosen=VERSIONS) -> Iterator[Case]:
    widths, last = trimmed(first, widths)
    for version in chosen:
        options = {"ring_count": VERSIONS[version][1], "orientation": "auto"}
        yield Case(f"{part}, {version}", name, observe(widths, version, rng), last, options)


def whole_cases(site: Site) -> Iterator[Case]:
    for name, (first, widths) in sorted(site.series.items()):
        yield from versions("whole", name, first, widths, chosen=("archive", "counted"))


def piece_cases(site: Site) -> Iterator[Case]:
    """Every piece in three versions, and back to front with the wrong direction stated as a control."""
    for name, (first, widths) in sorted(site.series.items()):
        rng = generator(site.id, name)
        for start, piece in list(pieces(first, widths, rng)):
            yield from versions("piece", name, start, piece, rng)
            backwards = observe(trimmed(start, piece)[0], "counted")[::-1]
            yield Case("control, reversed", name, backwards, None, {"ring_count": "reviewed"})


def counted_cases(site: Site) -> Iterator[Case]:
    yield from (case for case in piece_cases(site) if case.kind == "piece, counted")


def stress_cases(site: Site) -> Iterator[Case]:
    """The errors a user can make in the description of a sample."""
    group = wood_group(site.species)
    codes, counts = np.unique(_bank.species, return_counts=True)
    common = [str(code) for code in codes[counts >= 5] if code != site.species]
    for name, (first, widths) in site.series.items():
        rng = generator(site.id, name)
        widths, last = trimmed(first, widths)
        similar = str(rng.choice([code for code in common if wood_group(code) == group]))
        other = str(rng.choice([code for code in common if wood_group(code) != group]))
        for kind, options in {
            "right description": {},
            "direction not given": {"orientation": "auto"},
            "place 200 km off": {"location": displaced(site.place, 200, rng)},
            "no place": {"location": None},
            "wood group only": {"species": group},
            "no species": {"species": None},
            "similar species": {"species": similar},
            "wrong wood group": {"species": other},
            "search of 150 years": {"year_range": window([last], "right", rng)},
            "search of 150 wrong years": {"year_range": window([last], "wrong", rng)},
        }.items():
            yield Case(kind, name, widths, last, {"ring_count": "verified", **options})
        rings = widths[widths != 0]
        yield Case("absent rings denied", name, rings, last, {"ring_count": "verified"})
        for kind, missed in (
            ("ring missed near the bark", True),
            ("ring counted twice near the bark", False),
        ):
            yield Case(kind, name, miscount(rings, missed, rng), last, {"ring_count": "reviewed"})
        yield Case("wrong direction", name, widths[::-1], None, {"ring_count": "verified"})


def elsewhere_cases(site: Site) -> Iterator[Case]:
    """Wood from far away that the user takes for local wood, and a user who tries until a date appears."""
    group = wood_group(site.species)
    codes, counts = np.unique(_bank.species, return_counts=True)
    local = [str(code) for code in codes[np.argsort(-counts, kind="stable")] if wood_group(code) == group]
    related = [code for code in local if code[:2] == site.species[:2]] or local
    house = {"location": WALPOLE, "ring_count": "reviewed"}
    names = sorted(site.series)
    for name in generator(site.id).permutation(names)[:10]:
        first, widths = site.series[name]
        start, piece = next(pieces(first, widths, generator(site.id, name)), (first, widths))
        rings, last = trimmed(start, piece)
        rings = observe(rings, "counted")
        yield Case("local species stated", name, rings, last, {**house, "species": related[0]})
        yield Case("wood group stated", name, rings, last, {**house, "species": group})
        attempts = [{"species": code} for code in local[1:6]]
        attempts += [{"species": None}, {"species": group, "location": None}]
        attempts += [{"species": group, "orientation": "auto"}, {"species": group, "ring_count": "automatic"}]
        for number, options in enumerate(attempts, 3):
            yield Case(f"attempt {number}", name, rings, last, {**house, **options})


def radius_cases(site: Site) -> Iterator[Case]:
    """The same years of a tree, counted on one core and on two."""
    of, cores = trees(site.series), {}
    for name in sorted(site.series):
        cores.setdefault(of[name], []).append(name)
    for tree, names in cores.items():
        pair = {name: site.series[name] for name in names[:2]}
        low = max(first for first, _ in pair.values())
        high = min(first + len(widths) for first, widths in pair.values())
        for rings in CORE_LENGTHS if len(pair) == 2 else ():
            if high - low < rings:
                continue
            start = int(generator(site.id, tree, str(rings)).integers(low, high - rings + 1))
            radii, lasts = {}, {}
            for name, (first, widths) in pair.items():
                piece, lasts[name] = trimmed(start, widths[start - first : start - first + rings])
                radii[name] = observe(piece, "counted")
            both = combine_radii(radii)
            used = {both.reference} | {c.second for c in both.comparisons if c.positions is not None}
            one, last = names[0], max(lasts[name] for name in used)
            for kind, widths, year, count in (
                ("one core", radii[one], lasts[one], "reviewed"),
                ("two cores", both.widths, last, both.ring_count),
            ):
                options = {"ring_count": count, "orientation": "auto"}
                yield Case(f"{rings} rings, {kind}", one, widths, year, options)


def displaced(place: tuple[float, float], km: float, rng: np.random.Generator) -> tuple[float, float]:
    """A place in a random direction at this distance."""
    turn, (lat, lon) = rng.uniform(0, 2 * np.pi), place
    away = km / 111.2
    return lat + away * np.sin(turn), lon + away * np.cos(turn) / np.cos(np.radians(lat))


def window(years: Iterable[int], kind: str, rng: np.random.Generator) -> tuple[int, int]:
    """A search of WINDOW years that holds all of these years, or that misses them by 10 to 50 years."""
    first, last = min(years), max(years)
    if kind == "right":
        start = int(rng.integers(last - WINDOW + 1, first + 1))
    else:
        away = int(rng.integers(10, 51))
        later = rng.random() < 0.5 and last + away + WINDOW <= SEARCH[1]
        start = last + away if later else first - away - WINDOW + 1
    return start, start + WINDOW - 1


# Scoring


def _start(bank: ReferenceBank, sites: list[Site]) -> None:
    global _bank, _sites
    _bank, _sites = bank, sites


class RememberingModel(NetworkModel):
    """All samples of a site ask for the same predictions."""

    def predict(self, targets, *, neighbors=60):
        key = (*targets, neighbors)
        known = self.__dict__.setdefault("_known", {})
        if key not in known:
            known[key] = super().predict(targets, neighbors=neighbors)
        return known[key]


@lru_cache(maxsize=2)
def model_for(use: bytes) -> RememberingModel:
    return RememberingModel(_bank, np.frombuffer(use, dtype=bool))


def claim(result) -> dict:
    """The part of a result that is scored."""
    low, high = result.year_range or (None, None)
    return {
        "status": result.status,
        "year": result.outer_ring_year,
        "probability": round(result.probability, 4),
        "placement": round(result.placement_probability, 4),
        "range_first": low,
        "range_last": high,
    }


def score(job) -> list[dict]:
    """Date the samples of one site. A case that fails is reported and does not stop the others."""
    site, cases, beyond = job
    use = site.references(_bank, beyond)
    model = model_for(use.tobytes())
    same = use & np.array([wood_group(code) == wood_group(site.species) for code in _bank.species])
    away = distance_km(_bank.latitude[same], _bank.longitude[same], *site.place)
    nearest = round(float(away.min())) if same.any() else None
    rows = []
    for case in cases(site):
        options = {
            "species": site.species,
            "location": site.place,
            "year_range": SEARCH,
            **case.options,
        }
        row = {"kind": case.kind, "site": site.id, "series": case.series, "species": site.species}
        row |= {"rings": len(case.widths), "nearest_km": nearest, "true_year": case.true_year}
        try:
            rows.append(row | claim(date_series(case.widths, model=model, **options)))
        except ValueError as problem:
            rows.append(row | {"status": "refused", "problem": str(problem)})
        except Exception as problem:
            rows.append(row | {"status": "failed", "problem": repr(problem)})
    return rows


WHOLE = (
    *("true_year", "year", "range_first", "range_last", "alone_year"),
    *("nearest_km", "last_year", "shift", "true_offset"),
)
COLUMNS = ("true_year", "status", "year", "probability", "placement", "range_first", "range_last", "problem")


def framed(rows: Iterable[dict], columns=COLUMNS) -> pd.DataFrame:
    frame = pd.DataFrame(rows)
    for column in columns:
        if column not in frame:
            frame[column] = None
    return frame.astype({name: "Int64" for name in WHOLE if name in frame})


def run(sites: list[Site], cases, bank: ReferenceBank, jobs: int, beyond: float = 0.0) -> pd.DataFrame:
    # Small portions keep all processes busy until the end. Some cases need all series of a site at once.
    size = 1000 if cases in (elsewhere_cases, radius_cases) else 8
    work = [
        (replace(site, series=dict(part)), cases, beyond)
        for site in sites
        for part in batched(site.series.items(), size)
    ]
    with ProcessPoolExecutor(jobs, initializer=_start, initargs=(bank, [])) as pool:
        return framed(row for part in pool.map(score, work) for row in part)


# Buildings


def trees(names: Iterable[str]) -> dict[str, str]:
    """The tree of every core of a site.

    Most names end with a letter or two for the core (T10A, BP2SW, BFM13AA1). Others end with
    one more digit from 1 to 4, or with a letter after letters. In all other cases the last
    character belongs to the number of the tree. HF612B and hf612a are cores of one tree.
    """
    found = {name: re.fullmatch(r"(.*\d)[A-Za-z]{1,2}\d{0,2}", name) for name in names}
    plain = [name for name, match in found.items() if not match]
    cores = any(all(name[-1] in ends for name in plain) for ends in ("1234", "ABCDabcd"))
    return {
        name: (match[1] if match else name[:-1] if cores else name).upper() for name, match in found.items()
    }


def candidates(site: Site, scenario: Scenario) -> dict[str, list[str]]:
    """Trees with enough cores of 55 rings or more."""
    of = trees(site.series)
    groups: dict[str, list[str]] = {}
    for name in sorted(site.series):
        if len(site.series[name][1]) >= 55:
            groups.setdefault(of[name], []).append(name)
    return {tree: cores[: scenario.cores] for tree, cores in groups.items() if len(cores) >= scenario.cores}


def simulate(site: Site, scenario: Scenario, rng: np.random.Generator):
    """Pick timbers of different trees that were cut within some years of each other.

    Returns the timbers, their true years, the sites they come from, and the
    reason if this site cannot give such a building.
    """
    sources = [site]
    if scenario.mixed:
        km = [distance_km(*other.place, *site.place) for other in _sites]
        near = [o for o, d in zip(_sites, km, strict=True) if d <= 60 and o.species != site.species]
        if not near:
            return [], {}, sources, "no other species within 60 km"
        sources.append(near[rng.integers(len(near))])
    wanted = scenario.timbers // scenario.cores // len(sources)
    chosen = []
    for source in sources:
        groups = candidates(source, scenario)
        if len(groups) < wanted + 2 // len(sources):
            return [], {}, sources, f"only {len(groups)} suitable trees"
        picked = rng.permutation(sorted(groups))[:wanted]
        chosen += [(source, name) for tree in picked for name in groups[tree]]
    firsts = [source.series[name][0] for source, name in chosen]
    lasts = [source.series[name][0] + len(source.series[name][1]) - 1 for source, name in chosen]
    if min(lasts) < max(firsts) + 50:
        return [], {}, sources, "the trees share fewer than 50 years"
    newest = int(rng.integers(max(firsts) + 50, min(lasts) + 1))
    timbers, truth = [], {}
    for (source, name), first, last in zip(chosen, firsts, lasts, strict=True):
        cut = int(np.clip(newest - rng.integers(scenario.spread + 1), first + 49, last))
        count = int(rng.integers(50, 81))
        piece = source.series[name][1][max(0, cut - first + 1 - count) : cut - first + 1]
        rings, last_ring = trimmed(cut - len(piece) + 1, piece)
        rings = observe(rings, scenario.version, rng)
        if len(rings) >= 30:
            label = name if source is site else f"{source.id} {name}"
            timbers.append(Timber(label, rings, source.species, ring_count=VERSIONS[scenario.version][1]))
            truth[label] = last_ring
    while scenario.stranger:
        other = _sites[rng.integers(len(_sites))]
        name = sorted(other.series)[rng.integers(len(other.series))]
        widths, last_ring = trimmed(*other.series[name])
        if distance_km(*other.place, *site.place) >= 300 and len(widths) >= 80:
            timbers.append(Timber("stranger", widths[-80:], site.species, ring_count="verified"))
            truth["stranger"] = last_ring
            sources.append(other)
            break
    return timbers, truth, sources, "" if len(timbers) >= 2 else "fewer than two timbers"


def house(site: Site, scenario: Scenario):
    """The timbers of a real building: the longest core of each."""
    of, longest = trees(site.series), {}
    for name, (first, widths) in sorted(site.series.items()):
        rings, last = trimmed(first, widths)
        if len(rings) >= 30 and len(rings) > len(longest.get(of[name], ("", rings[:0], 0))[1]):
            longest[of[name]] = name, rings, last
    said = VERSIONS[scenario.version][1]
    timbers = [
        Timber(name, observe(rings, scenario.version), site.species, ring_count=said)
        for name, rings, _ in longest.values()
    ]
    truth = {name: last for name, _, last in longest.values()}
    return timbers, truth, [site], "" if len(timbers) >= 2 else "fewer than two timbers"


def score_building(job) -> tuple[list[dict], list[dict]]:
    """Date one group of timbers. A group that cannot be made or fails gives one row with the reason."""
    site, kind, make = job
    scenario, rng = SCENARIOS[kind], generator(site.id, kind)
    shared = {"kind": kind, "site": site.id, "species": site.species}
    nothing = {**shared, "series": "", "rings": 0}
    try:
        timbers, truth, sources, reason = make(site, scenario) if make is house else make(site, scenario, rng)
        use = np.logical_and.reduce([source.references(_bank, scenario.remote) for source in sources])
        if not reason and use.sum() < 5:
            reason = "fewer than five references"
        if reason:
            return [{**nothing, "status": "none", "problem": reason}], []
        place = displaced(site.place, scenario.displaced, rng) if scenario.displaced else site.place
        years = window(truth.values(), scenario.window, rng) if scenario.window else SEARCH
        building = date_building(timbers, location=place, model=NetworkModel(_bank, use), year_range=years)
    except Exception as problem:
        return [{**nothing, "status": "failed", "problem": repr(problem)}], []
    rows = [
        {
            **shared,
            "series": timber.name,
            "rings": timber.rings,
            "true_year": truth[timber.name],
            **claim(timber),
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
            "true_offset": truth[match.second] - truth[match.first],
            "offset": match.offset,
            "status": match.status,
            "probability": round(match.probability, 4),
            "placement": round(match.placement_probability, 4),
            "t": round(match.t, 2),
        }
        for match in building.matches
    ]
    return rows, matches


def run_buildings(sites, kinds, bank, jobs: int, *, others=None, make=simulate):
    """Rows for the timbers, and for the pairs of timbers that match each other."""
    work = [(site, kind, make) for kind in kinds for site in sites]
    with ProcessPoolExecutor(jobs, initializer=_start, initargs=(bank, others or sites)) as pool:
        parts = list(pool.map(score_building, work, chunksize=2))
    return (
        framed(row for part, _ in parts for row in part),
        framed(
            (row for _, part in parts for row in part),
            ("kind", "true_offset", "offset", "status", "probability", "placement"),
        ),
    )


# Results


def lower_bound(right: int, total: int) -> float:
    """One-sided 95 % Clopper-Pearson bound for the share of right claims, rounded down."""
    return math.floor(beta.ppf(0.05, right, total - right + 1) * 1e4) / 1e4 if right else 0.0


def off_by(rows: pd.DataFrame) -> pd.Series:
    """Years between the claim and the truth. A control has no truth, so its claims are infinitely wrong."""
    return (rows.year - rows.true_year).abs().astype("Float64").fillna(np.inf)


# What each status claims: the tolerance in years, and the column with its probability.
CLAIMS = {"recommended": (0, "probability"), "placed": (2, "placement")}


def summarize(rows: pd.DataFrame, unit: str = "site") -> dict:
    """Count the claims. ``unit`` is the column whose claims may share an error."""
    rows = rows[rows.status != "none"]
    error = off_by(rows)
    ranged = rows[rows.range_first.notna() & rows.true_year.notna()]
    covered = (ranged.range_first <= ranged.true_year) & (ranged.true_year <= ranged.range_last)
    out = {
        "samples": len(rows),
        "refused": int((rows.status == "refused").sum()),
        "failed": int((rows.status == "failed").sum()),
        "exact": round(float((error == 0).mean()), 4) if len(rows) else None,
        "range_covers": round(float(covered.mean()), 4) if len(ranged) else None,
    }
    for status, (tolerance, column) in CLAIMS.items():
        made = rows[rows.status == status]
        wrong = error[made.index] > tolerance
        units, bad = made[unit].nunique(), made[unit][wrong].nunique()
        out[status] = {
            "claims": len(made),
            "share": round(len(made) / len(rows), 4) if len(rows) else 0.0,
            "wrong": int(wrong.sum()),
            "expected_wrong": None  # the classic engine states no probability
            if made[column].isna().any()
            else round(float((1 - made[column].astype(float)).sum()), 2),
            "right_at_least": lower_bound(len(made) - int(wrong.sum()), len(made)),
            f"by_{unit}": {
                "claims": int(units),
                "wrong": int(bad),
                "right_at_least": lower_bound(units - bad, units),
            },
        }
    return out


def summarize_matches(matches: pd.DataFrame) -> dict:
    """Count the claims about the years between two timbers, as ``summarize`` does for calendar years."""
    known = matches[matches.true_offset.notna()]
    error = (known.offset - known.true_offset).abs()
    out = {"pairs": len(matches)}
    for status, (tolerance, column) in CLAIMS.items():
        made = known[known.status == status]
        out[status] = {
            "claims": len(made),
            "wrong": int((error[made.index] > tolerance).sum()),
            "expected_wrong": round(float((1 - made[column]).sum()), 2),
        }
    return out


def grouped(rows: pd.DataFrame, by="kind", summary=summarize) -> dict:
    parts = rows.groupby(by, sort=not isinstance(by, str) or by != "kind", observed=True)
    return {str(name): summary(part) for name, part in parts}


def with_matches(rows: pd.DataFrame, matches: pd.DataFrame) -> dict:
    """The summary of a study of buildings: calendar years, and the years between two timbers."""
    summary = grouped(rows)
    for kind, part in grouped(matches, summary=summarize_matches).items():
        summary[kind]["matches"] = part
    return summary


def subgroups(rows: pd.DataFrame) -> dict:
    """The same samples by species, number of rings, century of the last ring and nearest reference."""
    century = rows.true_year.astype(float) // 100 * 100
    return {
        "species": grouped(rows, "species"),
        "rings": grouped(rows, pd.cut(rows.rings, [0, 49, 64, 79, 99, 129, 169, 10_000])),
        "century": grouped(rows, century.map("{:.0f}s".format)),
        "nearest_km": grouped(rows, pd.cut(rows.nearest_km.astype(float), [-1, 50, 100, 200, 400, 1e5])),
    }


def table(kinds: dict) -> str:
    lines = [
        f"{'':28}{'samples':>8}{'exact':>7}{'range':>7}   recommended, wrong (expected)   placed, wrong (expected)"
    ]
    for kind, row in kinds.items():
        claims = "".join(
            f"{part['claims']:8d} {part['share']:6.1%} {part['wrong']:3d} "
            f"({'–' if part['expected_wrong'] is None else format(part['expected_wrong'], '.1f')})   "
            for part in (row["recommended"], row["placed"])
        )
        broken = (
            f" {row['refused']} refused, {row['failed']} failed" if row["refused"] + row["failed"] else ""
        )
        lines.append(
            f"{kind:28}{row['samples']:8d}{row['exact'] or 0:7.3f}{row['range_covers'] or 0:7.3f}{claims}{broken}"
        )
    return "\n".join(lines)


def wrong_claims(rows: pd.DataFrame) -> pd.DataFrame:
    error = off_by(rows)
    return rows[
        np.logical_or.reduce([(rows.status == status) & (error > CLAIMS[status][0]) for status in CLAIMS])
    ]


def save(name: str, rows: pd.DataFrame) -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    rows.to_csv(RESULTS / f"{name}.csv", index=False)


def record(name: str, summary: dict) -> None:
    """Replace one entry of results.json."""
    path = RESULTS / "results.json"
    results = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    results[name] = summary
    path.write_text(json.dumps(results, indent=1) + "\n", encoding="utf-8")


# Studies


def study_historic(args, bank) -> tuple[pd.DataFrame, dict]:
    """Old timbers one by one, then the timbers of each building together."""
    sites = [site for site in open_sites(args.jobs, least=1) if site.last_year < 1900][:: args.every]
    alone = run(sites, whole_cases, bank, args.jobs)
    houses = [site for site in sites if site.id in HOUSES]
    together, matches = run_buildings(houses, ("archive", "counted"), bank, args.jobs, make=house)
    # The same timbers one by one, for a fair comparison.
    pairs = zip(together.site, together.series, strict=True)
    same = alone.set_index(["site", "series"]).index.isin(set(pairs))
    same &= alone.kind.eq("whole, counted").to_numpy()
    name = "timbers of houses, {}, together".format
    rows = pd.concat(
        [
            alone,
            alone[same].assign(kind="timbers of houses, counted, one by one"),
            together.assign(kind=together.kind.map(name)),
        ],
        ignore_index=True,
    )
    return rows, with_matches(rows, matches.assign(kind=matches.kind.map(name)))


def study_distance(args, bank) -> tuple[pd.DataFrame, dict]:
    south, north, west, east = NEW_ENGLAND
    sites = [
        site
        for site in open_sites(args.jobs)
        if south <= site.latitude <= north and west <= site.longitude <= east
    ][:: args.every]
    parts = [
        run(sites, counted_cases, bank, args.jobs, beyond).assign(kind=f"no reference in {beyond} km")
        for beyond in (15, 50, 100, 200, 400)
    ]
    rows = pd.concat(parts, ignore_index=True)
    return rows, {**grouped(rows), "subgroups": subgroups(parts[0])}


def study_elsewhere(args, bank) -> tuple[pd.DataFrame, dict]:
    sites = elsewhere_sites(args.jobs)[:: args.every]
    rows = run(sites, elsewhere_cases, bank, args.jobs)
    summary = grouped(rows)
    made = wrong_claims(rows)
    summary["any of 11 attempts"] = {
        "samples": len(rows[["site", "series"]].drop_duplicates()),
        "with_a_wrong_claim": len(made[["site", "series"]].drop_duplicates()),
    }
    return rows, summary


def study_radii(args, bank) -> tuple[pd.DataFrame, dict]:
    rows = run(open_sites(args.jobs)[:: args.every], radius_cases, bank, args.jobs)
    return rows, grouped(rows)


def study_buildings(args, bank) -> tuple[pd.DataFrame, dict]:
    sites = open_sites(args.jobs)
    rows, matches = run_buildings(
        sites[:: args.every], args.scenario or SCENARIOS, bank, args.jobs, others=sites
    )
    if not args.dry_run:
        save("building-pairs", matches)
    return rows, with_matches(rows, matches)


def study_pieces(args, bank) -> tuple[pd.DataFrame, dict]:
    rows = run(open_sites(args.jobs)[:: args.every], piece_cases, bank, args.jobs)
    counted = rows[rows.kind == "piece, counted"]
    return rows, {**grouped(rows), "subgroups": subgroups(counted)}


def study_external(args, bank) -> tuple[pd.DataFrame, dict]:
    rows = run(external_sites()[:: args.every], whole_cases, bank, args.jobs)
    return rows, {**grouped(rows), "subgroups": subgroups(rows[rows.kind == "whole, counted"])}


def study_stress(args, bank) -> tuple[pd.DataFrame, dict]:
    sites = [replace(s, series=dict(list(s.series.items())[:: args.every])) for s in external_sites()]
    rows = run(sites, stress_cases, bank, args.jobs)
    return rows, grouped(rows)


def study_classic(args, bank) -> tuple[pd.DataFrame, dict]:
    """Both engines on the same samples, with references from the same sites."""
    masters = json.loads((STUDY / "reference-v2.json").read_bytes())["entries"]
    codes = {entry["site_id"] for entry in masters}
    same = bank.subset(np.array([site.site_id in codes for site in bank.sites]))
    sites = external_sites()[:: args.every]
    parts = {f"network engine, {len(same)} sites": same, f"network engine, {len(bank)} sites": bank}
    rows = []
    for kind, references in parts.items():
        found = run(sites, whole_cases, references, args.jobs)
        rows.append(found[found.kind == "whole, archive"].assign(kind=kind))
    frame = pd.read_csv(ROOT / "docs/validation/external-v2/predictions.csv")
    names = {"study": "site", "length": "rings", "expected": "true_year", "known_year": "year"}
    old = frame.rename(columns=names)[["site", "series", "species", "rings", "true_year", "year"]]
    old["status"] = frame.known_status.where(frame.known_status == "recommended", "candidate")
    old = old[old.site.isin([site.id for site in sites])].to_dict("records")
    rows.insert(0, framed(old).assign(kind=f"classic engine, {len(codes)} sites"))
    rows = pd.concat(rows, ignore_index=True)
    return rows, grouped(rows)


STUDIES = {
    name.removeprefix("study_"): value for name, value in list(globals().items()) if name.startswith("study_")
}


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("study", choices=STUDIES)
    parser.add_argument("--bank", type=Path, default=HELD_OUT, help="bank without the test collections")
    parser.add_argument("--every", type=int, default=1, help="use every n-th site, or series for stress")
    parser.add_argument("--scenario", action="append", choices=SCENARIOS, help="buildings: only these")
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--dry-run", action="store_true", help="print the summary and write no files")
    args = parser.parse_args()
    bank = ReferenceBank.load(args.bank)
    rows, summary = STUDIES[args.study](args, bank)
    print(table({kind: part for kind, part in summary.items() if "recommended" in part}))
    print(wrong_claims(rows).to_string(index=False))
    if not args.dry_run:
        save(args.study, rows)
        record(args.study, {"bank": bank.fingerprint, **summary})
    if failed := int((rows.status == "failed").sum()):
        raise SystemExit(f"{failed} cases failed: {rows.problem[rows.status == 'failed'].iloc[0]}")


if __name__ == "__main__":
    main()
