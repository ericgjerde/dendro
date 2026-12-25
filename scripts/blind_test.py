"""Test the network engine once, on sites that nobody has looked at.

  freeze   record the code, the rules, the bank and the versions in data/network/protocol.json
  run      score the sealed sites and save each stage at once
  report   write the summary from the saved stages

data/network/blind-test.md holds the rules. After a finished run, `run` only
compares new predictions with the published ones.
"""

import argparse
import hashlib
import json
import platform
import subprocess
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, date, datetime
from functools import partial
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
import validate_network as study
from build_network_bank import BLIND_LOG, NETWORK, ROOT, check_held_out, choose, load_sites, read, write
from validate_external import signatures

from dendro.dating import NetworkModel, ReferenceBank, check_site
from dendro.dating.bank import distance_km
from dendro.dating.model import Prediction

# Everything that can change the result.
SOURCES = ("src/dendro", "scripts", "data/network", "data/external_validation", "pyproject.toml", "uv.lock")
PROTOCOL = NETWORK / "protocol.json"
MAIN, CONTROL = "piece, counted", "control, reversed"
GOAL = 0.99
CONTROL_LIMIT = 0.01
BUILDINGS = ("archive", "counted", "miscounted", "search of 150 years", "search of 150 wrong years")

by_family = partial(study.summarize, unit="family")


# Which sites are sealed


def families(sites: list[dict]) -> list[list[str]]:
    """Group sites closer than 15 km, or with the same name within 100 km."""
    names = [site["name"].lower().strip() for site in sites]
    latitude, longitude = (np.array([site[key] for site in sites]) for key in ("latitude", "longitude"))
    group = list(range(len(sites)))

    def root(index: int) -> int:
        while group[index] != index:
            index = group[index]
        return index

    for i in range(len(sites)):
        km = distance_km(latitude, longitude, latitude[i], longitude[i])
        for j in range(i):
            if km[j] < 15 or (names[i] == names[j] and km[j] < 100):
                group[root(i)] = root(j)
    found: dict[int, list[str]] = {}
    for index, site in enumerate(sites):
        found.setdefault(root(index), []).append(site["id"].lower())
    return [sorted(codes) for codes in found.values()]


def sealed_families() -> list[list[str]]:
    """Choose the test sites by names and places alone, from the sites that were new to the project."""
    folder = ROOT / "data/external_validation"
    held = {entry["site_id"] for entry in json.loads((folder / "reference-v1.json").read_bytes())["entries"]}
    held |= {item["id"] for item in json.loads((folder / "collections.json").read_bytes())["studies"]}
    new = [site for site in read("catalog.json")["sites"] if site["id"] not in held]
    key = "dendro-blind-2026-12:{}".format
    return [
        codes
        for codes in families(new)
        if int(hashlib.sha256(key("|".join(codes)).encode()).hexdigest(), 16) % 4 == 0
    ]


def sealed_sites(jobs: int) -> tuple[list[study.Site], list[str]]:
    """The sealed sites as published. Series that repeat an open or external series are left out."""
    catalog, seen = read("catalog.json"), {}
    load_sites(*choose(catalog, held_out=True), read("corrections.json"), jobs=jobs, seen=seen)
    for site in study.external_sites():
        for name, (_, widths) in site.series.items():
            seen.update(dict.fromkeys(signatures(widths), (site.id, name)))
    closed = {code.upper() for code in read("sealed.json")}
    entries = [entry for entry in catalog["sites"] if entry["id"] in closed]
    nothing = dict.fromkeys(("shifts", "cuts", "excluded_series", "excluded_sites"), ())
    sites, notes = load_sites(entries, [], nothing, jobs=jobs, seen=seen)
    return study.as_sites(sites, notes), notes


# The frozen state


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git(*command: str) -> str:
    done = subprocess.run(["git", *command], cwd=ROOT, check=True, capture_output=True, text=True)
    return done.stdout.strip()


def state(bank: ReferenceBank) -> dict:
    names = [name for name in git("ls-files", *SOURCES).splitlines() if ROOT / name != PROTOCOL]
    return {
        "bank": bank.fingerprint,
        "python": platform.python_version(),
        "packages": {name: version(name) for name in ("numpy", "scipy", "pandas")},
        "files": {name: digest(ROOT / name) for name in names},
    }


def differences(bank: ReferenceBank) -> list[str]:
    """What has changed since the protocol was written."""
    frozen, now = read(PROTOCOL.name)["state"], state(bank)
    names = sorted(frozen["files"].keys() | now["files"].keys())
    return [key for key in ("bank", "python", "packages") if frozen[key] != now[key]] + [
        name for name in names if frozen["files"].get(name) != now["files"].get(name)
    ]


def freeze(bank: ReferenceBank) -> None:
    if PROTOCOL.exists():
        raise SystemExit(f"{PROTOCOL.name} exists. It is written only once.")
    if changed := git("status", "--porcelain"):
        raise SystemExit(f"Commit or remove these files first:\n{changed}")
    commit, today = git("rev-parse", "HEAD"), date.today().isoformat()
    head = {"format": "dendro-network-protocol-1", "frozen": today, "commit": commit, "seed": study.SEED}
    write(PROTOCOL.name, {**head, "state": state(bank)})


# The dates of the archive


class NoNetwork:
    """Stands in for the network where only the trees of one site may speak."""

    def __init__(self, bank: ReferenceBank):
        self.years = bank.index.shape[1]

    def predict(self, targets) -> Prediction:
        nothing = np.zeros((len(targets), self.years))
        return Prediction(nothing, nothing)


def check_dates(site: study.Site) -> list[dict]:
    """Look for wrong dates in the archive. The claims of the engine play no part.

    A site has a wrong date if the references put all its trees together at
    another year with a probability of 99 %, and if two halves of the references,
    split by investigator, both prefer that same year. A series or piece has a
    wrong date if the other trees of its own site put it at another year with a
    probability of 99 %. A check that is not possible gives a row with the reason.
    """
    bank, place = study._bank, (site.species, *site.place)
    use = site.references(bank)
    half = np.array([hashlib.sha256(s.investigators.encode()).digest()[0] % 2 == 0 for s in bank.sites])
    parts = {"whole": {}, "piece": {}}
    for case in blind_cases(site):
        part, _, kind = case.kind.partition(", ")
        if kind == "archive":
            first = case.true_year - len(case.widths) + 1
            parts[part][case.series, case.true_year] = first, case.widths
    rows = []

    def add(part, series="", last=site.last_year, check=None, wrong=False, problem=None):
        row = {"site": site.id, "part": part, "series": series, "last_year": last, "wrong": wrong}
        if check:
            row["shift"] = check.shift
            row |= {key: round(getattr(check, key), 4) for key in ("probability", "evidence", "stated")}
        rows.append({**row, "problem": problem})

    try:
        whole = check_site(NetworkModel(bank, use), *place, site.series)[0]
        wrong = whole.verdict == "misdated"
        if wrong:
            halves = [NetworkModel(bank, use & chosen) for chosen in (half, ~half) if (use & chosen).any()]
            shifts = [check_site(model, *place, site.series)[0].shift for model in halves]
            wrong = shifts == [whole.shift] * 2
        add("site", check=whole, wrong=wrong)
    except ValueError as problem:
        add("site", problem=str(problem))
    for part, series in parts.items():
        try:
            for check in check_site(NoNetwork(bank), *place, series)[2]:
                add(part, *check.name, check, check.verdict == "misdated")
        except ValueError as problem:
            add(part, problem=str(problem))
    return rows


def correct(rows: pd.DataFrame, dates: pd.DataFrame) -> pd.DataFrame:
    """The same rows with the true years moved where the archive was found to be wrong."""
    wrong = dates[dates.wrong]
    site = {row.site: row.shift for row in wrong[wrong.part == "site"].itertuples()}
    own = {(row.part, row.site, row.series, row.last_year): row.shift for row in wrong.itertuples()}
    whole = {(row.site, row.series): row.shift for row in wrong[wrong.part == "whole"].itertuples()}
    moved = []
    for row in rows.itertuples():
        part = row.kind.partition(", ")[0]
        key = (part, row.site, row.series, row.true_year)
        moved.append(
            site.get(row.site, 0)
            + (own.get(key, 0) if part in ("whole", "piece") else whole.get(key[1:3], 0))
        )
    return rows.assign(true_year=rows.true_year + np.array(moved, dtype=int))


# The run


def blind_cases(site: study.Site):
    """Every series whole, and in pieces with their controls."""
    yield from study.whole_cases(site)
    yield from (case for case in study.piece_cases(site) if not case.kind.endswith("careless"))


def events() -> list[dict]:
    return [json.loads(line) for line in BLIND_LOG.read_text().splitlines()] if BLIND_LOG.exists() else []


def note(event: str, **details) -> None:
    """Add a line to the log, which is tracked."""
    BLIND_LOG.parent.mkdir(parents=True, exist_ok=True)
    entry = {"event": event, "time": datetime.now(UTC).isoformat(timespec="seconds"), **details}
    with BLIND_LOG.open("a", encoding="utf-8") as log:
        log.write(json.dumps(entry) + "\n")


def path_of(stage: str) -> Path:
    return study.RESULTS / f"{stage}.csv"


def load(stage: str) -> pd.DataFrame:
    texts = ("kind", "site", "series", "species", "part", "name", "note", "status", "problem")
    kinds = {**dict.fromkeys(texts, str), **dict.fromkeys(study.WHOLE, "Int64")}
    rows = pd.read_csv(path_of(stage), dtype=kinds, keep_default_na=False, na_values=[""])
    return rows.fillna({"series": ""}) if "series" in rows else rows


def once(stage: str, make) -> None:
    """Compute and save a stage. A run that was interrupted goes on with the stages that are missing."""
    if not path_of(stage).exists():
        rows, new = make(), path_of(stage).with_suffix(".new")
        rows.to_csv(new, index=False)
        new.rename(path_of(stage))


def predictions(sites: list[study.Site], bank: ReferenceBank, jobs: int) -> dict:
    """The stages that hold results of the engine."""
    return {
        "sealed": lambda: study.run(sites, blind_cases, bank, jobs),
        "sealed-buildings": lambda: study.run_buildings(sites, BUILDINGS, bank, jobs)[0],
    }


def all_dates(sites: list[study.Site], bank: ReferenceBank, jobs: int) -> pd.DataFrame:
    with ProcessPoolExecutor(jobs, initializer=study._start, initargs=(bank, [])) as pool:
        rows = [row for rows in pool.map(check_dates, sites) for row in rows]
    return study.framed(rows, ("shift", "problem"))


def run(bank: ReferenceBank, jobs: int) -> None:
    done = [entry["event"] for entry in events()]
    if "finished" in done:
        repeat(bank, jobs)
        return
    if not PROTOCOL.exists():
        raise SystemExit("There is no protocol. Run freeze first and commit the file.")
    if changed := differences(bank):
        raise SystemExit("These differ from the frozen protocol: " + ", ".join(changed))
    results = str(study.RESULTS.relative_to(ROOT))
    if changed := git("status", "--porcelain", "--", ".", f":!{results}"):
        raise SystemExit(f"Commit or remove these files first:\n{changed}")
    machine = {"system": platform.system(), "machine": platform.machine()}
    commit = git("rev-parse", "HEAD")
    note("continued" if done else "started", commit=commit, protocol=digest(PROTOCOL), **machine)
    sites, notes = sealed_sites(jobs)
    keys = ("id", "name", "species", "latitude", "longitude", "last_year")
    listed = [{key: getattr(site, key) for key in keys} | {"series": len(site.series)} for site in sites]
    once("sealed-sites", lambda: pd.DataFrame(listed).rename(columns={"id": "site"}))
    once("sealed-notes", lambda: pd.DataFrame({"note": notes}))
    # The archive dates are judged first, so that no claim can influence them.
    once("sealed-dates", lambda: all_dates(sites, bank, jobs))
    for stage, make in predictions(sites, bank, jobs).items():
        once(stage, make)
    if changed := differences(bank):
        note("changed during the run", files=changed)
        raise SystemExit("Files changed during the run: " + ", ".join(changed))
    stages = ("sealed-sites", "sealed-notes", "sealed-dates", "sealed", "sealed-buildings")
    note("finished", results={path_of(stage).name: digest(path_of(stage)) for stage in stages})


def repeat(bank: ReferenceBank, jobs: int) -> None:
    """Compare new predictions with the published ones. Ends with an error if they differ."""
    for name in differences(bank):
        print(f"changed since the freeze: {name}")
    sites, _ = sealed_sites(jobs)
    keys, same = ["kind", "site", "series", "true_year", "status", "year"], True
    for stage, make in predictions(sites, bank, jobs).items():
        old, new = (
            rows[keys].astype(object).where(rows[keys].notna(), None) for rows in (load(stage), make())
        )
        equal = old.to_numpy().tolist() == new.to_numpy().tolist()
        print(f"{stage}: {'as published' if equal else 'DIFFERS from the published result'}")
        same &= equal
    if not same:
        raise SystemExit(1)


# The report


def verdict(published: dict, corrected: dict) -> str:
    """The sentence that blind-test.md prescribes for this outcome."""
    claims, right = published["claims"], published["claims"] - published["wrong"]
    if not claims:
        return "The engine made no such claim."
    if published["right_at_least"] >= GOAL:
        return f"Shown: {right} of {claims} claims were right. With 95 % confidence, at least 99 % are right."
    if right / claims >= GOAL:
        return (
            f"Met, but not proven: {right} of {claims} claims were right. The test is too small to prove "
            f"99 %; the 95 % bound is {published['right_at_least']:.1%}."
        )
    missed = f"Missed: {right} of {claims} claims were right, less than the goal of 99 %."
    total, better = corrected["claims"], corrected["claims"] - corrected["wrong"]
    if better / total >= GOAL:
        missed += (
            f" With the archive dates that were corrected before the scoring, {better} of {total} were right."
        )
    return missed


def against_controls(main: pd.DataFrame, control: pd.DataFrame) -> dict:
    """Claims about controls, and the share of right claims if half of all samples were controls."""
    claimed = [rows.status.isin(study.CLAIMS) for rows in (main, control)]
    wrong = len(study.wrong_claims(main)) / len(main)
    right, false = float(claimed[0].mean()) - wrong, float(claimed[1].mean())
    return {
        "controls": len(control),
        "claims": int(claimed[1].sum()),
        "share": round(false, 4),
        "within_limit": false <= CONTROL_LIMIT,
        "right_if_half_were_controls": round(right / (right + wrong + false), 4) if right else None,
    }


def report() -> dict:
    protocol = digest(PROTOCOL)
    if [entry.get("protocol", protocol) for entry in events()].count(protocol) != len(events()):
        raise SystemExit("The log belongs to another protocol.")
    family = {code.upper(): "+".join(codes) for codes in sealed_families() for code in codes}
    dates, sites = load("sealed-dates").astype({"wrong": bool}), load("sealed-sites")
    rows, groups = (load(stage) for stage in ("sealed", "sealed-buildings"))
    tables = {}
    for name, data in (("samples", rows), ("buildings", groups)):
        data = data.assign(family=data.site.map(family))
        tables[name] = data, correct(data, dates)
    (samples, corrected), (timbers, timbers_corrected) = tables.values()
    main, main_corrected = (data[data.kind == MAIN] for data in (samples, corrected))
    published, second = by_family(main), by_family(main_corrected)
    kinds = partial(study.grouped, summary=by_family)
    return {
        "protocol": protocol,
        "sites": len(sites),
        "families": len({family[site] for site in sites.site}),
        "series": int(sites.series.astype(int).sum()),
        "verdict": {status: verdict(published[status], second[status]) for status in study.CLAIMS},
        "main": published,
        "main_with_corrected_dates": second,
        "controls": against_controls(main, samples[samples.kind == CONTROL]),
        "by_kind": kinds(samples),
        "by_kind_with_corrected_dates": kinds(corrected),
        "subgroups": study.subgroups(main),
        "buildings": kinds(timbers),
        "buildings_with_corrected_dates": kinds(timbers_corrected),
        "no_building": timbers[timbers.status == "none"][["kind", "site", "problem"]].to_dict("records"),
        "failed": samples[samples.status == "failed"][["kind", "site", "series", "problem"]].to_dict(
            "records"
        ),
        "wrong_archive_dates": dates[dates.wrong].drop(columns="wrong").to_dict("records"),
        "notes": load("sealed-notes").note.tolist(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("command", choices=("freeze", "run", "report"))
    parser.add_argument("--bank", type=Path, default=study.HELD_OUT, help="bank without the test collections")
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    if args.command == "report":
        summary = report()
        print(study.table(summary["by_kind"]), *summary["verdict"].items(), sep="\n")
        study.record("sealed", summary)
        return
    bank = ReferenceBank.load(args.bank)
    check_held_out(bank)
    if args.command == "freeze":
        freeze(bank)
    else:
        run(bank, args.jobs)


if __name__ == "__main__":
    main()
