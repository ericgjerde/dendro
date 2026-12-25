"""The scripts that build and test the reference bank must not flatter the engine."""

import hashlib

import build_network_bank as build
import numpy as np
import pandas as pd
import pytest
import validate_network as study

from tests.dating_world import PLACE, World

NO_CORRECTIONS = dict.fromkeys(("shifts", "cuts", "excluded_series", "excluded_sites"), ())


def tucson(series: dict[str, tuple[int, np.ndarray]]) -> str:
    lines = []
    for name, (first, widths) in series.items():
        values = [*np.asarray(widths, dtype=int), 999]
        year = first
        while values:
            count = 10 - year % 10
            lines.append(f"{name:<8}{year:4d}" + "".join(f"{value:6d}" for value in values[:count]))
            values, year = values[count:], year + count
    return "\n".join(lines) + "\n"


@pytest.fixture
def archive(tmp_path, monkeypatch):
    """Write archive files with their templates and return their catalog entries."""
    monkeypatch.setattr(build, "FILES", tmp_path)

    def add(site, series, *, variable="total ring width", keywords="ring width", header="", unit="CE"):
        content = {
            f"{site.lower()}.rwl": header + tucson(series),
            f"{site.lower()}-rwl-noaa.txt": f"# Smith - Old Hill - PIST - ITRDB {site}\n"
            f"#   Parameter_Keywords: {keywords}\n#   Tree_Species_Code: TSCA\n#   Time_Unit: {unit}\n"
            "## age_CE\tage,,,year Common Era\n"
            + "".join(f"## {name}_raw\t{variable},,,millimeter\n" for name in series),
        }
        hashes = []
        for name, text in content.items():
            (tmp_path / name).write_text(text, encoding="latin1")
            hashes.append(hashlib.sha256(text.encode("latin1")).hexdigest())
        return {"id": site, "species": "TSCA", "url": f"https://example.org/{site.lower()}.rwl"} | dict(
            zip(("sha256", "table_sha256"), hashes, strict=True)
        )

    return add


def trees(seed: int, count: int = 4, first: int = 1801, rings: int = 60) -> dict:
    rng = np.random.default_rng(seed)
    return {f"T{seed}{number}A": (first, rng.integers(20, 300, rings)) for number in range(count)}


def test_only_ring_widths_enter_the_bank(archive):
    entries = [
        archive("AA001", trees(1)),
        archive("AA001N", trees(2), keywords="minimum density"),
        archive("AA001E", trees(3), variable="earlywood width"),
        archive("AA002", trees(4), unit="cal yr BP"),
    ]
    sites, notes = build.load_sites(entries, [], NO_CORRECTIONS, jobs=1)
    assert [entry["id"] for entry, _ in sites] == ["AA001"]
    assert notes == [
        "AA001N is left out: measures minimum density",
        "AA001E is left out: measures earlywood width",
        "AA002 is left out: its years are cal yr BP",
    ]


def test_two_sources_overrule_a_wrong_species_code(archive):
    header = "AA001 1 Old Hill                                            PIST\n"
    entries = [
        archive("AA001", trees(1), header=header),
        archive("AA002", {" 1  2A": (1801, np.arange(1, 61))} | trees(2)),
    ]
    sites, _ = build.load_sites(entries, [], NO_CORRECTIONS, jobs=1)
    assert [entry["species"] for entry, _ in sites] == ["PIST", "TSCA"]
    assert len(sites[1][1]) == 5


def test_corrections_move_cut_and_exclude(archive):
    entries = [archive(f"AA00{number}", trees(number)) for number in range(1, 5)]
    corrections = NO_CORRECTIONS | {
        "shifts": [{"site": "AA001", "years": -1}, {"site": "AA002", "series": "T20A", "years": 7}],
        "cuts": [{"site": "AA002", "before": 1811}],
        "excluded_series": [{"site": "AA003", "series": "T30A"}],
        "excluded_sites": [{"site": "AA004", "reason": "Grown elsewhere."}],
    }
    sites, notes = build.load_sites(entries, [], corrections, jobs=1)
    loaded = {entry["id"]: series for entry, series in sites}
    assert {first for first, _ in loaded["AA001"].values()} == {1800}
    assert loaded["AA002"]["T20A"][0] == 1818
    assert loaded["AA002"]["T21A"][0] == 1811
    assert all(len(widths) == 50 for _, widths in loaded["AA002"].values())
    assert sorted(loaded["AA003"]) == ["T31A", "T32A", "T33A"]
    assert notes == ["AA004 is left out: Grown elsewhere."]


def test_a_repeated_series_counts_once(archive):
    first, second = trees(1), trees(2)
    second["COPY"] = (1700, first["T10A"][1] * 3)
    entries = [archive("AA001", first), archive("AA002", second)]
    sites, notes = build.load_sites(entries, [], NO_CORRECTIONS, jobs=1)
    assert "COPY" not in sites[1][1]
    assert notes == ["AA002 COPY repeats AA001 T10A"]
    # The same holds for a group of sites that is read later.
    seen = {}
    build.load_sites(entries[:1], [], NO_CORRECTIONS, jobs=1, seen=seen)
    _, notes = build.load_sites(entries[1:], [], NO_CORRECTIONS, jobs=1, seen=seen)
    assert notes == ["AA002 COPY repeats AA001 T10A"]


def test_sites_with_the_same_trees_do_not_date_each_other(archive):
    """The copies are dropped, but the other trees of such a site come from the same stand."""
    series = [trees(number) for number in range(4)]
    series[1]["COPY 1"], series[2]["COPY 2"] = series[0]["T00A"], series[0]["T01A"]
    place = {"name": "", "latitude": 43.0, "longitude": -72.0}
    entries = [archive(f"AA00{number}", part) | place for number, part in enumerate(series)]
    sites = study.as_sites(*build.load_sites(entries, [], NO_CORRECTIONS, jobs=1))
    assert [site.same_trees for site in sites] == [{"AA000", "AA001", "AA002"}] * 3 + [set()]

    bank = World(seed=1).bank
    far = study.Site("X", "Far away", "TSCA", PLACE[0] - 9, PLACE[1], {}, frozenset({"X", "T003"}))
    left_out = [site.site_id for site, use in zip(bank.sites, far.references(bank), strict=True) if not use]
    assert left_out == ["T003"]


def test_a_changed_or_damaged_file_is_reported(archive, tmp_path):
    entry = archive("AA001", trees(1))
    empty = archive("AA002", {})
    (tmp_path / "aa002-rwl-noaa.txt").write_text(
        template := "## A_raw\ttotal ring width,,,\n", encoding="latin1"
    )
    empty["table_sha256"] = hashlib.sha256(template.encode()).hexdigest()
    sites, notes = build.load_sites([empty, entry], [], NO_CORRECTIONS, jobs=1)
    assert len(sites) == 1 and notes == ["AA002 is left out: cannot be read: the file has no ring widths"]

    (tmp_path / "aa001.rwl").write_text("something else", encoding="latin1")
    with pytest.raises(SystemExit, match="differs from the catalog"):
        build.load_sites([entry], [], NO_CORRECTIONS, jobs=1)


def test_observed_rings_keep_the_true_last_year():
    widths = np.array([0, 5, 0, 7, np.nan, 9, 4, 0, 0], dtype=float)
    cases = {
        case.kind: case for case in study.versions("whole", "A", 1900, widths, None, ("archive", "counted"))
    }
    assert {case.true_year for case in cases.values()} == {1906}
    np.testing.assert_array_equal(cases["whole, archive"].widths, [5, 0, 7, np.nan, 9, 4])
    np.testing.assert_array_equal(cases["whole, counted"].widths, [5, 7, np.nan, 9, 4])


def test_counting_errors_keep_the_total_width():
    rng = np.random.default_rng(3)
    widths = rng.uniform(0.5, 3.0, 20_000)
    observed = study.observe(widths, "miscounted", rng)
    assert observed.sum() == pytest.approx(widths.sum())
    changed = np.count_nonzero(~np.isin(observed, widths))
    # Each merged pair leaves one new value and each split ring leaves two.
    assert changed == pytest.approx(20_000 * (0.003 + 2 * 0.003), rel=0.2)


def test_a_sample_does_not_depend_on_its_neighbours():
    world = World(seed=3)
    series = {f"T{number}A": (1800, world.tree(1999, 200)) for number in range(4)}
    whole = study.Site("AA001", "Name", "TSCA", *PLACE, series)
    part = study.Site("AA001", "Name", "TSCA", *PLACE, dict(list(series.items())[2:]))
    everything = {(case.kind, case.series): case for case in study.sealed_cases(whole)}
    some = {(case.kind, case.series): case for case in study.sealed_cases(part)}
    assert len(everything) == 20 and len(some) == 10
    for key, case in some.items():
        np.testing.assert_array_equal(case.widths, everything[key].widths)
        assert case.true_year == everything[key].true_year


def test_simulated_timbers_carry_their_true_years():
    world = World(seed=3)
    series = {f"T{number}A": (1700, world.tree(1899, 200)) for number in range(12)}
    site = study.Site("AA001", "Name", "TSCA", *PLACE, series)
    timbers, truth = study.simulate(site, study.SCENARIOS["archive"], study.generator("AA001"))
    assert len(timbers) == 6 == len(truth)
    assert max(truth.values()) - min(truth.values()) <= 30
    for timber in timbers:
        last = truth[timber.name] - 1700
        np.testing.assert_array_equal(
            timber.widths, series[timber.name][1][last + 1 - len(timber.widths) : last + 1]
        )


@pytest.mark.parametrize(
    ("core", "tree"),
    [
        ("T10A", "T10"),
        ("BFM13AA1", "BFM13"),  # two cores of one tree in ME043
        ("BFM13BB2", "BFM13"),
        ("BP2SW", "BP2"),
        ("BP2N", "BP2"),
        ("093191", "09319"),
        ("2  61", "2  6"),
        ("NGR07a", "NGR07"),
    ],
)
def test_the_tree_of_a_core(core, tree):
    assert study.tree(core) == tree


def test_two_cores_of_one_tree_count_as_two_timbers_only_on_purpose():
    world = World(seed=3)
    series = {f"T{number:02d}{core}": (1700, world.tree(1899, 200)) for number in range(12) for core in "AB"}
    site = study.Site("AA001", "Name", "TSCA", *PLACE, series)
    for kind, trees in (("archive", 6), ("same-trees", 3)):
        timbers, _ = study.simulate(site, study.SCENARIOS[kind], study.generator("AA001"))
        assert len(timbers) == 6
        assert len({study.tree(timber.name) for timber in timbers}) == trees


def test_a_stranger_keeps_its_true_year():
    """A stranger may get its right date from the references. Only another year is wrong."""
    world = World(seed=3)
    series = {f"T{number}A": (1700, world.tree(1899, 200)) for number in range(12)}
    site = study.Site("AA001", "Name", "TSCA", *PLACE, series)
    far = {"S1A": (1801, np.append(world.tree(1999, 199), 0.0))}  # no ring in 2000
    study._start(world.bank, [site, study.Site("BB001", "Far", "TSCA", PLACE[0] - 6, PLACE[1], far)])
    timbers, truth = study.simulate(site, study.SCENARIOS["stranger"], study.generator("AA001"))
    assert (timbers[-1].name, truth["stranger"]) == ("stranger", 1999)
    np.testing.assert_array_equal(timbers[-1].widths, far["S1A"][1][-81:-1])


def rows(*claims) -> pd.DataFrame:
    keys = ("site", "status", "true_year", "year", "probability", "placement")
    data = pd.DataFrame([dict(zip(keys, claim, strict=True)) for claim in claims])
    data["range_first"], data["range_last"] = data.year - 1, data.year + 1
    whole = data.astype(dict.fromkeys(("true_year", "year", "range_first", "range_last"), "Int64"))
    return whole.assign(kind="whole, archive", series=[f"S{number}" for number in range(len(whole))])


def test_the_summary_counts_every_wrong_claim():
    summary = study.summarize(
        rows(
            ("A", "recommended", 1900, 1900, 0.995, 0.999),
            ("A", "recommended", 1900, 1901, 0.992, 0.999),
            ("B", "placed", 1900, 1902, 0.60, 0.991),
            ("B", "placed", 1900, 1950, 0.60, 0.991),
            ("C", "undated", 1900, 1900, 0.10, 0.20),
            ("C", "recommended", None, 1900, 0.999, 0.999),  # a control
        )
    )
    assert summary["exact"] == pytest.approx(2 / 6, abs=1e-4)
    exact, near = summary["recommended"], summary["placed"]
    assert (exact["claims"], exact["wrong"], exact["sites"], exact["sites_with_a_wrong_claim"]) == (
        3,
        2,
        2,
        2,
    )
    assert (near["claims"], near["wrong"]) == (5, 2)
    assert summary["range_covers"] == pytest.approx(3 / 5)


def test_the_bound_is_the_exact_binomial_one():
    # With no error among 299 claims, a true rate below 99 % is excluded at 95 %.
    assert study.lower_bound(299, 299) == pytest.approx(0.05 ** (1 / 299), abs=1e-4)
    assert study.lower_bound(298, 298) < 0.99 <= study.lower_bound(299, 299)
    assert study.lower_bound(0, 10) == 0.0


def test_contested_dates_need_evidence_from_the_archive_itself():
    world = World(seed=5)
    series = {f"S{number}": (1700, world.tree(1899, 200)) for number in range(8)}
    series["S3"] = (1702, series["S3"][1])  # filed two years late
    study._start(world.bank, [])
    site = study.Site("A", "Name", "TSCA", *PLACE, series)
    claims = [("A", "recommended", 1899, 1899, 0.999, 0.999)] * 8
    claims[3] = ("A", "recommended", 1901, 1899, 0.999, 0.999)
    claims[5] = ("A", "recommended", 1899, 1897, 0.999, 0.999)  # a plain error of the engine
    assert study.contested([site], rows(*claims)) == {("A", "S3"): -2}
    # All trees filed one year early: the audit finds the site, also without a claim.
    early = {name: (first - 1, widths) for name, (first, widths) in series.items() if name != "S3"}
    undated = rows(("A", "undated", 1899, 1898, 0.4, 0.4))
    doubts = study.contested([study.Site("A", "Name", "TSCA", *PLACE, early)], undated)
    assert doubts == {("A", None): 1}
    assert study.without(undated, doubts).empty


def test_the_sealed_sites_open_only_under_the_frozen_protocol(tmp_path, monkeypatch):
    world = World(seed=1)
    monkeypatch.setattr(study, "RESULTS", tmp_path)
    monkeypatch.setattr(study, "sealed_sites", lambda jobs: pytest.fail("The sealed files were read."))
    frozen = {"bank": world.bank.fingerprint, "files": study.frozen_files()}
    for change in ({"bank": "another"}, {"files": frozen["files"] | {"scripts/validate_network.py": "0"}}):
        monkeypatch.setattr(study, "read", lambda name, change=change: frozen | change)
        with pytest.raises(SystemExit, match="frozen protocol"):
            study.sealed(world.bank, 1)
