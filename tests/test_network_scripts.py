"""The scripts that build and test the reference bank must not flatter the engine."""

import hashlib
from dataclasses import replace
from types import SimpleNamespace

import build_network_bank as build
import numpy as np
import pandas as pd
import plot_network_results
import pytest
import validate_network as study

from dendro.dating import ReferenceBank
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


def test_every_series_that_is_left_out_is_named(archive):
    rng = np.random.default_rng(3)
    short, old = (1801, rng.integers(20, 300, 15)), (880, rng.integers(20, 300, 60))
    entry = archive("AA001", trees(1) | {"SHORT": short, "OLD": old})
    sites, notes = build.load_sites([entry], [], NO_CORRECTIONS, jobs=1)
    assert sorted(sites[0][1]) == ["T10A", "T11A", "T12A", "T13A"]
    assert "AA001 SHORT is left out: 15 rings" in notes
    assert "AA001 OLD is left out: its years are 880 to 939" in notes


def test_the_sealed_files_stay_closed_until_the_result_is_published(tmp_path, monkeypatch):
    monkeypatch.setattr(build, "BLIND_LOG", tmp_path / "log.jsonl")
    monkeypatch.setattr(build, "load_sites", lambda *_, **__: pytest.fail("The files were read."))
    for command in ("build", "audit"):
        monkeypatch.setattr("sys.argv", ["build_network_bank.py", command])
        with pytest.raises(SystemExit, match="not published yet"):
            build.main()
    (tmp_path / "log.jsonl").write_text('{"event": "started"}\n')
    assert not build.published()
    (tmp_path / "log.jsonl").write_text('{"event": "started"}\n{"event": "finished"}\n')
    assert build.published()


def test_a_bank_with_a_test_site_is_refused():
    bank = World(seed=1).bank
    build.check_held_out(bank)
    for code in ("RI002", "NJ008", "HF411-QURU"):
        sites = [replace(bank.sites[0], site_id=code), *bank.sites[1:]]
        wrong = ReferenceBank(sites, bank.index, bank.depth, bank.coherence)
        with pytest.raises(SystemExit, match=code):
            build.check_held_out(wrong)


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
        case.kind: case for case in study.versions("whole", "A", 1900, widths, chosen=("archive", "counted"))
    }
    assert {case.true_year for case in cases.values()} == {1906}
    np.testing.assert_array_equal(cases["whole, archive"].widths, [5, 0, 7, np.nan, 9, 4])
    np.testing.assert_array_equal(cases["whole, counted"].widths, [5, 7, np.nan, 9, 4])


def test_counting_errors_keep_the_total_width():
    rng = np.random.default_rng(3)
    widths = rng.uniform(0.5, 3.0, 20_000)
    changed = []
    for _ in range(40):
        observed = study.observe(widths, "miscounted", rng)
        assert observed.sum() == pytest.approx(widths.sum())
        changed.append(np.count_nonzero(~np.isin(observed, widths)))
    # In 3 of 10 samples, a merged pair leaves one new value and a split ring leaves two.
    spoiled = [count for count in changed if count]
    assert 4 <= len(spoiled) <= 20
    assert np.mean(spoiled) == pytest.approx(20_000 * (0.006 + 2 * 0.004), rel=0.1)


@pytest.mark.parametrize(("missed", "rings"), [(True, 59), (False, 61)])
def test_an_error_near_the_bark_changes_one_of_the_last_ten_rings(missed, rings):
    true = np.arange(1.0, 61.0)
    for seed in range(200):
        counted = study.miscount(true, missed, np.random.default_rng(seed))
        assert len(counted) == rings
        assert counted.sum() == pytest.approx(true.sum())
        assert np.array_equal(counted[:50], true[:50])


def test_pieces_use_every_ring_at_most_once():
    widths = np.arange(1, 341, dtype=float)
    found = list(study.pieces(1600, widths, np.random.default_rng(1)))
    rings = np.concatenate([piece for _, piece in found])
    assert len(found) >= 2 and len(rings) == len(set(rings)) > 340 - study.SHORTEST
    for first, piece in found:
        assert study.SHORTEST <= len(piece) <= study.LONGEST
        assert piece[0] == first - 1600 + 1
    assert found[0][0] + len(found[0][1]) == 1940  # the first piece reaches the bark
    assert not list(study.pieces(1600, widths[:49], np.random.default_rng(1)))


def test_a_sample_does_not_depend_on_its_neighbours():
    world = World(seed=3)
    series = {f"T{number}A": (1800, world.tree(1999, 200)) for number in range(4)}
    whole = study.Site("AA001", "Name", "TSCA", *PLACE, series)
    part = replace(whole, series=dict(list(series.items())[2:]))
    everything, some = (
        {(case.kind, case.series, case.true_year, len(case.widths)): case for case in study.piece_cases(site)}
        for site in (whole, part)
    )
    assert len(everything) > len(some) > 0
    for key, case in some.items():
        np.testing.assert_array_equal(case.widths, everything[key].widths)


def test_a_broken_sample_does_not_stop_the_others(monkeypatch):
    world = World(seed=3)
    monkeypatch.setattr(study, "_bank", world.bank, raising=False)
    study.model_for.cache_clear()
    series = {"GOOD": (1850, world.tree(1999, 150)), "SHORT": (1990, np.ones(8))}
    site = study.Site("AA001", "Name", "TSCA", *PLACE, series)
    rows = study.framed(study.score((site, study.whole_cases, 0.0)))
    assert rows.set_index(["series", "kind"]).status["SHORT", "whole, counted"] == "refused"
    real = study.date_series

    def broken(widths, **options):
        if options["ring_count"] == "verified":
            raise RuntimeError("broken")
        return real(widths, **options)

    monkeypatch.setattr(study, "date_series", broken)
    rows = study.framed(study.score((site, study.whole_cases, 0.0))).set_index(["series", "kind"])
    assert rows.status["GOOD", "whole, archive"] == "failed"
    assert "broken" in rows.problem["GOOD", "whole, archive"]
    assert rows.year["GOOD", "whole, counted"] == 1999
    assert study.summarize(rows.reset_index())["failed"] == 2


def test_simulated_timbers_carry_their_true_years():
    world = World(seed=3)
    series = {f"T{number}A": (1700, world.tree(1899, 200)) for number in range(12)}
    site = study.Site("AA001", "Name", "TSCA", *PLACE, series)
    timbers, truth, _, reason = study.simulate(site, study.SCENARIOS["archive"], study.generator("AA001"))
    assert len(timbers) == 6 == len(truth) and not reason
    assert max(truth.values()) - min(truth.values()) <= 30
    for timber in timbers:
        last = truth[timber.name] - 1700
        np.testing.assert_array_equal(
            timber.widths, series[timber.name][1][last + 1 - len(timber.widths) : last + 1]
        )


@pytest.mark.parametrize(
    ("cores", "trees"),
    [
        (["T10A", "T10B", "T11A"], ["T10", "T10", "T11"]),
        (["BFM13AA1", "BFM13BB2"], ["BFM13", "BFM13"]),  # two cores of one tree in ME043
        (["BP2SW", "BP2N", "AB05NE"], ["BP2", "BP2", "AB05"]),
        (["093191", "093192", "093201"], ["09319", "09319", "09320"]),
        (["2  61", "2  62", "2  71"], ["2  6", "2  6", "2  7"]),
        (["AB01", "AB02", "AB09", "AB10"], ["AB01", "AB02", "AB09", "AB10"]),
        (["OLDA", "OLDB", "NEWA"], ["OLD", "OLD", "NEW"]),
        (["bmd1a1", "bmd1a2", "bmd1b"], ["BMD1", "BMD1", "BMD1"]),
        (["HF612B", "hf612a", "hf615b"], ["HF612", "HF612", "HF615"]),  # MA021
    ],
)
def test_the_trees_of_the_cores_of_a_site(cores, trees):
    assert list(study.trees(cores).values()) == trees


def test_two_cores_of_one_tree_count_as_two_timbers_only_on_purpose():
    world = World(seed=3)
    series = {f"T{number:02d}{core}": (1700, world.tree(1899, 200)) for number in range(12) for core in "AB"}
    site = study.Site("AA001", "Name", "TSCA", *PLACE, series)
    for kind, count in (("archive", 6), ("two timbers per tree", 3)):
        timbers, *_ = study.simulate(site, study.SCENARIOS[kind], study.generator("AA001"))
        assert len(timbers) == 6
        assert len(set(study.trees([timber.name for timber in timbers]).values())) == count


def test_a_site_that_cannot_give_a_building_says_why():
    world = World(seed=3)
    few = {f"T{number}A": (1700, world.tree(1899, 200)) for number in range(5)}
    apart = {f"T{number}A": (1700 + 20 * number, world.tree(1779 + 20 * number, 80)) for number in range(12)}
    for series, expected in ((few, "only 5 suitable trees"), (apart, "the trees share fewer than 50 years")):
        site = study.Site("AA001", "Name", "TSCA", *PLACE, series)
        timbers, _, _, reason = study.simulate(site, study.SCENARIOS["archive"], study.generator("AA001"))
        assert not timbers and reason == expected


def test_a_real_building_gives_one_timber_per_tree():
    world = World(seed=3)
    series = {
        "T1A": (1700, world.tree(1779, 80)),
        "T1B": (1690, world.tree(1779, 90)),
        "T2": (1700, np.append(world.tree(1779, 80), 0.0)),
        "T3A": (1760, world.tree(1779, 20)),
    }
    site = study.Site("AA001", "Name", "TSCA", *PLACE, series)
    timbers, truth, _, reason = study.house(site, study.SCENARIOS["counted"])
    assert [timber.name for timber in timbers] == ["T1B", "T2"] and not reason
    assert truth == {"T1B": 1779, "T2": 1779}


def test_two_species_come_from_two_sites_and_both_are_left_out():
    world = World(seed=3)
    here = study.Site(
        "AA001", "Name", "TSCA", *PLACE, {f"T{n}A": (1700, world.tree(1899, 200)) for n in range(6)}
    )
    near = replace(here, id="BB001", name="Other", species="QUAL", latitude=PLACE[0] + 0.3)
    far = replace(here, id="CC001", name="Third", species="PIST", latitude=PLACE[0] + 3)
    study._start(world.bank, [here, near, far])
    timbers, truth, sources, _ = study.simulate(here, study.SCENARIOS["two species"], study.generator("A"))
    assert sorted(timber.species for timber in timbers) == ["QUAL"] * 3 + ["TSCA"] * 3
    assert sources == [here, near]
    assert sum(name.startswith("BB001 ") for name in truth) == 3


def test_a_stranger_keeps_its_true_year():
    """A stranger may get its right date from the references. Only another year is wrong."""
    world = World(seed=3)
    series = {f"T{number}A": (1700, world.tree(1899, 200)) for number in range(12)}
    site = study.Site("AA001", "Name", "TSCA", *PLACE, series)
    far = {"S1A": (1801, np.append(world.tree(1999, 199), 0.0))}  # no ring in 2000
    study._start(world.bank, [site, study.Site("BB001", "Far", "TSCA", PLACE[0] - 6, PLACE[1], far)])
    timbers, truth, sources, _ = study.simulate(
        site, study.SCENARIOS["one stranger"], study.generator("AA001")
    )
    assert (timbers[-1].name, truth["stranger"]) == ("stranger", 1999)
    assert [source.id for source in sources] == ["AA001", "BB001"]
    np.testing.assert_array_equal(timbers[-1].widths, far["S1A"][1][-81:-1])


def test_one_core_and_two_cores_carry_their_true_years():
    world, rng = World(seed=1), np.random.default_rng(1)
    widths = world.tree(1899, 200)
    cores = {name: (1700, np.round(widths * rng.normal(1, 0.05, 200), 3)) for name in ("T1A", "T1B", "T2A")}
    for name in ("T1A", "T1B"):
        cores[name][1][rng.random(200) < 0.1] = 0  # absent rings, which nobody counts
    cases = list(study.radius_cases(study.Site("AA001", "Name", "TSCA", *PLACE, cores)))
    assert [case.kind for case in cases] == [
        f"{rings} rings, {kind}" for rings in study.CORE_LENGTHS for kind in ("one core", "two cores")
    ]
    assert {case.series for case in cases} == {"T1A"}  # The other tree has one core only.
    for one, two in zip(cases[::2], cases[1::2], strict=True):
        assert one.widths[-1] == cores["T1A"][1][one.true_year - 1700]
        assert one.true_year <= two.true_year <= one.true_year + 3
        assert (one.widths > 0).all() and len(two.widths) >= len(one.widths)
        assert one.options["ring_count"] == "reviewed"


def test_a_search_holds_all_true_years_or_none():
    rng, years = np.random.default_rng(1), [1770, 1781, 1799]
    for _ in range(200):
        first, last = study.window(years, "right", rng)
        assert last - first == 149 and first <= 1770 and last >= 1799
        first, last = study.window(years, "wrong", rng)
        assert last - first == 149
        assert 10 <= first - 1799 <= 50 or 10 <= 1770 - last <= 50
    # No search ends in the future.
    assert all(study.window([1990], "wrong", rng)[1] < 1990 for _ in range(50))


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
    assert (exact["claims"], exact["wrong"]) == (3, 2)
    assert exact["by_site"] == {"claims": 2, "wrong": 2, "right_at_least": 0.0}
    # Each status counts alone. Good claims of an exact year must not hide bad ones of a placement.
    assert (near["claims"], near["wrong"]) == (2, 1)
    assert summary["range_covers"] == pytest.approx(3 / 5)


def test_both_engines_answer_the_same_questions(monkeypatch):
    world = World(seed=5)
    codes = ["CT001", *(f"XX{number:03d}" for number in range(1, 10))]
    sites = [replace(site, site_id=code) for site, code in zip(world.bank.sites, codes, strict=True)]
    bank = ReferenceBank(sites, world.bank.index, world.bank.depth, world.bank.coherence)
    site = study.Site("HF409", "Plot", "TSCA", *PLACE, {"NRP1001e": (1853, world.tree(2013, 161))})
    monkeypatch.setattr(study, "external_sites", lambda: [site])
    used = []

    def run(sites, cases, references, jobs):
        used.append([item.site_id for item in references.sites])
        study._start(references, sites)
        return study.framed(study.score((site, cases, 0.0)))

    monkeypatch.setattr(study, "run", run)
    rows, summary = study.study_classic(SimpleNamespace(every=1, jobs=1), bank)
    assert used == [["CT001"], codes]
    old, few, all_sites = summary
    assert (old, few, all_sites) == (
        "classic engine, 151 sites",
        "network engine, 1 sites",
        "network engine, 10 sites",
    )
    pair = rows[rows.series == "NRP1001e"].set_index("kind")
    assert set(pair.true_year) == {2013} and set(pair.index) == set(summary)
    assert (pair.year[old], pair.status[old]) == (1970, "candidate")
    assert summary[old]["recommended"]["expected_wrong"] is None


def test_the_bound_is_the_exact_binomial_one():
    # With no error among 299 claims, a true rate below 99 % is excluded at 95 %.
    assert study.lower_bound(299, 299) == pytest.approx(0.05 ** (1 / 299), abs=1e-4)
    assert study.lower_bound(298, 298) < 0.99 <= study.lower_bound(299, 299)
    assert study.lower_bound(0, 10) == 0.0


def test_the_figures_are_drawn_from_the_saved_pieces_and_stay_the_same(tmp_path):
    rng = np.random.default_rng(1)
    rows = [
        {
            "kind": kind,
            "rings": int(rng.integers(50, 151)),
            "true_year": 1800,
            "year": 1800 + int(rng.random() < 0.2),
            "status": str(rng.choice(["recommended", "placed", "candidate", "undated"])),
            "probability": float(rng.random()),
            "problem": None,
        }
        for kind in ("piece, counted", "piece, miscounted")
        for _ in range(200)
    ]
    figures = []
    for run in ("first", "second"):
        (tmp_path / run).mkdir()
        pd.DataFrame(rows).to_csv(tmp_path / run / "pieces.csv", index=False)
        plot_network_results.main(tmp_path / run)
        figures.append([(tmp_path / run / f"{name}.svg").read_bytes() for name in ("length", "probability")])
    assert figures[0] == figures[1]
    assert all(b"<svg" in figure for figure in figures[0])
