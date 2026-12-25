"""The blind test can run only once, so its script must work the first time and leave a trace."""

import json
from dataclasses import replace

import blind_test as blind
import build_network_bank as build
import pandas as pd
import pytest
import validate_network as study

from tests.dating_world import PLACE, World


def with_investigators(world: World) -> World:
    """Two groups worked on the references. Their names fall into different halves."""
    for number, site in enumerate(world.bank.sites):
        object.__setattr__(site, "investigators", ("Smith", "Jones")[number // 2 % 2])
    return world


@pytest.fixture
def world():
    return with_investigators(World(seed=5))


def forest(world, code="AA001", *, first=1700, count=9, **changes) -> study.Site:
    """A test site. Every tree has two cores' worth of rings, so it gives two or more pieces."""
    series = {f"T{number}A": (first, world.tree(first + 199, 200)) for number in range(count)}
    return replace(study.Site(code, "Name", "TSCA", *PLACE, series), **changes)


@pytest.fixture
def project(tmp_path, monkeypatch, world):
    """A project folder with a clean version history, a protocol and two sealed sites."""
    (tmp_path / "engine.py").write_text("SETTING = 1\n")
    history = {"ls-files": "engine.py", "status": "", "rev-parse": "0123abc"}
    monkeypatch.setattr(blind, "git", lambda command, *_: history[command])
    monkeypatch.setattr(blind, "ROOT", tmp_path)
    monkeypatch.setattr(blind, "PROTOCOL", tmp_path / "protocol.json")
    monkeypatch.setattr(blind, "BLIND_LOG", tmp_path / "results/sealed-log.jsonl")
    monkeypatch.setattr(build, "NETWORK", tmp_path)
    monkeypatch.setattr(study, "RESULTS", tmp_path / "results")
    monkeypatch.setattr(blind, "sealed_families", lambda: [["aa001"], ["bb001", "bb002"]])
    sites = [forest(world), forest(world, "BB001", first=1790, count=4)]
    monkeypatch.setattr(blind, "sealed_sites", lambda jobs: (sites, ["BB002 is left out: 2 usable series"]))
    return tmp_path


def test_the_sealed_sites_follow_from_names_and_places():
    families = blind.sealed_families()
    assert len(families) == 36
    assert sorted(code for codes in families for code in codes) == sorted(build.read("sealed.json"))


def test_the_protocol_is_written_once_and_from_a_clean_state(project, world, monkeypatch):
    blind.freeze(world.bank)
    protocol = json.loads((project / "protocol.json").read_text())
    assert protocol["state"]["bank"] == world.bank.fingerprint
    assert protocol["state"]["files"].keys() == {"engine.py"}
    with pytest.raises(SystemExit, match="only once"):
        blind.freeze(world.bank)
    (project / "protocol.json").rename(project / "old.json")
    monkeypatch.setattr(blind, "git", lambda command, *_: " M engine.py")
    with pytest.raises(SystemExit, match="Commit or remove"):
        blind.freeze(world.bank)


def test_nothing_is_read_after_a_change(project, world, monkeypatch):
    monkeypatch.setattr(blind, "sealed_sites", lambda jobs: pytest.fail("The sealed files were read."))
    with pytest.raises(SystemExit, match="no protocol"):
        blind.run(world.bank, 1)
    blind.freeze(world.bank)
    with pytest.raises(SystemExit, match="protocol: bank$"):
        blind.run(World(seed=6).bank, 1)
    (project / "engine.py").write_text("SETTING = 2\n")
    with pytest.raises(SystemExit, match=r"protocol: engine\.py$"):
        blind.run(world.bank, 1)
    assert not blind.BLIND_LOG.exists()


def test_a_run_goes_on_after_a_crash_and_is_never_scored_twice(project, world, monkeypatch, capsys):
    blind.freeze(world.bank)
    buildings = study.run_buildings
    monkeypatch.setattr(study, "run_buildings", lambda *_, **__: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        blind.run(world.bank, 2)
    first = blind.path_of("sealed").read_bytes()

    monkeypatch.setattr(study, "run_buildings", buildings)
    samples = study.run
    monkeypatch.setattr(study, "run", lambda *_, **__: pytest.fail("The samples were scored again."))
    blind.run(world.bank, 2)
    assert blind.path_of("sealed").read_bytes() == first
    assert [entry["event"] for entry in blind.events()] == ["started", "continued", "finished"]
    assert len({entry["protocol"] for entry in blind.events()[:2]}) == 1

    # The report comes from the saved files alone.
    sealed = blind.sealed_sites
    monkeypatch.setattr(blind, "sealed_sites", lambda jobs: pytest.fail("The sealed files were read."))
    summary = json.loads(json.dumps(blind.report()))
    main = summary["main"]
    assert summary["sites"] == 2 and summary["families"] == 2 and summary["series"] == 13
    assert summary["notes"] == ["BB002 is left out: 2 usable series"]
    assert main["samples"] == summary["controls"]["controls"] >= 13
    assert main["recommended"]["claims"] > 0 and main["recommended"]["wrong"] == 0
    assert "claims were right" in summary["verdict"]["recommended"]
    assert summary["by_kind"].keys() == {
        "whole, archive",
        "whole, counted",
        "piece, archive",
        "piece, counted",
        "piece, miscounted",
        "piece, automatic",
        "control, reversed",
    }
    assert summary["buildings"].keys() == {"archive", "counted", "miscounted"}
    assert {row["site"] for row in summary["no_building"]} == {"BB001"}

    # A later run compares and changes nothing.
    monkeypatch.setattr(blind, "sealed_sites", sealed)
    monkeypatch.setattr(study, "run", samples)
    capsys.readouterr()
    blind.run(world.bank, 2)
    assert capsys.readouterr().out == "sealed: as published\nsealed-buildings: as published\n"

    # Other predictions or another engine show.
    files = {path: path.read_bytes() for path in (project / "results").iterdir()}
    others = [forest(World(seed=5)), forest(World(seed=5), "BB001", first=1790, count=4)]
    monkeypatch.setattr(blind, "sealed_sites", lambda jobs: (others, []))
    (project / "engine.py").write_text("SETTING = 2\n")
    with pytest.raises(SystemExit) as stop:
        blind.run(world.bank, 2)
    assert stop.value.code == 1
    out = capsys.readouterr().out
    assert "changed since the freeze: engine.py" in out and "sealed: DIFFERS" in out
    assert files == {path: path.read_bytes() for path in (project / "results").iterdir()}


def test_archive_dates_are_corrected_only_on_evidence_from_the_archive(world):
    study._start(world.bank, [])
    site = forest(world, count=8)
    site.series["T3A"] = (1702, site.series["T3A"][1])  # filed two years late
    dates = study.framed(blind.check_dates(site), ())
    wrong = dates[dates.wrong]
    assert set(wrong.series) == {"T3A"} and set(wrong["shift"]) == {-2}
    assert set(wrong.part) == {"whole", "piece"}

    # All trees filed one year early: both halves of the references see it.
    early = replace(site, series={name: (first - 1, w) for name, (first, w) in site.series.items()})
    dates = study.framed(blind.check_dates(early), ())
    whole = dates[dates.part == "site"].iloc[0]
    assert whole.wrong and whole["shift"] == 1

    # One group of references alone cannot overrule the archive.
    alone = World(seed=5)
    study._start(alone.bank, [])
    doubt = study.framed(blind.check_dates(early), ())
    doubt = doubt[doubt.part == "site"].iloc[0]
    assert doubt["shift"] == 1 and not doubt.wrong

    rows = study.framed(
        [
            {"kind": "whole, counted", "site": "AA001", "series": "T1A", "true_year": 1898},
            {"kind": "whole, counted", "site": "AA001", "series": "T3A", "true_year": 1900},
            {"kind": "archive", "site": "AA001", "series": "T3A", "true_year": 1850},
            {"kind": "whole, counted", "site": "BB001", "series": "T3A", "true_year": 1900},
            {"kind": "control, reversed", "site": "AA001", "series": "T1A", "true_year": None},
        ]
    )
    moved = blind.correct(rows, dates).true_year
    assert moved[:4].tolist() == [1899, 1899, 1849, 1900] and pd.isna(moved[4])


def test_the_report_uses_the_prescribed_sentences():
    def result(claims, wrong):
        return {"claims": claims, "wrong": wrong, "right_at_least": study.lower_bound(claims - wrong, claims)}

    assert blind.verdict(result(0, 0), result(0, 0)) == "The engine made no such claim."
    assert blind.verdict(result(300, 0), result(300, 0)).startswith("Shown: 300 of 300")
    assert blind.verdict(result(200, 2), result(200, 2)).startswith("Met, but not proven: 198 of 200")
    missed = blind.verdict(result(200, 6), result(200, 1))
    assert missed.startswith("Missed: 194 of 200") and missed.endswith("199 of 200 were right.")
    assert blind.verdict(result(200, 6), result(200, 5)).endswith("goal of 99 %.")


def test_claims_about_controls_count_against_the_engine():
    status = {"main": ["recommended"] * 8 + ["undated"] * 2, "control": ["placed"] + ["undated"] * 9}
    main = pd.DataFrame({"status": status["main"], "year": 1900, "true_year": [1901] + [1900] * 9})
    control = pd.DataFrame({"status": status["control"], "year": 1900, "true_year": pd.NA})
    found = blind.against_controls(
        main.astype({"true_year": "Int64"}), control.astype({"true_year": "Int64"})
    )
    assert found["claims"] == 1 and not found["within_limit"]
    assert found["right_if_half_were_controls"] == pytest.approx(0.7 / 0.9, abs=1e-4)
