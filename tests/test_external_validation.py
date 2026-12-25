"""Offline assertions for the frozen external tree-ring study."""

import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import validate_external as study


def test_catalog_and_selection_are_locked_to_the_release():
    catalog = json.loads((study.STUDY / "collections.json").read_bytes())
    lock = json.loads((study.STUDY / "selection.json").read_bytes())
    assert study.digest(json.dumps(catalog, sort_keys=True).encode()) == lock["catalog_sha256"]
    assert sum(lock["by_study"].values()) == lock["selected"] == 1634
    assert lock["history"]["collisions"] == []
    assert len(lock["duplicate_ids"]) == 39
    index = study.load_reference(catalog)
    assert len(index.entries) == 165
    ids = {entry.site_id for entry in index.entries}
    assert all(set(codes) <= ids for codes in catalog["shared_publications"].values())
    with pytest.raises(ValueError, match="frozen baseline"):
        study.load_reference({**catalog, "policy": "next_release"})
    catalog["studies"][0]["url"] = index.entries[0].provenance_url
    with pytest.raises(ValueError, match="overlap"):
        study.load_reference(catalog)


def test_changed_archive_bytes_are_rejected(tmp_path, monkeypatch):
    item = {"url": "https://example.org/sample.rwl", "sha256": study.digest(b"original")}
    path = tmp_path / "sample.rwl"
    with pytest.raises(FileNotFoundError):
        study.asset(item, tmp_path, False)
    monkeypatch.setattr(
        study.requests,
        "get",
        lambda *a, **kw: SimpleNamespace(content=b"revised", raise_for_status=lambda: None),
    )
    with pytest.raises(ValueError, match="changed"):
        study.asset(item, tmp_path, True)
    assert not path.exists()
    path.write_bytes(b"original")
    assert study.asset(item, tmp_path, False) == path
    path.write_bytes(b"revised")
    with pytest.raises(ValueError, match="Checksum"):
        study.asset(item, tmp_path, True)


def test_overlap_screen_finds_trimmed_reversed_rescaled_sequences_and_preserves_gaps():
    raw = np.arange(1, 101, dtype=float)
    raw[22] = np.nan
    part = np.nan_to_num(raw[10:40])[::-1] / 100
    assert study.signatures(part) & study.signatures(raw)
    assert not study.signatures(part[:-1])
    assert not study.signatures(np.ones(90))
    part[4] += 0.01
    assert not study.signatures(part) & study.signatures(raw)


def test_field_matching_requires_one_core_and_concordant_measured_years(tmp_path):
    trees, cores, rings = [tmp_path / name for name in ("trees.csv", "cores.csv", "rings.csv")]
    trees.write_text("Site,Tree.Number,Species,date,Status\nPS1,2,TSCA,2014-07-21,Li\n")
    cores.write_text(
        "site,tree,core,species,meas_inner,meas_outer\nPS1,2,n,TSCA,2011,2013\nPS1,2,s,TSCA,2011,2014\n"
    )
    rings.write_text(
        "core,species,type,year,rw\n"
        "PS1002n,NA,rwl,2011,1\nPS1002n,TSCA,ewr,2011,0.5\n"
        "PS1002n,TSCA,rwl,2011,1\nPS1002n,TSCA,rwl,2012,0\nPS1002n,TSCA,rwl,2013,2\n"
        "PS1002s,TSCA,rwl,2011,1\nPS1002s,TSCA,rwl,2012,2\nPS1002s,TSCA,rwl,2013,3\n"
    )
    rejected = Counter()
    [sample] = study.living_samples({"id": "HF410"}, trees, cores, rings, rejected)
    assert (sample.end, sample.tree) == (2013, "PS1-2")
    assert list(sample.widths) == [1, 0, 2]
    assert rejected == {"measured_span_disagrees": 1}


def test_replicates_must_share_endpoint_taxon_and_source_and_have_positive_widths():
    def sample(code, name="HF409", species="TSCA", end=2013, gap=False):
        values = np.arange(1, 101, dtype=float)
        if gap:
            values[-3] = 0
        return study.Sample(name, str(code), species, end, values)

    members = [sample(i) for i in range(7)]
    members += [sample(7, end=2014), sample(8, species="PIST"), sample(9, name="HF411"), sample(10, gap=True)]
    groups = list(study.triples(members, 50))
    assert [[s.series for s in group] for group in groups] == [["0", "1", "2"], ["3", "4", "5"]]
    assert not list(study.triples(members, 150))


def test_matcher_cannot_see_target_year_or_source(monkeypatch):
    def record(matcher, values, **kwargs):
        assert kwargs == {
            "sample_name": "unknown",
            "era_start": 1500,
            "era_end": 2050,
            "orientation": "auto",
            "has_bark_edge": False,
            "top_n": 10,
            "min_overlap": 30,
            "species_filter": None,
        }
        return SimpleNamespace(best_candidate=None, status="inconclusive")

    monkeypatch.setattr(study, "analyze_sample", record)
    assert study.predict(None, np.ones(50))["year"] is None


def test_abstentions_and_wrong_recommendations_stay_in_the_denominator():
    rows = [
        {"expected": 1800, "known_year": 1800, "known_status": "recommended"},
        {"expected": 1800, "known_year": 1801, "known_status": "recommended"},
        {"expected": 1800, "known_year": 1750, "known_status": "ranked"},
        {"expected": 1800, "known_year": None, "known_status": "inconclusive"},
    ]
    assert study.metrics(rows, "known") == {
        "cases": 4,
        "candidates": 3,
        "exact": 1,
        "within_two": 2,
        "off_by_50_or_more": 1,
        "recommended": 2,
        "recommended_exact": 1,
    }


def test_exported_measurements_are_blind_and_can_be_loaded_by_the_cli(tmp_path):
    import csv
    import zipfile

    from dendro.reference.measurements import load_measurement_values

    sample = study.Sample("NJ008", "WGx09a", "QUSP", 1779, np.array([1.23, 0, 0.789]))
    study.export_samples([sample], tmp_path)
    with (tmp_path / "answer-key.csv").open() as stream:
        [label] = csv.DictReader(stream)
    assert label["outer_ring_year"] == "1779"
    csv_path = tmp_path / "samples" / label["file"]
    assert csv_path.read_text().splitlines() == ["ring_index,width_mm", "1,1.23", "2,0.0", "3,0.789"]
    np.testing.assert_allclose(load_measurement_values(csv_path), sample.widths)
    with zipfile.ZipFile(tmp_path / "external-samples.zip") as archive:
        assert archive.read(f"samples/{label['file']}") == csv_path.read_bytes()
        assert archive.testzip() is None


def test_published_metrics_recompute_from_all_individual_and_pooled_predictions():
    import pandas as pd

    root = study.ROOT / "docs/validation/external-v1"
    predictions = pd.read_csv(root / "predictions.csv")
    triples = pd.read_csv(root / "replicates.csv")
    reported = json.loads((root / "results.json").read_bytes())
    assert not predictions.duplicated(["study", "series"]).any()
    living = predictions[predictions.cohort == "living"]
    assert living.tree.notna().all() and not living.duplicated(["study", "tree"]).any()
    assert len(predictions) == 1634 and len(triples) == 884
    for key, values in study.summarize(predictions.to_dict("records"), triples.to_dict("records")).items():
        assert values == reported[key]
    assert set(predictions.study) == set(
        json.loads((study.STUDY / "selection.json").read_bytes())["by_study"]
    )


@pytest.mark.parametrize("corrected", [False, True])
def test_parallel_study_keeps_triples_across_batch_boundaries_and_exact_predictions(corrected):
    catalog = json.loads((study.STUDY / "collections.json").read_bytes())
    index = study.load_reference(catalog, corrected=corrected)
    rng = np.random.default_rng(421)
    # The last triple straddles the eight-sample work boundary. NJ006 also
    # exercises the reduced reference index for shared publications.
    samples = [
        study.Sample("NJ006", f"core-{i}", "QURU", 1999, rng.uniform(0.1, 2, 105))
        for i in reversed(range(9))
    ]
    serial = study.score_study(samples, catalog, index, 1)
    parallel = study.score_study(samples, catalog, index, 2)
    assert parallel == serial
    rows, pooled = parallel
    assert len(rows) == 9 and all(row["omitted"] > 0 for row in rows)
    assert [group["length"] for group in pooled] == [50] * 3 + [100] * 3
    assert [pooled[-1][f"id_{key}"] for key in "abc"] == ["core-2", "core-1", "core-0"]


def test_harvard_maple_crosswalk_is_collection_specific_and_leaves_source_lock_untouched():
    from dendro.reference.downloader import NORTHEAST_SPECIES

    samples = [
        study.Sample(source, "maple", code, 2014, np.arange(1, 101))
        for source, code in (("HF409", "ACSA"), ("NY052", "ACSA"), ("HF409", "ACRU"), ("PA018", "ACSH"))
    ]
    before = study.selection_digest(samples)
    corrected = study.harmonize_species(samples)
    assert [s.species for s in corrected] == ["ACSH", "ACSA", "ACRU", "ACSH"]
    assert study.selection_digest(samples) == before != study.selection_digest(corrected)
    assert all(orig.widths is new.widths for orig, new in zip(samples, corrected, strict=True))
    assert "Acer saccharinum" in NORTHEAST_SPECIES["ACSA"]
    assert "Acer saccharum" in NORTHEAST_SPECIES["ACSH"]


def test_corrected_snapshot_agrees_with_audit_and_offline_migration():
    import csv

    from dendro.reference.metadata import STATE_NAMES

    catalog = json.loads((study.STUDY / "collections.json").read_bytes())
    original = study.load_reference(catalog)
    current = study.load_reference(catalog, corrected=True)
    migrated = study.ChronologyIndex()
    migrated.load_manifest(study.ORIGINAL_SNAPSHOT)
    # Migration also gives five entries the site name of the other collections from the same place or trees.
    corrected = {
        "ME050": ("me050", "Ironbound Island"),
        "NY025": ("Mohonk Lake 1996 Update", "Mohonk Lake"),
        "MA020": ("Tekoa Mountain Wildlife Management Area", "Tekoa Mountain"),
        "ME034": ("Acadia National Park Stand 6", "Acadia National Park Regional"),
        "ME035": ("Acadia National Park Stand 8", "Acadia National Park Regional"),
    }
    for entry in current.entries:
        if entry.site_id in corrected:
            frozen, name = corrected[entry.site_id]
            assert entry.site_name == frozen
            entry.site_name = name
    # It also leaves out two files with wrong content, which the frozen study still has.
    errors = {"me/me015.rwl": "density, labelled as ring width", "me/me041.rwl": "its years are one too late"}
    assert migrated.excluded_channels == current.excluded_channels | errors
    assert migrated.entries == [e for e in current.entries if e.site_id not in ("ME015", "ME041")]
    assert current.fingerprint != original.fingerprint
    assert not current.skipped_files
    with (study.ROOT / "docs/resources/reference-sources.csv").open() as stream:
        audit = {row["reference"]: row for row in csv.DictReader(stream)}
    assert len(audit) == len(original) == 165
    assert len(current) == 151
    excluded = {Path(k).stem.upper(): v for k, v in current.excluded_channels.items()}
    assert excluded == {k: r["parameter_keywords"] for k, r in audit.items() if r["review_channel"]}
    assert {e.site_id for e in current.entries} == set(audit) - set(excluded)
    states = {k: STATE_NAMES[r["noaa_location"].upper()] for k, r in audit.items() if k not in excluded}
    assert set(current.get_states()) == set(states.values())
    for state in current.get_states():
        actual = {e.site_id for e in current.search(states=[state])}
        assert actual == {k for k, value in states.items() if value == state}
    assert [e.site_id for e in current.search(species=["ACSA"])] == ["NY052"]
    assert {e.site_id for e in current.search(species=["ACSH"])} == {"NY048", "VT003", "VT004"}
    old = json.loads(study.ORIGINAL_SNAPSHOT.read_bytes())
    new = json.loads(study.CORRECTED_SNAPSHOT.read_bytes())
    assert new["source_fingerprints"] == old["source_fingerprints"]


@pytest.mark.parametrize("corrected, entries", [(False, 165), (True, 151)])
def test_replays_use_frozen_catalogs_and_ignore_the_live_manifest(corrected, entries, monkeypatch, tmp_path):
    from dendro.reference import chronology_index

    # A new manifest format and a missing live bank must not reach either study.
    monkeypatch.setattr(chronology_index, "MANIFEST_FORMAT_VERSION", 99)
    monkeypatch.setattr(study, "REFERENCE_DIR", tmp_path / "absent")
    catalog = json.loads((study.STUDY / "collections.json").read_bytes())
    lock = json.loads((study.STUDY / "corrections-v2.json").read_bytes()) if corrected else catalog
    index = study.load_reference(catalog, corrected=corrected)
    assert len(index) == entries
    assert index.fingerprint == lock["reference_fingerprint"]
    assert index.data_dir is None


def test_corrected_study_is_paired_and_predictions_reproduce_report():
    import pandas as pd

    root = study.ROOT / "docs/validation"
    v2 = root / "external-v2"
    report = json.loads((v2 / "results.json").read_bytes())
    lock = json.loads((study.STUDY / "corrections-v2.json").read_bytes())
    assert report["reference_fingerprint"] == lock["reference_fingerprint"]
    assert report["effective_selection_sha256"] == lock["effective_selection_sha256"]
    selection = json.loads((study.STUDY / "selection.json").read_bytes())
    assert report["selection_sha256"] == selection["selection_sha256"]
    rows = pd.read_csv(v2 / "predictions.csv")
    triples = pd.read_csv(v2 / "replicates.csv")
    for frame, name, keys in (
        (rows, "predictions", ["study", "series", "tree", "length", "expected"]),
        (triples, "replicates", ["study", "id_a", "id_b", "id_c", "length", "expected"]),
    ):
        baseline = pd.read_csv(root / f"external-v1/{name}.csv")
        pd.testing.assert_frame_equal(frame[keys], baseline[keys])
        changed = (baseline.study == "HF409") & (baseline.species == "ACSA")
        assert frame.species.equals(baseline.species.mask(changed, "ACSH"))
    for key, values in study.summarize(rows.to_dict("records"), triples.to_dict("records")).items():
        assert values == report[key]


def test_width_only_control_is_reconstructible_from_the_16_untranslated_rows():
    import pandas as pd

    root = study.ROOT / "docs/validation/external-v2"
    rows = pd.read_csv(root / "predictions.csv").set_index(["study", "series"])
    maple = pd.read_csv(root / "width-only-maples.csv").set_index(["study", "series"])
    assert len(maple) == 16 and maple.index.is_unique
    assert (maple.index.get_level_values("study") == "HF409").all()
    assert (maple.species == "ACSA").all() and (rows.loc[maple.index].species == "ACSH").all()
    pd.testing.assert_series_equal(rows.loc[maple.index].expected, maple.expected)
    pd.testing.assert_series_equal(rows.loc[maple.index].blind_year, maple.blind_year)
    rows.loc[maple.index] = maple
    triples = pd.read_csv(root / "replicates.csv")
    report = json.loads((root / "width-only-results.json").read_bytes())
    metrics = study.summarize(rows.reset_index().to_dict("records"), triples.to_dict("records"))
    for key, values in metrics.items():
        assert values == report[key]
