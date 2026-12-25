"""Tests for the persisted reference manifest."""

import itertools
import json
import os
import time
from pathlib import Path

import numpy as np
import pytest

from dendro.reference import chronology_index
from dendro.reference.chronology_index import MANIFEST_FORMAT_VERSION, ChronologyIndex


def _write_rwl(path: Path, n_years: int = 40, start_year: int = 1900) -> None:
    values = [100 + (i * 37) % 60 for i in range(n_years)]
    lines = []
    for decade_start in range(0, n_years, 10):
        chunk = values[decade_start:decade_start + 10]
        line = f"{'AAA01':<8}{start_year + decade_start:4d}" + "".join(f"{v:6d}" for v in chunk)
        if decade_start + 10 >= n_years:
            line += "   999"
        lines.append(line)
    path.write_text("\n".join(lines) + "\n")


def test_offline_rebuild_keeps_metadata_the_files_cannot_supply(tmp_path: Path):
    """Species and site names fetched earlier must survive a rebuild that has no network."""
    rwl_path = tmp_path / "nh999.rwl"
    _write_rwl(rwl_path, n_years=40)

    index = ChronologyIndex(tmp_path)
    entry = index.entries[0]
    assert entry.species == ""  # the raw file alone carries no species
    entry.species = "TSCA"
    entry.site_name = "Example Pond"
    entry.provenance_url = "https://example.invalid/study/1"
    entry.metadata_source = "embedded,remote"
    index.save_manifest(index.manifest_path)

    # The file changes (10 more years), so the manifest is stale and must be rebuilt.
    _write_rwl(rwl_path, n_years=50)
    newer = time.time() + 60
    os.utime(rwl_path, (newer, newer))

    rebuilt = ChronologyIndex(tmp_path)
    rebuilt_entry = rebuilt.entries[0]
    assert rebuilt_entry.end_year == 1949  # data was re-read from the changed file
    assert rebuilt_entry.species == "TSCA"
    assert rebuilt_entry.site_name == "Example Pond"
    assert rebuilt_entry.material_group == "hemlock"
    assert rebuilt_entry.provenance_url == "https://example.invalid/study/1"
    assert rebuilt_entry.metadata_source == "embedded,remote"
    assert [e.site_id for e in rebuilt.search(species=["TSCA"])] == [rebuilt_entry.site_id]

    persisted = json.loads(rebuilt.manifest_path.read_text())["entries"][0]
    assert persisted["species"] == "TSCA"
    assert persisted["site_name"] == "Example Pond"


def _count_scans(monkeypatch) -> list[int]:
    """Count full directory scans while keeping the real behaviour."""
    calls: list[int] = []
    original = ChronologyIndex.scan_directory

    def spy(self, *args, **kwargs):
        calls.append(1)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(ChronologyIndex, "scan_directory", spy)
    return calls


def test_unparseable_file_does_not_force_a_rescan_on_every_load(tmp_path: Path, monkeypatch):
    _write_rwl(tmp_path / "good.rwl")
    (tmp_path / "bad.rwl").write_text("# truncated download, no series\n")
    assert len(ChronologyIndex(tmp_path)) == 1

    calls = _count_scans(monkeypatch)
    assert len(ChronologyIndex(tmp_path)) == 1
    assert calls == []


def test_unparseable_file_is_indexed_once_it_is_repaired(tmp_path: Path):
    _write_rwl(tmp_path / "good.rwl")
    bad_path = tmp_path / "bad.rwl"
    bad_path.write_text("# truncated download, no series\n")
    assert len(ChronologyIndex(tmp_path)) == 1

    _write_rwl(bad_path)
    newer = time.time() + 60
    os.utime(bad_path, (newer, newer))
    assert len(ChronologyIndex(tmp_path)) == 2


def test_symlinked_reference_file_keeps_a_relative_manifest_path(tmp_path: Path, monkeypatch):
    store = tmp_path / "store"
    reference_dir = tmp_path / "reference"
    (reference_dir / "vt").mkdir(parents=True)
    store.mkdir()
    _write_rwl(store / "vt999.rwl")
    (reference_dir / "vt" / "vt999.rwl").symlink_to(store / "vt999.rwl")

    index = ChronologyIndex(reference_dir)
    persisted = json.loads(index.manifest_path.read_text())["entries"]
    assert [entry["filepath"] for entry in persisted] == [str(Path("vt") / "vt999.rwl")]

    calls = _count_scans(monkeypatch)
    assert len(ChronologyIndex(reference_dir)) == 1
    assert calls == []


def test_cached_master_arrays_cannot_be_modified_by_callers(tmp_path: Path):
    _write_rwl(tmp_path / "good.rwl")
    entry = ChronologyIndex(tmp_path).entries[0]

    for array in (entry.master_values, entry.master_crossdate_values):
        try:
            array[0] = 123.0
        except ValueError:
            continue
        raise AssertionError("cached master array accepted an in-place write")


def test_failed_manifest_save_leaves_the_previous_manifest_intact(tmp_path: Path, monkeypatch):
    _write_rwl(tmp_path / "good.rwl")
    index = ChronologyIndex(tmp_path)
    before = index.manifest_path.read_text()

    def failing_replace(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(os, "replace", failing_replace)
    index.entries[0].site_name = "Changed"
    try:
        index.save_manifest(index.manifest_path)
    except OSError:
        pass

    assert index.manifest_path.read_text() == before


def test_manifest_written_by_older_code_is_rebuilt_when_raw_files_exist(tmp_path: Path):
    """Parser and conditioning fixes must reach reference folders indexed before them."""
    _write_rwl(tmp_path / "nh999.rwl", n_years=40)
    index = ChronologyIndex(tmp_path)
    raw = json.loads(index.manifest_path.read_text())
    assert raw["format_version"] == MANIFEST_FORMAT_VERSION

    # An older manifest: no version stamp, a span the current parser would not
    # produce, and metadata that is worth keeping.
    del raw["format_version"]
    raw["entries"][0]["end_year"] = 1900
    raw["entries"][0]["species"] = "TSCA"
    index.manifest_path.write_text(json.dumps(raw))
    newer = time.time() + 60
    os.utime(index.manifest_path, (newer, newer))  # newer than the raw file: mtimes alone say "fresh"

    rebuilt = ChronologyIndex(tmp_path)
    assert rebuilt.entries[0].end_year == 1939
    assert rebuilt.entries[0].species == "TSCA"
    assert json.loads(rebuilt.manifest_path.read_text())["format_version"] == MANIFEST_FORMAT_VERSION


def test_older_manifest_is_still_served_when_no_raw_files_are_present(tmp_path: Path):
    """Offline mode has nothing to rebuild from, so an older manifest stays usable and untouched."""
    source_dir = tmp_path / "source"
    offline_dir = tmp_path / "offline"
    source_dir.mkdir()
    offline_dir.mkdir()
    _write_rwl(source_dir / "nh999.rwl")
    raw = json.loads(ChronologyIndex(source_dir).manifest_path.read_text())
    del raw["format_version"]
    offline_manifest = offline_dir / ChronologyIndex(source_dir).manifest_path.name
    offline_manifest.write_text(json.dumps(raw))
    before = offline_manifest.read_text()

    assert len(ChronologyIndex(offline_dir)) == 1
    assert offline_manifest.read_text() == before


def test_local_sidecar_edits_refresh_metadata_and_source_fingerprint(tmp_path: Path):
    state_dir = tmp_path / "nh"
    state_dir.mkdir()
    rwl_path = state_dir / "nh999.rwl"
    sidecar_path = state_dir / "nh999-rwl-noaa.txt"
    _write_rwl(rwl_path)
    sidecar_path.write_text(
        "# Fritts - First Pond - TSCA - ITRDB NH999\n"
        "# NOAA_Landing_Page: https://example.invalid/first\n"
    )

    first = ChronologyIndex(tmp_path)
    first_entry = first.entries[0]
    first_fingerprint = first.fingerprint
    assert isinstance(first_fingerprint, str) and len(first_fingerprint) == 64
    assert first_entry.site_name == "First Pond"
    assert first_entry.species == "TSCA"
    assert first_entry.provenance_url == "https://example.invalid/first"
    assert first_entry.metadata_source == "sidecar"
    manifest = json.loads(first.manifest_path.read_text())
    assert "nh/nh999-rwl-noaa.txt" in manifest["source_fingerprints"]
    assert manifest["fingerprint"] == first_fingerprint

    before_stat = sidecar_path.stat()
    sidecar_path.write_text(
        "# Fritts - Second Pond - PIST - ITRDB NH999\n"
        "# NOAA_Landing_Page: https://example.invalid/second\n"
    )
    # Byte hashing must notice an edit even when a caller preserves timestamps.
    os.utime(sidecar_path, ns=(before_stat.st_atime_ns, before_stat.st_mtime_ns))

    refreshed = ChronologyIndex(tmp_path)
    refreshed_entry = refreshed.entries[0]
    assert refreshed.fingerprint != first_fingerprint
    assert refreshed_entry.site_name == "Second Pond"
    assert refreshed_entry.species == "PIST"
    assert refreshed_entry.provenance_url == "https://example.invalid/second"
    assert refreshed_entry.material_group == "white_pine"

    sidecar_path.unlink()
    removed = ChronologyIndex(tmp_path).entries[0]
    assert removed.site_name == "nh999"
    assert removed.species == ""
    assert removed.provenance_url == ""


def test_skipped_files_are_exposed_and_subset_rebuilds_lookups_and_fingerprint(tmp_path: Path):
    state_dir = tmp_path / "nh"
    state_dir.mkdir()
    first_path = state_dir / "nh001.rwl"
    second_path = state_dir / "nh002.rwl"
    _write_rwl(first_path)
    _write_rwl(second_path, start_year=1901)  # Other rings. Files with the same rings are one site.
    (state_dir / "nh001-rwl-noaa.txt").write_text(
        "# Fritts - First Pond - TSCA - ITRDB NH001\n"
    )
    (state_dir / "nh002-rwl-noaa.txt").write_text(
        "# Fritts - Second Pond - PIST - ITRDB NH002\n"
    )
    (state_dir / "broken.rwl").write_text("# incomplete\n")

    index = ChronologyIndex(tmp_path)
    assert index.skipped_files == ("nh/broken.rwl",)

    by_id = index.subset_excluding(site_ids=["nh001"])
    assert [entry.site_id for entry in by_id.entries] == ["NH002"]
    assert by_id.get_species() == ["PIST"]
    assert by_id.fingerprint != index.fingerprint
    assert by_id.fingerprint == index.subset_excluding(site_ids=["NH001"]).fingerprint
    assert "nh/nh001.rwl" not in by_id._source_fingerprints
    assert "nh/nh002.rwl" in by_id._source_fingerprints

    by_name = index.subset_excluding(site_names=["second pond"])
    assert [entry.site_id for entry in by_name.entries] == ["NH001"]
    by_path = index.subset_excluding(filepaths=["nh002.rwl"])
    assert [entry.site_id for entry in by_path.entries] == ["NH001"]


def test_offline_manifest_detects_altered_master(tmp_path):
    import pytest
    raw_path = tmp_path / "nh999.rwl"
    _write_rwl(raw_path)
    manifest = ChronologyIndex(tmp_path).manifest_path
    original = json.loads(manifest.read_text())
    original["entries"][0]["master"]["values"][0] = 1234
    manifest.write_text(json.dumps(original))
    raw_path.unlink()
    with pytest.raises(ValueError, match="fingerprint mismatch"):
        ChronologyIndex(tmp_path)
    _write_rwl(raw_path)
    assert ChronologyIndex(tmp_path).entries[0].master_values[0] != 1234


def test_state_comes_from_tucson_location_or_noaa_field_not_station_or_investigator(tmp_path):
    from dendro.reference.metadata import parse_noaa_template, resolve_reference_metadata

    wonderland = "WL     1 Wonderland   PIRI\nWL     2 Maine        Pitch Pine\nWL     3 Gannon Ma Raso"
    mohonk = "ME     1 Mohonk Preserve    QUVE\nME     2 New York     Black Oak"
    assert parse_noaa_template(wonderland).state == "ME"
    assert parse_noaa_template(mohonk).state == "NY"
    assert not parse_noaa_template("ME     1 Station\nME     3 Investigator Ma").state
    raw = tmp_path / "example.rwl"
    raw.write_text(mohonk)
    (tmp_path / "example-rwl-noaa.txt").write_text("#   Location: New Hampshire\n")
    assert resolve_reference_metadata(raw, "rwl").state == "NH"


def test_channel_exclusions_survive_cache_and_do_not_enter_holdouts(tmp_path, monkeypatch):
    from dendro.crossdating.benchmark import discover_benchmark_cases

    for name in ("example", "examplex"):
        _write_rwl(tmp_path / f"{name}.rwl", n_years=100, start_year=1750)
    template = tmp_path / "example-rwl-noaa.txt"
    template.write_text("#   Parameter_Keywords:  maximum density\n## AAA01_raw\ttotal ring width,,,millimeter")
    first = ChronologyIndex(tmp_path)
    assert first.excluded_channels == {"example.rwl": "maximum density"}
    assert not first.skipped_files
    assert [e.site_id for e in first.entries] == ["EXAMPLEX"]
    scans = _count_scans(monkeypatch)
    cached = ChronologyIndex(tmp_path)
    assert not scans
    assert cached.fingerprint == first.fingerprint
    assert cached.excluded_channels == first.excluded_channels
    assert [case.site_id for case in discover_benchmark_cases(tmp_path)] == ["EXAMPLEX"]
    template.write_text("#   Parameter_Keywords:  ring width\n")
    rebuilt = ChronologyIndex(tmp_path)
    assert len(rebuilt) == 2 and not rebuilt.excluded_channels
    assert rebuilt.fingerprint != first.fingerprint


def test_offline_channel_record_is_covered_by_fingerprint(tmp_path):
    import pytest

    path = tmp_path / "example.rwl"
    _write_rwl(path)
    path.write_text("# Parameter_Keywords: latewood width\n" + path.read_text())
    index = ChronologyIndex(tmp_path)
    assert not index.entries and index.excluded_channels == {"example.rwl": "latewood width"}
    raw = json.loads(index.manifest_path.read_text())
    raw["excluded_channels"].clear()
    index.manifest_path.write_text(json.dumps(raw))
    path.unlink()
    with pytest.raises(ValueError, match="fingerprint mismatch"):
        ChronologyIndex(tmp_path)


def test_damaged_chronology_is_skipped(tmp_path):
    decades = ["STNDRD19{}0{}".format(d, "".join(f"{1000 + i:>4}{12:>3}" for i in range(10))) for d in range(5)]
    (tmp_path / "good.crn").write_text("\n".join(decades) + "\n")
    (tmp_path / "gap.crn").write_text("\n".join(decades[:2] + decades[3:]) + "\n")
    index = ChronologyIndex(tmp_path)
    assert [entry.site_id for entry in index.entries] == ["GOOD"]
    assert index.skipped_files == ("gap.crn",)


def _write_site(folder: Path, code: str, name: str, series: dict[str, tuple[int, list[int]]], marker: int = 999) -> None:
    """A file with some series, which have a first year and widths, and a template with the site name."""
    lines = []
    for series_id, (start, widths) in series.items():
        values = [*widths, marker]
        first = 0
        while first < len(values):
            count = 10 - (start + first) % 10
            lines.append(f"{series_id:<8}{start + first:4d}" + "".join(f"{v:6d}" for v in values[first:first + count]))
            first += count
    (folder / f"{code}.rwl").write_text("\n".join(lines) + "\n")
    _write_template(folder / f"{code}-rwl-noaa.txt", name)


def _write_template(path: Path, name: str) -> None:
    path.write_text(f"#   Site_Name: {name}\n#   Tree_Species_Code: QURU\n")


def _widths(seed: int, count: int = 70) -> list[int]:
    return np.random.default_rng(seed).integers(20, 400, count).tolist()


def _site_names(folder: Path) -> dict[str, str]:
    return {Path(entry.filepath).name: entry.site_name for entry in ChronologyIndex(folder).entries}


def test_files_with_the_same_rings_are_one_site(tmp_path: Path):
    """NOAA has the 31 oaks of MA016 under another site name in MA020. They cannot confirm each other."""
    _write_site(tmp_path, "ma016", "Tekoa Mountain", {"A1": (1893, _widths(1)), "A2": (1901, _widths(2))})
    # The regional file has other IDs, more series, 7 more years of one series, and the unit 0.001 mm.
    regional = {"R1": (1886, _widths(9, 7) + _widths(1)), "R2": (1901, _widths(3)), "R3": (1905, _widths(4))}
    regional = {key: (start, [10 * width for width in widths]) for key, (start, widths) in regional.items()}
    _write_site(tmp_path, "ma020", "Hampden County", regional, marker=-9999)
    with (tmp_path / "ma020.rwl").open("a") as file:
        file.write("R4      1900   100   1x0 -9999\n")  # A damaged series does not stop the comparison.
    # The same widths in other years, and other widths in the same years, are other trees.
    _write_site(tmp_path, "ma021", "Moved Hill", {"A1": (1903, _widths(1))})
    _write_site(tmp_path, "ma022", "Other Hill", {"A1": (1893, _widths(5))})
    # The chronology of MA016 has no series, but it comes from the same trees. Its template can have another name.
    values = "".join(f"{900 + 10 * i:4d}  2" for i in range(10))
    (tmp_path / "ma016.crn").write_text(f"TEK01 1900{values}\nTEK01 1910{values}\n")
    _write_template(tmp_path / "ma016-crn-noaa.txt", "Mount Tekoa")

    index = ChronologyIndex(tmp_path)
    entries = {Path(entry.filepath).name: entry for entry in index.entries}
    assert {name: entry.site_name for name, entry in entries.items()} == {
        "ma016.crn": "Hampden County", "ma016.rwl": "Hampden County", "ma020.rwl": "Hampden County",
        "ma021.rwl": "Moved Hill", "ma022.rwl": "Other Hill",
    }
    assert entries["ma016.rwl"].parser_warnings == [
        "The site name was 'Tekoa Mountain'. It is 'Hampden County' now, because files with these names have the same rings."
    ]
    assert not any("site name" in text for text in entries["ma020.rwl"].parser_warnings)
    assert ChronologyIndex(tmp_path).entries == index.entries  # From the saved manifest


def test_site_name_is_better_than_a_file_code(tmp_path: Path):
    """An old download can have the measurements without a name, and the chronology with one."""
    _write_site(tmp_path, "ma016", "", {"A1": (1893, _widths(1)), "A2": (1901, _widths(2)), "A3": (1905, _widths(3))})
    values = "".join(f"{900 + 10 * i:4d}  2" for i in range(10))
    (tmp_path / "ma016.crn").write_text(f"TEK01 1900{values}\nTEK01 1910{values}\n")
    _write_template(tmp_path / "ma016-crn-noaa.txt", "Tekoa Mountain")
    assert _site_names(tmp_path) == {"ma016.crn": "Tekoa Mountain", "ma016.rwl": "Tekoa Mountain"}


@pytest.mark.parametrize("codes", list(itertools.permutations(["ma001", "ma002", "ma003"])))
def test_a_chain_of_copies_is_one_site(tmp_path: Path, codes):
    """The first and the last file have no common series. The order of the files does not matter."""
    a, b, c, d = ((1893, _widths(seed)) for seed in range(4))
    for code, name, series in zip(codes, ("Large", "Middle", "Small"), ({"1": a, "2": b, "3": c}, {"4": a, "5": d}, {"6": d})):
        _write_site(tmp_path, code, name, series)
    assert set(_site_names(tmp_path).values()) == {"Large"}


def test_what_counts_as_the_same_rings(tmp_path: Path):
    """The rule needs the same 30 years from the start of a decade, with 25 widths that are not all equal."""
    gap = [-999] * 29
    pairs = {
        "same": ((1891, _widths(1, 39)), (1891, _widths(1, 39))),  # 1900 to 1929
        "short": ((1891, _widths(2, 38)), (1891, _widths(2, 38))),
        "break": ((1900, [150, *gap, *_widths(3)]), (1900, [80, *gap, *_widths(4)])),
        "constant": ((1900, [100] * 40), (1900, [150] * 40)),
    }
    for number, (name, (one, two)) in enumerate(pairs.items()):
        _write_site(tmp_path, f"ma{number}01", f"{name} 1", {"A": one})
        _write_site(tmp_path, f"ma{number}02", f"{name} 2", {"B": two})
    names = _site_names(tmp_path)
    assert {name for number, name in enumerate(pairs) if names[f"ma{number}01.rwl"] == names[f"ma{number}02.rwl"]} == {"same"}


def test_enrichment_keeps_copies_in_one_site(tmp_path: Path):
    for code in ("ma016", "ma020"):
        _write_site(tmp_path, code, code, {"A1": (1893, _widths(1))})
        (tmp_path / f"{code}-rwl-noaa.txt").write_text("")
    index = ChronologyIndex(tmp_path)
    _write_template(tmp_path / "ma016-rwl-noaa.txt", "Tekoa Mountain")
    _write_template(tmp_path / "ma020-rwl-noaa.txt", "Hampden County")
    assert index.enrich_missing_metadata() > 0
    assert [entry.site_name for entry in index.entries] == ["Tekoa Mountain"] * 2

    # A manifest can also be used without the raw files.
    for entry in index.entries:
        entry.species = ""
        Path(entry.filepath).unlink()
    assert index.enrich_missing_metadata() > 0


def test_rebuild_from_an_older_manifest_corrects_the_audited_names(tmp_path: Path, monkeypatch):
    """An offline rebuild keeps the names of the old manifest. NY025 was "Mohonk Lake 1996 Update" there."""
    _write_rwl(tmp_path / "ny025.rwl")
    index = ChronologyIndex(tmp_path)
    index.entries[0].site_name, index.entries[0].metadata_source = "Mohonk Lake 1996 Update", "embedded,remote"
    index.save_manifest(index.manifest_path)
    manifest = json.loads(index.manifest_path.read_text())
    index.manifest_path.write_text(json.dumps(manifest | {"format_version": MANIFEST_FORMAT_VERSION - 1}))

    digest = manifest["source_fingerprints"]["ny025.rwl"]
    monkeypatch.setitem(chronology_index.AUDITED_SITE_NAMES, digest, "Mohonk Lake")
    assert ChronologyIndex(tmp_path).entries[0].site_name == "Mohonk Lake"
