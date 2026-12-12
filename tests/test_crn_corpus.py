"""Regression tests for the NOAA CRN parser and isolated reference corpus."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import pytest

from dendro.reference.chronology_index import ChronologyIndex
from dendro.reference.metadata import resolve_reference_metadata
from dendro.reference.tucson_parser import parse_crn_file

ROOT = Path(__file__).resolve().parents[1]
CRN_DATA = ROOT / "data" / "validation_crn"
NORTHEAST_REFERENCES = CRN_DATA / "references"
TN_REGRESSIONS = CRN_DATA / "tn_regression"


@pytest.mark.parametrize(
    ("filename", "raw_site_id", "raw_site_name", "sidecar_site_name", "first_year", "last_year"),
    [
        ("tn012", "PORSTD", "Porters Creek", "Porter's Creek", 1700, 1924),
        # The CRN header says Greenbrier; NOAA's current metadata sidecar says Greenbriar.
        ("tn013", "GBRSTD", "Greenbrier", "Greenbriar", 1641, 1930),
    ],
)
def test_tennessee_chestnut_crn_headers_and_noaa_sidecars_match(
    filename: str,
    raw_site_id: str,
    raw_site_name: str,
    sidecar_site_name: str,
    first_year: int,
    last_year: int,
) -> None:
    """Preserve exact source facts across the Tucson file and NOAA sidecar."""
    crn_path = TN_REGRESSIONS / f"{filename}.crn"
    official_copy = ROOT / "data" / "walpole_open_sources" / "noaa" / f"{filename}.crn"
    sidecar = TN_REGRESSIONS / f"{filename}-crn-noaa.txt"

    assert crn_path.read_bytes() == official_copy.read_bytes()
    raw = crn_path.read_text(encoding="utf-8")
    header = raw.splitlines()
    chronology = parse_crn_file(crn_path)
    metadata = resolve_reference_metadata(crn_path, "crn")
    sidecar_text = sidecar.read_text(encoding="utf-8")

    assert chronology is not None
    assert chronology.site_id == raw_site_id
    assert chronology.species == "CADN"
    assert (chronology.start_year, chronology.end_year) == (first_year, last_year)
    assert len(chronology.values) == last_year - first_year + 1
    assert header[0].startswith(f"{raw_site_id} 1 {raw_site_name}")
    assert f"{raw_site_id} 2 Tennessee    Chestnut" in raw
    assert f"__    {first_year} {last_year}" in raw

    # NOAA's template record is authoritative for collection ID, site spelling,
    # coordinates, taxon, and published interval. It is stored next to the CRN
    # so the local resolver does not need network access.
    assert metadata.site_id.upper() == filename.upper()
    assert metadata.site_name == sidecar_site_name
    assert metadata.species == "CADN"
    assert metadata.provenance_url.startswith("https://www.ncei.noaa.gov/access/paleo-search/study/")
    assert f"Collection_Name: {filename.upper()}" in sidecar_text
    assert f"First_Year: {first_year}" in sidecar_text
    assert f"Last_Year: {last_year}" in sidecar_text
    assert "Tree_Species_Code: CADN" in sidecar_text

    # Compare every annual CRN value and sample depth with NOAA's tabular
    # trsgi/numsamp series in the metadata template, including partial decades.
    lines = sidecar_text.splitlines()
    data_header = "age_CE\ttrsgi\tnumsamp"
    assert data_header in lines
    data_start = lines.index(data_header) + 1
    rows = []
    for line in lines[data_start:]:
        fields = line.split()
        if len(fields) != 3:
            break
        rows.append((int(fields[0]), float(fields[1]), int(fields[2])))

    assert len(rows) == chronology.length
    for offset, (year, index_value, sample_depth) in enumerate(rows):
        assert year == chronology.start_year + offset
        assert round(chronology.values[offset] / 1000.0, 3) == index_value
        assert chronology.sample_depth[offset] == sample_depth

    if filename == "tn013":
        # Its first data line starts at 1641 with a leading 9990 placeholder.
        assert chronology.values[0] == 1270.0


CORPUS = {
    "ct001": ("CT001", "Bigelow Pond", "TSCA", "CT", 1659, 1985),
    "ma001": ("MA001", "Livingston Massachusetts", "PCRU", "MA", 1697, 1971),
    "me022": ("ME022", "Sag Pond", "THOC", "ME", 1674, 1986),
    "me023": ("ME023", "Soper Brook West Branch", "PIST", "ME", 1692, 1982),
    "nh005": (
        "NH005",
        "Rattlesnake Mountain and Town Pound, Rumney",
        "PIRE",
        "NH",
        1690,
        2008,
    ),
    "ny002": ("NY002", "Dark Hollow Trail", "QUAL", "NY", 1648, 1977),
    "ny003": ("NY003", "Mohonk Lake", "QUPR", "NY", 1690, 1973),
    "ny005": ("NY005", "Mohonk Lake", "PIRI", "NY", 1622, 1973),
}


@pytest.mark.parametrize("stem", sorted(CORPUS))
def test_northeast_noaa_crn_and_sidecar_metadata(stem: str) -> None:
    """Check the real validation corpus against the pinned NOAA metadata."""
    site_id, site_name, species, state, first_year, last_year = CORPUS[stem]
    crn_path = next(NORTHEAST_REFERENCES.glob(f"*/{stem}.crn"))
    chronology = parse_crn_file(crn_path)
    metadata = resolve_reference_metadata(crn_path, "crn")

    assert chronology is not None
    assert (chronology.start_year, chronology.end_year) == (first_year, last_year)
    assert len(chronology.values) == last_year - first_year + 1
    assert metadata.site_id == site_id
    assert metadata.site_name == site_name
    assert metadata.species == species
    assert metadata.state == state
    assert metadata.provenance_url.startswith("https://www.ncei.noaa.gov/access/paleo-search/study/")
    assert (crn_path.parent / f"{stem}-crn-noaa.txt").is_file()


def test_isolated_noaa_crn_index_species_state_filters_and_no_rwl_leakage(tmp_path: Path) -> None:
    """Index only this CRN-only corpus and keep its source sidecars visible."""
    index_root = tmp_path / "references"
    shutil.copytree(NORTHEAST_REFERENCES, index_root)

    index = ChronologyIndex(index_root)

    assert len(index.entries) == len(CORPUS)
    assert set(index.get_species()) == {"PCRU", "PIRE", "PIRI", "PIST", "QUAL", "QUPR", "THOC", "TSCA"}
    assert set(index.get_states()) == {"CT", "MA", "ME", "NH", "NY"}
    assert {entry.file_type for entry in index.entries} == {"crn"}
    assert all(Path(entry.filepath).is_relative_to(index_root) for entry in index.entries)
    assert not list(index_root.rglob("*.rwl"))
    assert not index.skipped_files

    me_pine = index.search(species=["pist"], states=["me"], file_type="crn")
    assert [(entry.site_id, entry.site_name) for entry in me_pine] == [("ME023", "Soper Brook West Branch")]
    assert index.search(species=["PIST"], states=["NY"], file_type="crn") == []


def test_changed_local_crn_sidecar_invalidates_index(tmp_path: Path) -> None:
    """A same-size local NOAA sidecar edit rebuilds metadata and fingerprint."""
    index_root = tmp_path / "references"
    shutil.copytree(NORTHEAST_REFERENCES, index_root)
    first = ChronologyIndex(index_root)
    before = first.fingerprint

    sidecar = index_root / "ct" / "ct001-crn-noaa.txt"
    sidecar.write_text(sidecar.read_text(encoding="utf-8").replace("Bigelow Pond", "Sawmill Pond"))
    rebuilt = ChronologyIndex(index_root)

    ct_entry = next(entry for entry in rebuilt.entries if entry.site_id == "CT001")
    assert rebuilt.fingerprint != before
    assert ct_entry.site_name == "Sawmill Pond"


def test_crn_manifest_checksums_cover_both_files_and_tennessee_regressions() -> None:
    """Detect accidental changes to the source-attributed corpus files."""
    manifest = json.loads((CRN_DATA / "manifest.json").read_text(encoding="utf-8"))

    assert manifest["corpus_chronology_count"] == len(CORPUS)
    assert manifest["tn_regression_count"] == 2
    for record in manifest["files"]:
        path = CRN_DATA / record["path"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == record["sha256"]
