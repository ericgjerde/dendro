"""Tests for the metadata in NOAA templates and in Tucson file headers."""

import json
import re
from pathlib import Path

import numpy as np
import pytest

from dendro.reference.chronology_index import ChronologyIndex
from dendro.reference.downloader import NORTHEAST_SPECIES, NORTHEAST_STATES
from dendro.reference.metadata import (
    SPECIES_CODES,
    STATE_CODES,
    ReferenceMetadata,
    excluded_rwl_channel,
    is_canadian,
    parse_embedded_metadata,
    parse_noaa_template,
    remote_sidecar_url,
    resolve_reference_metadata,
)
from dendro.reference.tucson_parser import RingWidthSeries
from dendro.reference.tucson_writer import RWLHeader, write_rwl_file

USA = "https://www.ncei.noaa.gov/pub/data/paleo/treering/measurements/northamerica/usa"
ME050 = {
    "title": "Larson - Ironbound Island - PIRUE - ITRDB ME050",
    "NOAA_Landing_Page": "https://www.ncei.noaa.gov/access/paleo-search/study/33695",
    "Study_Level_JSON_Metadata": "https://www.ncei.noaa.gov/pub/data/metadata/published/paleo/json/noaa-tree-33695.json",
    "Dataset_DOI": "10.25921/example",
    "Data_Download_Resource": f"{USA}/me050-rwl-noaa.txt",
    "Study_Name": "Larson - Ironbound Island - PIRUE - ITRDB ME050",
    "Investigators": "Larson, E.R.; Allen, S.A.",
    "DOI": "",
    "Abstract": "Stands at 75 m a.s.l. near 40 10 N, 75 20 W were sampled.",
    "Site_Name": "Ironbound Island 2",
    "Location": "Maine",
    "Northernmost_Latitude": "44.39166",
    "Southernmost_Latitude": "44.39166",
    "Easternmost_Longitude": "-68.137593",
    "Westernmost_Longitude": "-68.137593",
    "Elevation_m": "43",
    "Collection_Name": "ME050",
    "First_Year": "1830",
    "Last_Year": "2009",
    "Time_Unit": "CE",
    "Parameter_Keywords": " ring width",
    "Species_Name": "Picea rubens Sarg.",
    "Tree_Species_Code": "PCRU",
}


def template(variable="total ring width", **changes) -> str:
    """The header of a NOAA template. A field with the value None is absent."""
    fields = ME050 | changes
    lines = [f"# {fields.pop('title')}", "#" + "-" * 50, "# Template Version 4.0"]
    lines += [f"#   {name}: {value}" for name, value in fields.items() if value is not None]
    lines += ["## age_CE\tage,,,year Common Era,,tree ring,,,N,", f"## A01_raw\t{variable},,,millimeter,,tree ring,,,N,"]
    return "\n".join([*lines, "# Data:", "age_CE\tA01_raw", "1830\t1.00"])


def tucson_header(place="", years="", channel=" ", position="4424-06808", species="PCRU") -> str:
    return (
        f"IRB    1 {'Ironbound Island':<52}{species}\n"
        f"IRB    2 {place:<13}{'Red Spruce':<18}{'43M':>5}  {position:<10}    {channel}     {years:>9}\n"
        "IRB    3 E. Larson\n"
    )


def rwl(start=1830, length=60) -> str:
    """One series with the marker 999."""
    lines = []
    for decade in range(start - start % 10, start + length, 10):
        years = range(max(start, decade), min(start + length, decade + 10))
        values = "".join(f"{100 + 37 * year % 60:6d}" for year in years)
        lines.append(f"{'IRB01':<8}{years[0]:4d}{values}")
    stop = f"{999:6d}" if (start + length) % 10 else f"\n{'IRB01':<8}{start + length:4d}{999:6d}"
    return "\n".join(lines) + stop + "\n"


def test_labelled_fields_of_a_template():
    metadata = parse_noaa_template(template(), source="sidecar")
    assert metadata == ReferenceMetadata(
        site_id="ME050",
        site_name="Ironbound Island",
        species="PCRU",
        state="ME",
        latitude=44.39166,
        longitude=-68.137593,
        elevation=43.0,
        provenance_url=ME050["NOAA_Landing_Page"],
        study_metadata_url=ME050["Study_Level_JSON_Metadata"],
        source="sidecar",
        parameter_keywords="ring width",
        warnings=["The title has the species PIRUE, Tree_Species_Code has PCRU."],
        title_site="Ironbound Island",
        title_species="PIRUE",
        species_name="Picea rubens Sarg.",
        collection_name="ME050",
        investigators="Larson, E.R.; Allen, S.A.",
        first_year=1830,
        last_year=2009,
        time_unit="CE",
        doi="10.25921/example",
        data_url=f"{USA}/me050-rwl-noaa.txt",
    )
    assert metadata.has_calendar_years


def test_position_is_the_midpoint_and_none_means_unknown():
    bounds = {"Southernmost_Latitude": "44.0", "Northernmost_Latitude": "44.5",
              "Westernmost_Longitude": "-69", "Easternmost_Longitude": "-68"}
    metadata = parse_noaa_template(template(**bounds, Elevation_m="None"))
    assert (metadata.latitude, metadata.longitude, metadata.elevation) == (44.25, -68.5, None)
    assert len(metadata.warnings) == 1  # Only the species in the title.


def test_fields_far_down_and_old_field_names_are_read():
    # The abstract of NY053 has more than 400 lines. Version 3.0 of the template has other names.
    old = {"Elevation_m": None, "First_Year": None, "Last_Year": None}
    text = template(**old, Elevation="43", Earliest_Year="1830", Most_Recent_Year="2009")
    text = text.replace("#   Site_Name", "#   more text\n" * 500 + "#   Site_Name")
    metadata = parse_noaa_template(text)
    assert (metadata.latitude, metadata.elevation) == (44.39166, 43.0)
    assert (metadata.first_year, metadata.last_year) == (1830, 2009)


def test_first_line_is_the_title():
    text = template(Notes="Cook - Mohonk Lake - TSCA - ITRDB NY003")
    metadata = parse_noaa_template(text)
    assert (metadata.site_id, metadata.title_site, metadata.title_species) == ("ME050", "Ironbound Island", "PIRUE")


def test_title_is_the_fallback_for_files_without_labelled_fields():
    metadata = parse_noaa_template("# Cook - Mohonk Lake - TSCA - ITRDB NY003\n# 41 46 N, 74 9 W\n")
    assert (metadata.site_id, metadata.site_name, metadata.species) == ("NY003", "Mohonk Lake", "TSCA")
    metadata = parse_noaa_template("# Fritts - Nancy Brook - PCRU - ITRDB NH001\nLatitude 44 07 N, Longitude 71 25 W\n")
    assert metadata.latitude == pytest.approx(44 + 7 / 60) and metadata.longitude == pytest.approx(-71 - 25 / 60)


@pytest.mark.parametrize(
    "title, site, expected",
    [
        ("Ironbound Island", "Ironbound Island 2", "Ironbound Island"),  # ME050
        ("Traveler Mountain", "Traveler Mountain Recollect", "Traveler Mountain"),
        ("Mohonk Lake Update", "Mohonk Lake", "Mohonk Lake"),
        ("Mt. Katahdin", "Mt Katahdin", "Mt Katahdin"),
        ("Lac Duparquet", "Lake Duparquet", "Lake Duparquet"),
        ("", "Nancy  Brook", "Nancy Brook"),
        ("Nancy Brook", "", "Nancy Brook"),
    ],
)
def test_collections_of_one_place_have_one_name(title, site, expected):
    text = template(title=f"Cook - {title} - PCRU - ITRDB ME050" if title else "No title", Site_Name=site)
    assert parse_noaa_template(text).site_name == expected


@pytest.mark.parametrize(
    "changes, warning",
    [
        ({"Easternmost_Longitude": "68.137593", "Westernmost_Longitude": "68.137593"}, "a sign can be wrong"),
        ({"Northernmost_Latitude": "-44.39", "Southernmost_Latitude": "-44.39"}, "a sign can be wrong"),
        ({"Northernmost_Latitude": "95", "Southernmost_Latitude": "95"}, "is impossible"),
        ({"Easternmost_Longitude": "-268", "Westernmost_Longitude": "-268"}, "is impossible"),
        ({"Northernmost_Latitude": "44.1", "Southernmost_Latitude": "44.5"}, "wrong order"),
        ({"Northernmost_Latitude": "44N"}, "northernmost_latitude is '44N', which is not a number"),
        ({"Northernmost_Latitude": "nan"}, ""),
        ({"Northernmost_Latitude": "-9999"}, ""),
        ({"Northernmost_Latitude": ""}, ""),
    ],
)
def test_a_position_that_cannot_be_right_is_left_out_and_reported(changes, warning):
    metadata = parse_noaa_template(template(**changes))
    assert (metadata.latitude, metadata.longitude) == (None, None)
    assert len(metadata.warnings) == 1 + bool(warning) and warning in metadata.warnings[-1]


def test_years_elevation_species_and_repeated_fields_are_checked():
    metadata = parse_noaa_template(template(First_Year="2009", Last_Year="1830"))
    assert (metadata.first_year, metadata.last_year) == (None, None)
    assert "The first year 2009 is after the last year 1830. Both are left out." in metadata.warnings

    metadata = parse_noaa_template(template(Elevation_m="14300"))
    assert metadata.elevation is None and "The elevation 14300 m is impossible. It is left out." in metadata.warnings

    metadata = parse_noaa_template(template(Tree_Species_Code="Red spruce"))
    assert metadata.species == "" and "The header has 'Red spruce' where a species code belongs." in metadata.warnings

    metadata = parse_noaa_template(template() + "\n# Site_Name: Bald Island")
    assert metadata.site_name == "Ironbound Island"
    assert "The header has two values for Site_Name: 'Ironbound Island 2' and 'Bald Island'." in metadata.warnings


def test_two_sources_overrule_a_wrong_species_code(tmp_path: Path):
    """The template of MI031 has PIST. Its title and the header of its file have TSCA."""
    path = tmp_path / "me050.rwl"
    path.write_text(tucson_header("Maine", species="TSCA") + rwl())
    sidecar = tmp_path / "me050-rwl-noaa.txt"
    title = "Cook - Ironbound Island - TSCA - ITRDB ME050"
    sidecar.write_text(template(title=title, Tree_Species_Code="PIST"))
    metadata = resolve_reference_metadata(path, "rwl")
    assert metadata.species == "TSCA"
    assert "The title has the species TSCA, Tree_Species_Code has PIST." in metadata.warnings
    assert "The species TSCA is used, because the title has it too." in metadata.warnings

    # Without a second source the labelled field stays, and the conflict is reported.
    sidecar.write_text(template(title=title.replace("TSCA", "PIST"), Tree_Species_Code="PIST"))
    metadata = resolve_reference_metadata(path, "rwl")
    assert metadata.species == "PIST"
    assert metadata.warnings == ["The species is PIST in the sidecar and TSCA in the embedded metadata."]


@pytest.mark.parametrize(
    "variable, keywords, expected",
    [
        ("total ring width", "ring width", ""),
        ("total ring width", "earlywood width", "earlywood width"),  # ME037E
        ("latewood width", "width", "latewood width"),  # NY055L
        ("maximum density", "wood density", "wood density"),
        ("blue intensity", "", "blue intensity"),
    ],
)
def test_any_sign_of_another_measurement_channel_counts(variable, keywords, expected):
    metadata = parse_noaa_template(template(variable, Parameter_Keywords=keywords))
    assert excluded_rwl_channel("", metadata.parameter_keywords) == expected


def test_channel_and_years_in_a_tucson_header(tmp_path: Path):
    path = tmp_path / "me050.rwl"
    path.write_text(tucson_header("Maine", "1830 1889", channel="L") + rwl())
    embedded = parse_embedded_metadata(path)
    assert (embedded.site_name, embedded.species, embedded.species_name) == ("Ironbound Island", "PCRU", "Red Spruce")
    assert (embedded.state, embedded.elevation) == ("ME", 43.0)
    assert (embedded.latitude, embedded.longitude) == (pytest.approx(44.4), pytest.approx(-68 - 8 / 60))
    assert (embedded.first_year, embedded.last_year) == (1830, 1889)
    assert excluded_rwl_channel("", embedded.parameter_keywords) == "latewood width"

    # The template of NY055L has only the keyword "width". The header of the file is enough.
    (tmp_path / "me050-rwl-noaa.txt").write_text(template(Parameter_Keywords="width"))
    assert resolve_reference_metadata(path, "rwl").parameter_keywords == "latewood width"

    path.write_text(tucson_header("Maine", position="4472-06808") + rwl())
    embedded = parse_embedded_metadata(path)
    assert embedded.latitude is None and "is not in degrees and minutes" in embedded.warnings[0]


@pytest.mark.parametrize(
    "place, state",
    [
        ("New Hampshire", "NH"), ("N.Hampshire", "NH"), ("NEW HAMPSHIRE", "NH"), ("Massachusetts", "MA"),
        ("Mass.", "MA"), ("W. Virginia", "WV"), ("North Carolin", "NC"), ("ME, USA", "ME"), ("Québec", "QC"),
        ("ONTARIO CA", "ON"), ("New Brunswick", "NB"), ("District of C", "DC"),
        ("Miss.", ""), ("India", ""), ("Canada", ""), ("New", ""), ("Mainland Chin", ""), ("", ""),
    ],
)
def test_state_and_province_names(place, state):
    assert parse_noaa_template(template(Location=place)).state == state
    # Two letters or fewer after the record number are no header line.
    assert parse_noaa_template(tucson_header(place)).state == state


def test_written_header_reads_back(tmp_path: Path):
    path = tmp_path / "nh999.rwl"
    header = RWLHeader(
        site_id="NH999", site_name="Nancy Brook", species_code="PCRU", location="New Hampshire",
        elevation_m=850.0, latitude=44.12, longitude=-71.42, investigators="E. Cook",
    )
    write_rwl_file(path, [RingWidthSeries("NBA01", 1900, 1939, np.linspace(0.5, 1.5, 40), unit_mm=1.0)], header=header)
    metadata = parse_embedded_metadata(path)
    assert (metadata.site_name, metadata.species, metadata.state) == ("Nancy Brook", "PCRU", "NH")
    assert metadata.elevation == 850.0 and (metadata.first_year, metadata.last_year) == (1900, 1939)
    assert (metadata.latitude, metadata.longitude) == (pytest.approx(44.12, abs=0.01), pytest.approx(-71.42, abs=0.01))


def test_vocabularies_are_complete():
    assert len(STATE_CODES) == len(set(STATE_CODES)) == 50 + 1 + 13  # States, DC, provinces and territories
    assert len(SPECIES_CODES) == len(set(SPECIES_CODES)) == 157
    assert all(re.fullmatch("[A-Z]{4}", code) for code in SPECIES_CODES)
    assert set(NORTHEAST_STATES) <= {code.lower() for code in STATE_CODES}
    assert not set(NORTHEAST_SPECIES) - set(SPECIES_CODES) - {"FRAX"}


def test_canadian_codes_are_not_california(tmp_path: Path):
    assert [is_canadian(code) for code in ("cana042", "CAN716", "ca530", "canada")] == [True, True, False, False]
    assert remote_sidecar_url("CANA042", "rwl") == USA.replace("usa", "canada") + "/cana042-rwl-noaa.txt"
    assert remote_sidecar_url("ca530", "rwl") == f"{USA}/ca530-rwl-noaa.txt"
    folder = tmp_path / "ca"
    folder.mkdir()
    for name, state in (("ca530", "CA"), ("cana042", "")):
        (folder / f"{name}.rwl").write_text(rwl())
        assert resolve_reference_metadata(folder / f"{name}.rwl", "rwl").state == state


def test_floating_chronology_is_no_reference(tmp_path: Path):
    """WI013 counts its rings from year 1. They grew about 12,000 years ago."""
    (tmp_path / "me050.rwl").write_text(tucson_header("Maine", "1830 1889") + rwl())
    (tmp_path / "wi013.rwl").write_text(tucson_header("Wisconsin") + rwl(start=1))
    (tmp_path / "wi013-rwl-noaa.txt").write_text(
        template(Location="Wisconsin", Time_Unit="cal yr BP", First_Year="12000", Last_Year="11750")
    )
    (tmp_path / "wi014.rwl").write_text(tucson_header("Wisconsin", "-9999-9940") + rwl(start=1))
    index = ChronologyIndex(tmp_path)
    assert [entry.site_id for entry in index.entries] == ["ME050"]
    assert index.excluded_channels == {
        "wi013.rwl": "floating chronology, years in cal yr BP",
        "wi014.rwl": "floating chronology, header years -9999 to -9940, ring years 1 to 60",
    }
    assert index.skipped_files == ()


def test_header_years_that_differ_from_the_rings_are_reported(tmp_path: Path):
    (tmp_path / "me050.rwl").write_text(tucson_header("Maine", "1825 1889") + rwl())
    entry = ChronologyIndex(tmp_path).entries[0]
    assert entry.parser_warnings == ["The header gives the years 1825 to 1889, the rings have 1830 to 1889."]


def test_offline_rebuild_keeps_what_an_earlier_template_said(tmp_path: Path, monkeypatch):
    """Only the NOAA template of CANA651 names its channel. Its file header does not."""
    from types import SimpleNamespace

    replies = {
        "me050": template(Tree_Species_Code="TSCA"),
        "cana651": template("latewood density", Location="Quebec", Parameter_Keywords="latewood density"),
    }

    def reply(url, timeout, **_):
        text = replies[url.rsplit("/", 1)[1].split("-")[0]]
        return SimpleNamespace(status_code=200, text=text, content=text.encode(), raise_for_status=lambda: None)

    monkeypatch.setattr("requests.get", reply)
    raw = tucson_header("Wrong place").replace("Ironbound Island", "Iron Id.        ")
    for name in replies:
        (tmp_path / f"{name}.rwl").write_text(raw + rwl())
    online = ChronologyIndex(tmp_path, allow_remote_metadata=True)
    entry = online.entries[0]
    assert (entry.site_name, entry.species, entry.state) == ("Ironbound Island", "TSCA", "ME")
    assert online.excluded_channels == {"cana651.rwl": "latewood density"}

    # Another file in the folder causes a rebuild. NOAA is not available now.
    monkeypatch.setattr("requests.get", lambda *a, **k: pytest.fail("no request is allowed"))
    conflict = "The species is TSCA in the remote and PCRU in the embedded metadata."
    assert conflict in entry.parser_warnings
    (tmp_path / "vt999.rwl").write_text(rwl())
    offline = ChronologyIndex(tmp_path)
    assert offline.entries[0] == entry and len(offline) == 2
    assert offline.excluded_channels == online.excluded_channels

    # New content keeps the metadata of its site, but not the old warnings.
    (tmp_path / "me050.rwl").write_text(raw + rwl(length=80))
    offline = ChronologyIndex(tmp_path)
    entry = offline.entries[0]
    assert len(offline) == 2 and entry.end_year == 1909 and conflict not in entry.parser_warnings
    assert (entry.site_name, entry.species, entry.state) == ("Ironbound Island", "TSCA", "ME")
    assert entry.latitude == 44.39166 and entry.material_group == "hemlock"
    assert offline.excluded_channels == online.excluded_channels

    # Other content under the same name has to show its channel again.
    (tmp_path / "cana651.rwl").write_text(raw + rwl(length=80))
    assert not ChronologyIndex(tmp_path).excluded_channels


def test_enrichment_adds_coordinates_to_an_index_without_them(tmp_path: Path):
    path = tmp_path / "me050.rwl"
    path.write_text(rwl())
    index = ChronologyIndex(tmp_path)
    entry = index.entries[0]
    entry.species, entry.site_name = "PCRU", "Old name"
    (tmp_path / "me050-rwl-noaa.txt").write_text(template(Tree_Species_Code="TSCA"))
    assert index.enrich_missing_metadata() > 0
    entry = index.entries[0]
    assert (entry.site_name, entry.species, entry.material_group) == ("Ironbound Island", "TSCA", "hemlock")
    assert (entry.latitude, entry.longitude, entry.elevation) == (44.39166, -68.137593, 43.0)
    warnings = list(entry.parser_warnings)
    assert index.enrich_missing_metadata() == 0 and index.entries[0].parser_warnings == warnings
    assert json.loads(json.dumps(index._entry_to_dict(entry)))["latitude"] == 44.39166


def test_tracked_manifest_has_positions_and_one_family_for_each_place():
    from dendro.crossdating.matcher import CrossdateMatcher

    index = ChronologyIndex()
    index.load_manifest(Path(__file__).parents[1] / "data/reference/.dendro-reference-manifest.json")
    assert len(index) == 151
    for entry in index.entries:
        assert 40.4 < entry.latitude < 47.5 and -79.8 < entry.longitude < -66.9, entry.site_id
    # The matcher needs two families. Collections from one place must not count as two.
    family = {e.site_id: CrossdateMatcher._normalize_reference_family(e.site_name) for e in index.entries}
    assert family["ME017"] == family["ME018"] == family["ME050"]  # Ironbound Island
    assert family["NY003"] == family["NY005"] == family["NY025"]  # Mohonk Lake
    # These have the same trees under different names at NOAA.
    assert family["MA016"] == family["MA020"]
    assert family["ME033"] == family["ME034"] == family["ME035"]
