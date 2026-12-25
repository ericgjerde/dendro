"""
Metadata helpers for local and NOAA-hosted reference files.

Each field comes from the first of these sources that has it:
1. The NOAA template next to the data file (the "sidecar")
2. The same template from NOAA, if the caller allows a request
3. The header inside the data file
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

import requests

from .noaa import fetch_file, folder_url

# Species with a tree-ring study in North America in NOAA's catalog, 2026-12-23.
SPECIES_CODES = """
    ABAM ABBA ABBI ABCO ABDU ABGR ABJA ABLA ABMA ABPR ABSP ACRU ACSA ACSH ALCR ALSP BEAK BEAL BELE BEPA BESP
    CADE CADN CANO CEOD CESA CHLA CHNO CHTH CISP CRLE CYGL CYOV CYTE FAGR FRAM FRNI FRSP GEAM HIAL JACO JGNI
    JUOC JUOS JUSC JUSP JUVI LADE LAGM LALA LALY LAOC LASI LITU MEGL MIAC PCAB PCCH PCEN PCGL PCGN PCMA PCPU
    PCRU PCSI PCSP PIAL PIAR PIAZ PIBA PIBN PICH PICL PICM PICO PICU PIEC PIED PIEL PIEN PIFL PIGR PIHR PIJE
    PILA PILO PIMC PIMO PIMR PIMT PIMX PIMZ PINL PIOO PIPA PIPC PIPO PIPS PIPT PIPU PIRE PIRI PIRU PISA PISF
    PISI PISP PIST PITA PITE PITO PIVI PLOC PLRA PPBA PPDE PPFR PPGR PPTR PROS PRSP PSMA PSME QUAL QUBN QUCO
    QUDG QUFA QUGA QUKE QULO QULY QUMA QUMU QUPA QUPR QURU QUSH QUSP QUST QUVE SAPC SASP SEGI SISA SOCH SWMC
    TADI TAMU TEPA THOC THPL TRTU TSCA TSCR TSHE TSME
""".split()

STATE_NAMES = {
    "ALABAMA": "AL", "ALASKA": "AK", "ARIZONA": "AZ", "ARKANSAS": "AR", "CALIFORNIA": "CA",
    "COLORADO": "CO", "CONNECTICUT": "CT", "DELAWARE": "DE", "DISTRICT OF COLUMBIA": "DC",
    "WASHINGTON DC": "DC", "FLORIDA": "FL", "GEORGIA": "GA", "HAWAII": "HI", "IDAHO": "ID",
    "ILLINOIS": "IL", "INDIANA": "IN", "IOWA": "IA", "KANSAS": "KS", "KENTUCKY": "KY",
    "LOUISIANA": "LA", "MAINE": "ME", "MARYLAND": "MD", "MASSACHUSETTS": "MA", "MICHIGAN": "MI",
    "MINNESOTA": "MN", "MISSISSIPPI": "MS", "MISSOURI": "MO", "MONTANA": "MT", "NEBRASKA": "NE",
    "NEVADA": "NV", "NEW HAMPSHIRE": "NH", "NEW JERSEY": "NJ", "NEW MEXICO": "NM", "NEW YORK": "NY",
    "NORTH CAROLINA": "NC", "NORTH DAKOTA": "ND", "OHIO": "OH", "OKLAHOMA": "OK", "OREGON": "OR",
    "PENNSYLVANIA": "PA", "RHODE ISLAND": "RI", "SOUTH CAROLINA": "SC", "SOUTH DAKOTA": "SD",
    "TENNESSEE": "TN", "TEXAS": "TX", "UTAH": "UT", "VERMONT": "VT", "VIRGINIA": "VA",
    "WASHINGTON": "WA", "WEST VIRGINIA": "WV", "WISCONSIN": "WI", "WYOMING": "WY",
    "ALBERTA": "AB", "BRITISH COLUMBIA": "BC", "MANITOBA": "MB", "NEW BRUNSWICK": "NB",
    "NEWFOUNDLAND": "NL", "NEWFOUNDLAND AND LABRADOR": "NL", "LABRADOR": "NL", "NOVA SCOTIA": "NS",
    "NORTHWEST TERRITORIES": "NT", "NUNAVUT": "NU", "ONTARIO": "ON", "PRINCE EDWARD ISLAND": "PE",
    "QUEBEC": "QC", "SASKATCHEWAN": "SK", "YUKON": "YT", "YUKON TERRITORY": "YT",
}
STATE_CODES = list(dict.fromkeys(STATE_NAMES.values()))
US_STATE_CODES = STATE_CODES[:51]  # With DC. The provinces and territories of Canada follow.


def _letters(text: str) -> str:
    return re.sub(r"[^A-Z]", "", unicodedata.normalize("NFKD", text).upper())


_STATE_KEYS = {code: code for code in STATE_CODES} | {_letters(name): code for name, code in STATE_NAMES.items()}
# "N.Hampshire" and "W. Virginia"
_STATE_KEYS |= {name[0] + _letters(name.split(" ", 1)[1]): code for name, code in STATE_NAMES.items() if " " in name}


def reference_species(code: str, *, collection: str) -> str:
    """Translate a source code into the NOAA reference vocabulary."""
    # HF409 identifies A. saccharum as ACSA. NOAA ACSA means A. saccharinum.
    return "ACSH" if (collection, code) == ("HF409", "ACSA") else code


def _state_from_location(value: str) -> str:
    """Read a state or province from text such as "ME, USA", "N.Hampshire", "Mass." or "ONTARIO CA"."""
    place = re.split(r",|\s{2,}", value.strip(), maxsplit=1)[0]
    for text in (value, place):
        if code := _STATE_KEYS.get(_letters(text)):
            return code
    # An abbreviation, or a name cut at the end of the 13 columns of a Tucson header.
    if place.endswith(".") or len(place) == 13:
        key = _letters(place)
        codes = {code for name, code in _STATE_KEYS.items() if len(key) > 2 and name.startswith(key)}
        if len(codes) == 1:
            return codes.pop()
    for name, code in STATE_NAMES.items():
        if place.upper().startswith(name + " "):
            return code
    return ""


# Exact RWL bytes from docs/resources/reference-sources.csv. Old downloads lack
# sidecars. A filename suffix alone cannot identify a measurement channel.
AUDITED_STATE_CORRECTIONS = {
    "30d849f0150119c0ffa07bd00cb85d63945ba77ca1fa8aaab79dafdc3a9405bb": "ME",  # Wonderland
    "6f1d4fb75a23ec995e293f975e9898426745bb07d839ac8022c297f9d53af659": "NY",  # Mohonk Preserve
}
# In manifests before version 5, these did not have the name of the other files from the same place or trees.
AUDITED_SITE_NAMES = {
    # ME050, with ME017 and ME018. Its title has the malformed species "PIRUE", so it had its file name.
    "a900680c1e7b7810414f736a03d92f2dbb7eedc6b09da9aadc06f2c40f3c46ec": "Ironbound Island",
    # NY025, with NY003 and NY005. Its title is "Mohonk Lake 1996 Update".
    "c0a26a138edbf0abf63bf6374993135101cb774bfd43ac76e02369eedd3e52e1": "Mohonk Lake",
    # MA020, with MA016. NOAA has the same 31 series under two names.
    "95994e74a514af2ac28629d37c5514a2d8ea15d76aa3f0dfde74880f0cb06b78": "Tekoa Mountain",
    # ME034, with ME033, which has 15 of its 20 series.
    "f7833cc89e38d3de9a9116b2bf3c4a66ae453ff1ca91c16927ab907adb0254d3": "Acadia National Park Regional",
    # ME035, with ME033, which has 14 of its 20 series.
    "3cff6d49529e1c9ae69b69489828a375bc98aa75cde8efae6c7d27383993e92d": "Acadia National Park Regional",
}
_AUDITED_CHANNELS = {
    "e50f9fc26c42ac7e373219b86dcdade64640f0b597f08e14ca243342eda90ffd": "earlywood density",  # ME005E
    "54c1065a08bc414076e8df6cf538aa6690da4b4b688a8d3878165138c9b1e863": "latewood width",  # ME005L
    "e9db342d37030f3b3a574c11d30940bf69437666922e3d59a7ecb2e14171a26a": "minimum density",  # ME005N
    "2ec382dab643172f2a96a2ec47395938d69e11aa9fdbc10f41aab93a562df571": "maximum density",  # ME005X
    "a2eab026dda84a28f90d599a9bf96da07c0e529fd3c6bc2ce9b66bcc519618eb": "earlywood density",  # ME010E
    "2154a47ae694eb7adb85a37a94e65da9d92908bedf476762354625ff95e9af84": "latewood width",  # ME010L
    "6861f31ac06711bf6d79097e6427880477c3d7e287f75b68f0309421259f0ac2": "minimum density",  # ME010N
    "9a131c0b066f582739b2c08f8bacf5f5198408035fa13e07abcbbc9fdf810009": "maximum density",  # ME010X
    # ME015. NOAA labels it "total ring width". It runs against earlywood plus latewood width of the same trees.
    "d51f772ac8b74ca9c0c01062f566b792e513368f7123ee630b72e04d5f32fd74": "density, labelled as ring width",
    "b1771b378a268e564db100f3aecc2be275b065e0d7b06adcedadf784eceba34f": "earlywood density",  # ME015E
    "91ccb94f119e455dfaf97a6fa0909cbc3d673e0fd32f74dd0d05633747e3de95": "latewood width",  # ME015L
    "63ffdb865b97cffe3b7285c6d9ad07f7c47c4207a423b071a98447ba7110fe11": "minimum density",  # ME015N
    "7a1f621a82ad175cb1021ddac3a52d1e6d508b9aeefe1568a454e0e3c57d6e0e": "maximum density",  # ME015X
    "757e13456627b7dff6573e41e7e94452bd6b9a4afa6803aee4702d0dd147e2d0": "earlywood width",  # ME037E
    "b30f92f0b56ee7b03d98219381ca29f1257db3555b6aed5f6e474d5c24f194ab": "latewood width",  # ME037L
}
# Files whose published years are wrong. docs/archive-errors.md has the evidence.
AUDITED_DATING_ERRORS = {
    # ME041. 19 of 21 independent cedar sites match best one year earlier.
    "89fb087ee3478b2057cb988692604564655b034e6dd0d420a794b6ca256927be": "its years are one too late",
}


# Words for a measurement that is not the width of the whole ring. Some Tucson headers have "DENSITY_MAXIMUM".
_OTHER_CHANNEL = re.compile(
    r"\b(?:(?:early|late)[ -]?wood(?: width| density)?|(?:(?:mini|maxi)mum )?density(?:_\w+)?"
    r"|width_(?:early|late)|blue intensity)\b",
    re.I,
)
# Column 62 of the second Tucson header record.
_CHANNEL_CODES = {
    "E": "earlywood width", "L": "latewood width", "X": "maximum density", "N": "minimum density",
    "I": "earlywood density", "T": "latewood density", "P": "percent latewood", "B": "blue intensity",
}


def excluded_rwl_channel(source_sha256: str, parameter_keywords: str = "") -> str:
    """Quarantine alternate measurements even when a variable row says total width."""
    keywords = parameter_keywords.strip().lower()
    if _OTHER_CHANNEL.search(keywords):
        return keywords
    return _AUDITED_CHANNELS.get(source_sha256, "")


@dataclass
class ReferenceMetadata:
    site_id: str
    site_name: str = ""
    species: str = ""
    state: str = ""  # State or province code
    latitude: float | None = None
    longitude: float | None = None
    elevation: float | None = None
    provenance_url: str = ""
    study_metadata_url: str = ""
    source: str = ""
    parameter_keywords: str = ""
    warnings: list[str] = field(default_factory=list)
    title_site: str = ""  # Name of the place in the title of the study
    title_species: str = ""  # Species code in the title of the study
    species_name: str = ""
    collection_name: str = ""
    investigators: str = ""
    first_year: int | None = None
    last_year: int | None = None
    time_unit: str = ""
    doi: str = ""
    data_url: str = ""

    @property
    def has_calendar_years(self) -> bool:
        """False for a floating chronology, for example one in years before present."""
        return not self.time_unit or bool(re.search(r"\b(?:CE|AD)\b", self.time_unit.upper()))

    def merge(self, other: ReferenceMetadata) -> ReferenceMetadata:
        """Fill the empty fields from a source of lower rank, and report where the two disagree."""
        for name in ("species", "state"):
            mine, theirs = getattr(self, name), getattr(other, name)
            if mine and theirs and mine != theirs:
                self.warnings.append(f"The {name} is {mine} in the {self.source} and {theirs} in the {other.source} metadata.")
        # Two sources against one. NOAA's MI031 template has PIST, but its title and its file have TSCA.
        if other.species and other.species == self.title_species != self.species:
            self.warnings.append(f"The species {other.species} is used, because the title has it too.")
            self.species, self.species_name = other.species, other.species_name
        if None not in (self.latitude, self.longitude, other.latitude, other.longitude) and (
            abs(self.latitude - other.latitude) > 0.25 or abs(self.longitude - other.longitude) > 0.25
        ):
            self.warnings.append(
                f"The position is {self.latitude:.2f}, {self.longitude:.2f} in the {self.source} "
                f"and {other.latitude:.2f}, {other.longitude:.2f} in the {other.source} metadata."
            )
        if None not in (self.elevation, other.elevation) and abs(self.elevation - other.elevation) > 100:
            self.warnings.append(
                f"The elevation is {self.elevation:g} m in the {self.source} and {other.elevation:g} m in the {other.source} metadata."
            )
        # One source that names another channel is enough. NOAA's NY055E template has only the keyword "width".
        if _OTHER_CHANNEL.search(other.parameter_keywords) and not _OTHER_CHANNEL.search(self.parameter_keywords):
            self.parameter_keywords = other.parameter_keywords

        for name in (
            "site_name", "species", "state", "latitude", "longitude", "elevation", "provenance_url",
            "study_metadata_url", "parameter_keywords", "title_site", "title_species", "species_name",
            "collection_name", "investigators", "first_year", "last_year", "time_unit", "doi", "data_url",
        ):
            if getattr(self, name) in (None, ""):
                setattr(self, name, getattr(other, name))
        self.source = ",".join(sorted(filter(None, (*self.source.split(","), other.source))))
        self.warnings.extend(other.warnings)
        return self


def decode_text(raw: bytes) -> str:
    """Decode a NOAA file. Bytes that are not UTF-8 are Latin-1, so each one keeps its column."""
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        return raw.decode("latin-1")


# A series ID and numbers only. Header lines have words.
_DATA_LINE = re.compile(r"^\S.{0,7}\s*-?\d{1,4}(?:\s+-?\d+)+\s*$")


def parse_embedded_metadata(filepath: str | Path) -> ReferenceMetadata:
    """Parse embedded NOAA header metadata from a local file, if present."""
    filepath = Path(filepath)
    metadata = ReferenceMetadata(site_id=filepath.stem[:8].upper())

    try:
        text = decode_text(filepath.read_bytes())
    except OSError as exc:
        metadata.warnings.append(f"Could not read embedded metadata: {exc}")
        return metadata

    lines = []
    for line in text.splitlines()[:120]:
        if _DATA_LINE.match(line):
            break
        lines.append(line)
    if not lines:
        return metadata

    return metadata.merge(parse_noaa_template("\n".join(lines), site_id=metadata.site_id, source="embedded"))


# "# Fritts - Nancy Brook - PCRU - ITRDB NH001"
_TITLE = re.compile(r"#\s+.+?\s+-\s+(?P<site>.+)\s+-\s+(?P<species>\S+)\s+-\s+ITRDB\s+(?P<site_id>[A-Z0-9]+)")
_FIELD = re.compile(r"#?\s*([A-Za-z]\w*):\s*(.*)")
_FIELD_NAMES = {
    "state": "location", "elevation": "elevation_m",
    "earliest_year": "first_year", "most_recent_year": "last_year",
}


def parse_noaa_template(text: str, site_id: str = "", source: str = "") -> ReferenceMetadata:
    """
    Parse the header of a NOAA template or of a Tucson file.

    A labelled field of the template has precedence over the title and over the
    Tucson header records. A value that cannot be right is left out, and
    ``warnings`` says why.
    """
    metadata = ReferenceMetadata(site_id=site_id.upper(), source=source)
    fields: dict[str, str] = {}
    records: dict[str, str] = {}

    for number, raw_line in enumerate(text.splitlines()):
        if number >= 120 and not raw_line.startswith("#"):
            break
        line = raw_line.strip()

        # The first line is the title. A later note can cite another study in the same form.
        if not metadata.title_site and len(line) < 400 and (title := _TITLE.match(line)):
            metadata.title_site, metadata.title_species = title["site"].strip(), title["species"]
            metadata.site_id = title["site_id"]
        elif line.startswith("##"):
            # "## NHA01_raw<tab>earlywood width,,,millimeter,..."
            if channel := _OTHER_CHANNEL.search(raw_line.split(",", 1)[0]):
                fields.setdefault("channel", channel[0].lower())
        elif labelled := _FIELD.match(line):
            name, value = labelled[1].lower(), labelled[2].strip()
            name = _FIELD_NAMES.get(name, name)
            if value and fields.setdefault(name, value) != value and name in _SINGLE_FIELDS:
                metadata.warnings.append(f"The header has two values for {labelled[1]}: {fields[name]!r} and {value!r}.")
        elif not line.startswith("#"):
            # A Tucson header line has the station ID, the record number and then text.
            record = re.match(r"(?:.{6} |\S{1,8}\s+)([12])\s(?=.*[A-Za-z]{2})", raw_line)
            if record:
                records.setdefault(record[1], raw_line)

    header = _parse_tucson_records(records, metadata.warnings)
    metadata.site_name = _place_name(metadata.title_site, fields.get("site_name", "")) or header.site_name
    metadata.species = _species_code(fields, metadata.title_species, metadata.warnings) or header.species
    metadata.state = _state_from_location(fields.get("location", "")) or header.state
    metadata.species_name = fields.get("species_name", "") or header.species_name
    metadata.collection_name = fields.get("collection_name", "")
    metadata.investigators = fields.get("investigators", "")
    metadata.provenance_url = fields.get("noaa_landing_page", "")
    metadata.study_metadata_url = fields.get("study_level_json_metadata", "")
    metadata.data_url = fields.get("data_download_resource", "")
    metadata.doi = fields.get("dataset_doi", "") or fields.get("doi", "")

    keywords = fields.get("parameter_keywords", "")
    channel = fields.get("channel", "") or header.parameter_keywords
    metadata.parameter_keywords = channel if channel and not _OTHER_CHANNEL.search(keywords) else keywords

    metadata.time_unit = fields.get("time_unit", "")
    if metadata.has_calendar_years:
        metadata.first_year, metadata.last_year = _years(fields, metadata.warnings)
        if metadata.first_year is None:
            metadata.first_year, metadata.last_year = header.first_year, header.last_year

    in_north_america = bool(metadata.state) or "/northamerica/" in metadata.data_url
    if any(name in fields for name in _LATITUDES + _LONGITUDES):
        metadata.latitude, metadata.longitude = _position(fields, in_north_america, metadata.warnings)
    else:
        metadata.latitude, metadata.longitude = header.latitude, header.longitude
        if metadata.latitude is None:
            metadata.latitude, metadata.longitude = _written_position(text)
    metadata.elevation = _elevation(fields, metadata.warnings) if "elevation_m" in fields else header.elevation
    return metadata


_LATITUDES = ("southernmost_latitude", "northernmost_latitude")
_LONGITUDES = ("westernmost_longitude", "easternmost_longitude")
_SINGLE_FIELDS = {
    "site_name", "location", "elevation_m", "collection_name", "first_year", "last_year", "time_unit",
    "tree_species_code", "parameter_keywords", *_LATITUDES, *_LONGITUDES,
}


def _place_name(title: str, site: str) -> str:
    """
    Choose the name of the place from the title of the study and from Site_Name.

    Site_Name has a number when the place has more than one collection: ME050 is
    "Ironbound Island" in the title and "Ironbound Island 2" in Site_Name. Old
    titles end with words such as "Update". The matcher compares these names to
    find the collections of one place. If one name only extends the other, the
    shorter one is the place. Otherwise Site_Name has precedence.
    """
    site = " ".join(site.split())
    if not title or not site:
        return site or title
    title_words, site_words = (re.findall(r"[a-z0-9]+", name.lower()) for name in (title, site))
    if len(title_words) < len(site_words) and site_words[:len(title_words)] == title_words:
        return title
    return site


def _species_code(fields: dict[str, str], title_species: str, warnings: list[str]) -> str:
    code = fields.get("tree_species_code", "") or fields.get("species", "")
    if code and not re.fullmatch(r"[A-Z]{4}", code):
        warnings.append(f"The header has {code!r} where a species code belongs.")
        code = ""
    if title_species and title_species != code:
        if code:
            warnings.append(f"The title has the species {title_species}, Tree_Species_Code has {code}.")
        elif re.fullmatch(r"[A-Z]{4}", title_species):
            code = title_species
        else:
            warnings.append(f"The title has {title_species!r} where a species code belongs.")
    return code


def _number(fields: dict[str, str], name: str, warnings: list[str]) -> float | None:
    text = fields.get(name, "")
    if text.lower() in ("", "none", "na", "nan") or re.fullmatch(r"-9{3,}(?:\.0*)?", text):
        return None
    try:
        return float(text)
    except ValueError:
        warnings.append(f"{name} is {text!r}, which is not a number.")
        return None


def _years(fields: dict[str, str], warnings: list[str]) -> tuple[int | None, int | None]:
    first, last = (_number(fields, name, warnings) for name in ("first_year", "last_year"))
    if first is None or last is None:
        return None, None
    if first > last:
        warnings.append(f"The first year {first:.0f} is after the last year {last:.0f}. Both are left out.")
        return None, None
    return int(first), int(last)


def _elevation(fields: dict[str, str], warnings: list[str]) -> float | None:
    elevation = _number(fields, "elevation_m", warnings)
    if elevation is not None and not -100 <= elevation <= 6200:
        warnings.append(f"The elevation {elevation:g} m is impossible. It is left out.")
        return None
    return elevation


def _position(
    fields: dict[str, str], in_north_america: bool, warnings: list[str]
) -> tuple[float | None, float | None]:
    """The midpoint of the bounds of the site, or no position if a bound cannot be right."""
    south, north = (_number(fields, name, warnings) for name in _LATITUDES)
    west, east = (_number(fields, name, warnings) for name in _LONGITUDES)
    if None in (south, north, west, east):
        return None, None
    if south > north or west > east:
        problem = "has its bounds in the wrong order"
    else:
        problem = _position_problem((south + north) / 2, (west + east) / 2, in_north_america)
    if problem:
        warnings.append(f"The position {south:g} to {north:g}, {west:g} to {east:g} {problem}. It is left out.")
        return None, None
    return (south + north) / 2, (west + east) / 2


def _position_problem(latitude: float, longitude: float, in_north_america: bool) -> str:
    if not (-90 <= latitude <= 90 and -180 <= longitude <= 180):
        return "is impossible"
    # The Aleutian Islands go past 180 degrees.
    if in_north_america and not (5 <= latitude <= 84 and (longitude <= -50 or longitude >= 172)):
        return "is not in North America; a sign can be wrong"
    return ""


def _parse_tucson_records(records: dict[str, str], warnings: list[str]) -> ReferenceMetadata:
    """
    Read the first two header records of a Tucson file.

    Record 1 has the site name in columns 10-61 and the species code in columns
    62-65. Record 2 has the state in columns 10-22, the species name in 23-40, the
    elevation in 41-45, the position in 48-57 as ddmm-dddmm, the measurement type
    in 62 and the years in 68-76. Many files are off by some columns.
    """
    header = ReferenceMetadata(site_id="")
    one, two = records.get("1", ""), records.get("2", "")
    if one:
        in_columns = one[6:9] == " 1 "
        text = one[9:61] if in_columns else re.sub(r"^\S+\s+1\s+", "", one)
        code = one[61:65] if in_columns else ""
        if code not in SPECIES_CODES:
            words = re.findall(r"\w+", text)
            code = words[-1] if len(words) > 1 and words[-1] in SPECIES_CODES else ""
            text = re.sub(rf"\s{code}\W*$", "", text) if code else text
        if channel := _OTHER_CHANNEL.search(text):
            header.parameter_keywords = channel[0].lower()
        # "Armstrong DENSITY_MAXIMUM PCGL -"
        header.site_name = " ".join(re.split(r"\b(?:WIDTH|DENSITY)_", text)[0].split())
        header.species = code
    if two:
        in_columns = two[6:9] == " 2 "
        place = two[9:22] if in_columns else re.sub(r"^\S+\s+2\s+", "", two)
        header.state = _state_from_location(place)
        header.species_name = two[22:40].strip() if in_columns else ""
        if elevation := re.search(r"(\d{1,4}(?:\.\d+)?)\s*M\b", two[36:50].upper()):
            header.elevation = float(elevation[1])
        if place := re.search(r"(?<!\d)(\d\d)(\d\d)(?:\s*-|N)\s*(\d{2,3})(\d\d)(?!\d)", two[40:63]):
            lat_deg, lat_min, lon_deg, lon_min = map(int, place.groups())
            if lat_min < 60 and lon_min < 60:
                header.latitude = lat_deg + lat_min / 60
                header.longitude = -(lon_deg + lon_min / 60)
            else:
                warnings.append(f"The position {place[0]!r} of the file header is not in degrees and minutes. It is left out.")
        if in_columns:
            channel = _CHANNEL_CODES.get(two[61:62], "")
            header.parameter_keywords = channel or header.parameter_keywords
            header.first_year, header.last_year = _header_years(two[63:])
    return header


def _header_years(text: str) -> tuple[int | None, int | None]:
    """Read "1704 2002", "-12000-11750" or "715-2010"."""
    years = re.search(r"(-?\d{1,5})\s*(-?)\s*(\d{1,5})\s*$", text)
    if not years:
        return None, None
    first = int(years[1])
    for last in (int(years[2] + years[3]), int(years[3])):
        if first <= last:
            return first, last
    return None, None


def _written_position(text: str) -> tuple[float | None, float | None]:
    """Read a position such as "44 10 N ... 71 30 W" from free text."""
    latitude = re.search(r"(\d{2})[°\s](\d{2})['′\s]?\s*N", text, re.I)
    longitude = re.search(r"(\d{2,3})[°\s](\d{2})['′\s]?\s*W", text, re.I)
    if not latitude or not longitude:
        return None, None
    return int(latitude[1]) + int(latitude[2]) / 60, -(int(longitude[1]) + int(longitude[2]) / 60)


def local_sidecar_path(filepath: str | Path, file_type: str) -> Path:
    """Return the expected local NOAA sidecar path for a reference file."""
    filepath = Path(filepath)
    return filepath.with_name(f"{filepath.stem}-{file_type}-noaa.txt")


def load_local_sidecar(filepath: str | Path, file_type: str) -> ReferenceMetadata:
    """Load metadata from a local NOAA sidecar, if present."""
    filepath = Path(filepath)
    sidecar = local_sidecar_path(filepath, file_type)
    if not sidecar.exists():
        return ReferenceMetadata(site_id=filepath.stem[:8].upper())

    try:
        text = decode_text(sidecar.read_bytes())
    except OSError as exc:
        metadata = ReferenceMetadata(site_id=filepath.stem[:8].upper(), source="sidecar")
        metadata.warnings.append(f"Could not read local sidecar {sidecar.name}: {exc}")
        return metadata
    return parse_noaa_template(text, site_id=filepath.stem[:8].upper(), source="sidecar")


def is_canadian(site_code: str) -> bool:
    """ITRDB codes of Canadian sites are "can716", "cana042" and "cana". The code "ca530" is a site in California."""
    return bool(re.match(r"cana?(\d|$)", site_code, re.I))


def remote_sidecar_url(site_id: str, file_type: str) -> str:
    """Return the NOAA sidecar URL for a site/file type pair."""
    folder = folder_url(file_type, "canada" if is_canadian(site_id) else "usa")
    return f"{folder}{site_id.lower()}-{file_type}-noaa.txt"


def fetch_remote_sidecar(site_id: str, file_type: str) -> ReferenceMetadata:
    """Fetch a NOAA sidecar text file and parse metadata from it."""
    url = remote_sidecar_url(site_id, file_type)
    metadata = ReferenceMetadata(site_id=site_id.upper())

    try:
        text = decode_text(fetch_file(url, waits=(1,)))
        return parse_noaa_template(text, site_id=site_id.upper(), source="remote").merge(
            ReferenceMetadata(site_id=site_id.upper(), provenance_url=url)
        )
    except (requests.RequestException, ValueError) as exc:
        metadata.warnings.append(f"Could not fetch remote metadata: {exc}")
        return metadata


def resolve_reference_metadata(
    filepath: str | Path,
    file_type: str,
    *,
    allow_remote: bool = False,
) -> ReferenceMetadata:
    """Resolve best-effort metadata for a local reference file."""
    filepath = Path(filepath)
    site_id = filepath.stem[:8].upper()
    embedded = parse_embedded_metadata(filepath)
    resolved = ReferenceMetadata(site_id=site_id).merge(load_local_sidecar(filepath, file_type))

    # The header of a data file can be a NOAA template too. Then a request adds nothing.
    if allow_remote and not (resolved.species and resolved.site_name) and not embedded.title_site:
        resolved.merge(fetch_remote_sidecar(site_id, file_type))
    resolved.merge(embedded)

    if not resolved.state:
        parent = filepath.parent.name.upper()
        if parent in STATE_CODES and not (parent == "CA" and is_canadian(site_id)):
            resolved.state = parent

    return resolved
