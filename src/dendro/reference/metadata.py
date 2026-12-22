"""
Metadata helpers for local and NOAA-hosted reference files.

This module resolves reference metadata from three sources, in order:
1. Embedded NOAA template headers inside local files
2. Local NOAA sidecar text files downloaded alongside the main data file
3. Optional remote NOAA sidecar text files for bundled datasets that predate
   the new downloader behavior
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import requests

ITRDB_MEASUREMENTS_BASE = (
    "https://www.ncei.noaa.gov/pub/data/paleo/treering/measurements/northamerica/usa/"
)
ITRDB_CHRONOLOGIES_BASE = (
    "https://www.ncei.noaa.gov/pub/data/paleo/treering/chronologies/northamerica/usa/"
)

SPECIES_CODES = [
    "PIST",
    "TSCA",
    "QUAL",
    "QURU",
    "PCRU",
    "PIRE",
    "PIRI",
    "THOC",
    "ACSA",
    "ACSH",
    "FRAX",
    "CADN",
]

STATE_NAMES = {
    "CONNECTICUT": "CT",
    "MASSACHUSETTS": "MA",
    "MAINE": "ME",
    "NEW HAMPSHIRE": "NH",
    "NEW YORK": "NY",
    "RHODE ISLAND": "RI",
    "VERMONT": "VT",
    "PENNSYLVANIA": "PA",
    "NEW JERSEY": "NJ",
    "TENNESSEE": "TN",
}
STATE_CODES = list(STATE_NAMES.values())


def reference_species(code: str, *, collection: str) -> str:
    """Translate a source code into the NOAA reference vocabulary."""
    # HF409 identifies A. saccharum as ACSA. NOAA ACSA means A. saccharinum.
    return "ACSH" if (collection, code) == ("HF409", "ACSA") else code


def _state_from_location(value: str) -> str:
    location = value.strip().upper()
    for name, code in STATE_NAMES.items():
        if location == code or location == name or location.startswith((name + ",", name + " ")):
            return code
    return ""


# Exact RWL bytes from docs/resources/reference-sources.csv. Old downloads lack
# sidecars. A filename suffix alone cannot identify a measurement channel.
AUDITED_STATE_CORRECTIONS = {
    "30d849f0150119c0ffa07bd00cb85d63945ba77ca1fa8aaab79dafdc3a9405bb": "ME",  # Wonderland
    "6f1d4fb75a23ec995e293f975e9898426745bb07d839ac8022c297f9d53af659": "NY",  # Mohonk Preserve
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
    "b1771b378a268e564db100f3aecc2be275b065e0d7b06adcedadf784eceba34f": "earlywood density",  # ME015E
    "91ccb94f119e455dfaf97a6fa0909cbc3d673e0fd32f74dd0d05633747e3de95": "latewood width",  # ME015L
    "63ffdb865b97cffe3b7285c6d9ad07f7c47c4207a423b071a98447ba7110fe11": "minimum density",  # ME015N
    "7a1f621a82ad175cb1021ddac3a52d1e6d508b9aeefe1568a454e0e3c57d6e0e": "maximum density",  # ME015X
    "757e13456627b7dff6573e41e7e94452bd6b9a4afa6803aee4702d0dd147e2d0": "earlywood width",  # ME037E
    "b30f92f0b56ee7b03d98219381ca29f1257db3555b6aed5f6e474d5c24f194ab": "latewood width",  # ME037L
}


def excluded_rwl_channel(source_sha256: str, parameter_keywords: str = "") -> str:
    """Quarantine alternate measurements even when a variable row says total width."""
    keywords = parameter_keywords.strip().lower()
    if re.search(r"\b(?:(?:early|late)[ -]?wood|density|blue intensity)\b", keywords):
        return keywords
    return _AUDITED_CHANNELS.get(source_sha256, "")


@dataclass
class ReferenceMetadata:
    site_id: str
    site_name: str = ""
    species: str = ""
    state: str = ""
    latitude: float | None = None
    longitude: float | None = None
    elevation: float | None = None
    provenance_url: str = ""
    study_metadata_url: str = ""
    source: str = ""
    parameter_keywords: str = ""
    warnings: list[str] = field(default_factory=list)

    def merge(self, other: ReferenceMetadata) -> ReferenceMetadata:
        """Merge non-empty values from another metadata object."""
        if other.site_name and not self.site_name:
            self.site_name = other.site_name
        if other.species and not self.species:
            self.species = other.species
        # A structured NOAA sidecar takes precedence over an embedded header.
        authoritative = other.source == "sidecar" or (other.source == "remote" and "sidecar" not in self.source)
        if other.parameter_keywords and (not self.parameter_keywords or authoritative):
            self.parameter_keywords = other.parameter_keywords
        if other.state and (not self.state or authoritative):
            self.state = other.state
        if other.latitude is not None and self.latitude is None:
            self.latitude = other.latitude
        if other.longitude is not None and self.longitude is None:
            self.longitude = other.longitude
        if other.elevation is not None and self.elevation is None:
            self.elevation = other.elevation
        if other.provenance_url and not self.provenance_url:
            self.provenance_url = other.provenance_url
        if other.study_metadata_url and not self.study_metadata_url:
            self.study_metadata_url = other.study_metadata_url
        if other.source:
            if self.source:
                self.source = f"{self.source},{other.source}"
            else:
                self.source = other.source
        self.warnings.extend(other.warnings)
        return self


def _data_line_pattern() -> re.Pattern[str]:
    return re.compile(r"^[A-Za-z0-9]{1,8}\s+\d{3,4}")


def parse_embedded_metadata(filepath: str | Path) -> ReferenceMetadata:
    """Parse embedded NOAA header metadata from a local file, if present."""
    filepath = Path(filepath)
    metadata = ReferenceMetadata(site_id=filepath.stem[:8].upper())

    try:
        with open(filepath, encoding="utf-8", errors="replace") as handle:
            lines = []
            for _ in range(120):
                line = handle.readline()
                if not line:
                    break
                stripped = line.rstrip("\n\r")
                if _data_line_pattern().match(stripped):
                    break
                lines.append(stripped)
    except OSError as exc:
        metadata.warnings.append(f"Could not read embedded metadata: {exc}")
        return metadata

    if not lines:
        return metadata

    return metadata.merge(parse_noaa_template("\n".join(lines), site_id=metadata.site_id, source="embedded"))


def parse_noaa_template(text: str, site_id: str = "", source: str = "") -> ReferenceMetadata:
    """Parse a NOAA sidecar/template header into structured metadata."""
    metadata = ReferenceMetadata(site_id=site_id.upper(), source=source)
    lines = text.splitlines()

    for raw_line in lines[:120]:
        line = raw_line.strip()
        if not line:
            continue

        # NOAA template title line:
        # "# Fritts - Nancy Brook - PCRU - ITRDB NH001"
        title = re.match(
            r"^#\s+.+?\s+-\s+(?P<site>.+?)\s+-\s+(?P<species>[A-Z]{4})\s+-\s+ITRDB\s+(?P<site_id>[A-Z0-9]+)",
            line,
        )
        if title:
            metadata.site_name = title.group("site").strip()
            metadata.species = title.group("species").strip()
            metadata.site_id = title.group("site_id").strip()
            continue

        if line.startswith("# NOAA_Landing_Page:"):
            metadata.provenance_url = line.split(":", 1)[1].strip()
            continue

        if line.startswith("# Study_Level_JSON_Metadata:"):
            metadata.study_metadata_url = line.split(":", 1)[1].strip()
            continue

        species_match = re.search(rf"\b({'|'.join(SPECIES_CODES)})\b", line.upper())
        if species_match and not metadata.species:
            metadata.species = species_match.group(1)

        field_match = re.match(r"^#?\s*(Location|State|Parameter_Keywords):\s*(.*)", line, re.I)
        if field_match:
            key, value = field_match.groups()
            if key.lower() == "parameter_keywords":
                metadata.parameter_keywords = value.strip()
            elif state := _state_from_location(value):
                metadata.state = state
            continue

        # Tucson header record 2 places the state after the station ID.
        # Record 1 can start with station "ME", and record 3 may name "Ma".
        header = re.match(r"^\S{1,8}\s+2\s+(.+)", line)
        if header and not metadata.state:
            location = re.split(r"\s{2,}", header.group(1), maxsplit=1)[0]
            metadata.state = _state_from_location(location)

        lat_match = re.search(r"(\d{2})[°\s](\d{2})['′\s]?\s*N", line, re.IGNORECASE)
        if lat_match and metadata.latitude is None:
            metadata.latitude = float(lat_match.group(1)) + float(lat_match.group(2)) / 60

        lon_match = re.search(r"(\d{2,3})[°\s](\d{2})['′\s]?\s*W", line, re.IGNORECASE)
        if lon_match and metadata.longitude is None:
            metadata.longitude = -(
                float(lon_match.group(1)) + float(lon_match.group(2)) / 60
            )

        elev_match = re.search(r"(\d{2,4})\s*M\b", line.upper())
        if elev_match and metadata.elevation is None:
            metadata.elevation = float(elev_match.group(1))

    return metadata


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
        text = sidecar.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        metadata = ReferenceMetadata(site_id=filepath.stem[:8].upper(), source="sidecar")
        metadata.warnings.append(f"Could not read local sidecar {sidecar.name}: {exc}")
        return metadata
    return parse_noaa_template(text, site_id=filepath.stem[:8].upper(), source="sidecar")


def remote_sidecar_url(site_id: str, file_type: str) -> str:
    """Return the NOAA sidecar URL for a site/file type pair."""
    site_id = site_id.lower()
    if file_type == "crn":
        return f"{ITRDB_CHRONOLOGIES_BASE}{site_id}-crn-noaa.txt"
    return f"{ITRDB_MEASUREMENTS_BASE}{site_id}-rwl-noaa.txt"


def fetch_remote_sidecar(site_id: str, file_type: str, timeout: int = 20) -> ReferenceMetadata:
    """Fetch a NOAA sidecar text file and parse metadata from it."""
    url = remote_sidecar_url(site_id, file_type)
    metadata = ReferenceMetadata(site_id=site_id.upper())

    try:
        response = requests.get(url, timeout=timeout)
        if response.status_code != 200:
            metadata.warnings.append(f"Remote metadata unavailable at {url}")
            return metadata
        return parse_noaa_template(response.text, site_id=site_id.upper(), source="remote").merge(
            ReferenceMetadata(site_id=site_id.upper(), provenance_url=url)
        )
    except requests.RequestException as exc:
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
    resolved = ReferenceMetadata(site_id=site_id)

    resolved.merge(parse_embedded_metadata(filepath))
    resolved.merge(load_local_sidecar(filepath, file_type))

    if allow_remote and (not resolved.species or not resolved.site_name):
        resolved.merge(fetch_remote_sidecar(site_id, file_type))

    if not resolved.state:
        parent = filepath.parent.name.upper()
        if len(parent) == 2 and parent.isalpha():
            resolved.state = parent

    return resolved
