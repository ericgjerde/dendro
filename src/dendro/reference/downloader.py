"""
Download and inventory Northeast ITRDB reference files.
"""

from __future__ import annotations

import os
import re
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urljoin

import requests
from tqdm import tqdm

from .metadata import (
    ITRDB_CHRONOLOGIES_BASE,
    ITRDB_MEASUREMENTS_BASE,
    ReferenceMetadata,
    parse_noaa_template,
)

NORTHEAST_SPECIES = {
    "PIST": "Pinus strobus (Eastern White Pine)",
    "TSCA": "Tsuga canadensis (Eastern Hemlock)",
    "QUAL": "Quercus alba (White Oak)",
    "QURU": "Quercus rubra (Red Oak)",
    "PCRU": "Picea rubens (Red Spruce)",
    "PIRE": "Pinus resinosa (Red Pine)",
    "THOC": "Thuja occidentalis (Northern White Cedar)",
    "ACSA": "Acer saccharinum (Silver Maple)",
    "ACSH": "Acer saccharum (Sugar Maple)",
}

NORTHEAST_STATES = ["ct", "ma", "me", "nh", "ny", "ri", "vt"]


@dataclass
class ChronologyFile:
    filename: str
    url: str
    state: str
    site_code: str
    file_type: str
    sidecar_filename: str | None = None
    sidecar_url: str = ""
    species: str | None = None
    site_name: str = ""
    sidecar_content: bytes | None = field(default=None, repr=False, compare=False)
    sidecar_failure: str | None = None
    species_unverified: bool = False

    @property
    def local_path(self) -> str:
        return f"{self.state.lower()}/{self.filename}"


def list_available_files(
    states: list[str] | None = None,
    species: list[str] | None = None,
    *,
    file_type: str = "rwl",
    local_directory: str | Path | None = None,
) -> list[ChronologyFile]:
    """
    List downloadable RWL or CRN files with NOAA sidecar metadata when available.
    """
    file_type = _normalize_file_type(file_type)
    if states is None:
        states = NORTHEAST_STATES
    states = list(dict.fromkeys(state.strip().lower() for state in states))
    species = list(dict.fromkeys(code.strip().upper() for code in species)) if species else None

    base_url = ITRDB_MEASUREMENTS_BASE if file_type == "rwl" else ITRDB_CHRONOLOGIES_BASE
    response = requests.get(base_url, timeout=60)
    response.raise_for_status()

    hrefs = set(re.findall(r'href="([^"]+)"', response.text, re.IGNORECASE))
    grouped: dict[str, dict[str, str]] = {}

    for href in hrefs:
        name = href.lower()
        if href.startswith("..") or href.startswith("/"):
            continue

        if file_type == "rwl":
            main_match = re.match(r"^([a-z]{2}\d+[a-z]?)\.rwl$", name)
            sidecar_match = re.match(r"^([a-z]{2}\d+[a-z]?)-rwl-noaa\.txt$", name)
        else:
            main_match = re.match(r"^([a-z]{2}\d+[a-z]?)\.crn$", name)
            sidecar_match = re.match(r"^([a-z]{2}\d+[a-z]?)-crn-noaa\.txt$", name)

        if main_match:
            site_code = main_match.group(1)
            grouped.setdefault(site_code, {})["main"] = href
            continue

        if sidecar_match:
            site_code = sidecar_match.group(1)
            grouped.setdefault(site_code, {})["sidecar"] = href

    files: list[ChronologyFile] = []
    for site_code, assets in sorted(grouped.items()):
        state = site_code[:2]
        if state not in states or "main" not in assets:
            continue

        item = ChronologyFile(
            filename=assets["main"],
            url=urljoin(base_url, assets["main"]),
            state=state.upper(),
            site_code=site_code.upper(),
            file_type=file_type,
            sidecar_filename=assets.get("sidecar"),
            sidecar_url=urljoin(base_url, assets["sidecar"]) if assets.get("sidecar") else "",
        )

        if item.sidecar_url:
            local_sidecar = (
                Path(local_directory) / state / item.sidecar_filename
                if local_directory is not None and item.sidecar_filename
                else None
            )
            if local_sidecar is not None and local_sidecar.is_file():
                try:
                    sidecar_bytes = local_sidecar.read_bytes()
                except OSError as exc:
                    item.sidecar_failure = str(exc)
                    metadata = parse_noaa_template("", site_id=item.site_code, source="sidecar")
                else:
                    metadata = parse_noaa_template(
                        sidecar_bytes.decode("utf-8", errors="replace"),
                        site_id=item.site_code,
                        source="sidecar",
                    )
                    item.sidecar_content = sidecar_bytes
            else:
                metadata, item.sidecar_content, item.sidecar_failure = _fetch_remote_sidecar_metadata(
                    item.sidecar_url
                )
            if metadata.species:
                item.species = metadata.species
            if metadata.site_name:
                item.site_name = metadata.site_name

        if species and item.species not in species:
            if not item.sidecar_failure:
                continue
            item.species_unverified = True

        files.append(item)

    return files


def _normalize_file_type(file_type: str) -> str:
    normalized = str(file_type).strip().lower()
    if normalized not in {"rwl", "crn"}:
        raise ValueError(f"Unsupported chronology file type {file_type!r}; expected 'rwl' or 'crn'.")
    return normalized


def _fetch_remote_sidecar_metadata(
    sidecar_url: str,
) -> tuple[ReferenceMetadata, bytes | None, str | None]:
    try:
        response = requests.get(sidecar_url, timeout=30)
        response.raise_for_status()
        content = getattr(response, "content", None)
        if content is None:
            content = response.text.encode("utf-8")
        return parse_noaa_template(response.text, source="remote"), bytes(content), None
    except requests.RequestException as exc:
        return parse_noaa_template("", source="remote"), None, str(exc)


@dataclass(frozen=True)
class DownloadFailure:
    """An artifact that could not be fetched or atomically installed."""

    filename: str
    error: str


class DownloadReport(list[Path]):
    """Newly downloaded paths with explicit cached and failed artifact details.

    Iteration and len retain the historical list behavior while counting only
    files actually downloaded during this call.
    """

    def __init__(
        self,
        downloaded: list[Path] | None = None,
        *,
        cached: list[Path] | None = None,
        failed: list[DownloadFailure] | None = None,
    ):
        super().__init__(downloaded or [])
        self.cached = list(cached or [])
        self.failed = list(failed or [])

    @property
    def requested(self) -> int:
        return len(self) + len(self.cached) + len(self.failed)

    @property
    def downloaded(self) -> list[Path]:
        """Newly installed files, preserving the historical list return value."""
        return list(self)


def _atomic_write(path: Path, content: bytes) -> None:
    """Write a complete downloaded artifact before replacing its destination."""
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            prefix=f".{path.name}.",
            suffix=".tmp",
            dir=path.parent,
            delete=False,
        ) as temporary:
            temporary_path = Path(temporary.name)
            temporary.write(content)
            temporary.flush()
            os.fsync(temporary.fileno())
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def download_file(
    file_info: ChronologyFile,
    output_dir: str | Path,
    overwrite: bool = False,
) -> DownloadReport:
    """
    Download a main chronology file and its NOAA sidecar metadata if available.
    """
    output_dir = Path(output_dir)
    state = file_info.state.lower()
    if len(state) != 2 or not state.isalpha():
        return DownloadReport(failed=[DownloadFailure(file_info.filename, "state must be a two-letter code")])
    state_dir = output_dir / state
    state_dir.mkdir(parents=True, exist_ok=True)

    result = DownloadReport()

    if file_info.species_unverified:
        # Retain the failed lookup in the report without writing an unrequested species.
        return DownloadReport(failed=[DownloadFailure(
            file_info.sidecar_filename or file_info.filename,
            f"{file_info.sidecar_failure}. Could not verify the species of {file_info.filename}.",
        )])
    artifacts = [(file_info.filename, file_info.url, None)]
    if file_info.sidecar_filename and file_info.sidecar_url:
        if file_info.sidecar_failure:
            result.failed.append(DownloadFailure(file_info.sidecar_filename, file_info.sidecar_failure))
        else:
            artifacts.append((file_info.sidecar_filename, file_info.sidecar_url, file_info.sidecar_content))

    for filename, url, cached_content in artifacts:
        if Path(filename).name != filename:
            result.failed.append(DownloadFailure(filename, "artifact filename must not contain a directory"))
            continue
        destination = state_dir / filename
        if destination.is_file() and not overwrite:
            result.cached.append(destination)
            continue
        try:
            if cached_content is None:
                response = requests.get(url, timeout=60)
                response.raise_for_status()
                content = response.content
            else:
                content = cached_content
            _atomic_write(destination, bytes(content))
            result.append(destination)
        except (requests.RequestException, OSError) as exc:
            result.failed.append(DownloadFailure(filename, str(exc)))

    return result


def download_chronologies(
    output_dir: str | Path,
    states: list[str] | None = None,
    species: list[str] | None = None,
    file_types: list[str] | None = None,
    overwrite: bool = False,
    progress: bool = True,
) -> DownloadReport:
    """
    Download Northeast RWL/CRN files and NOAA sidecars truthfully.
    """
    if file_types is None:
        file_types = ["rwl", "crn"]
    file_types = list(dict.fromkeys(_normalize_file_type(file_type) for file_type in file_types))

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    inventory: list[ChronologyFile] = []
    for file_type in file_types:
        print(f"Fetching {file_type.upper()} listings...")
        inventory.extend(
            list_available_files(
                states=states,
                species=species,
                file_type=file_type,
                # An explicit overwrite refreshes remote sidecars as well as
                # chronology data. Otherwise cached sidecars avoid a network hit.
                local_directory=None if overwrite else output_dir,
            )
        )

    report = DownloadReport()
    iterator = tqdm(inventory, desc="Downloading") if progress else inventory
    for file_info in iterator:
        artifact_report = download_file(file_info, output_dir, overwrite=overwrite)
        report.extend(artifact_report)
        report.cached.extend(artifact_report.cached)
        report.failed.extend(artifact_report.failed)

    print(
        f"Downloaded {len(report)} artifacts, reused {len(report.cached)} cached, "
        f"failed {len(report.failed)} of {report.requested} requested artifacts in {output_dir}"
    )
    for failure in report.failed:
        print(f"Warning: Failed to download {failure.filename}: {failure.error}")
    return report


def download_northeast_reference_set(
    output_dir: str | Path,
    species: list[str] | None = None,
) -> list[Path]:
    if species is None:
        species = ["PIST", "TSCA", "QUAL", "QURU"]

    print(f"Downloading Northeast references for: {', '.join(species)}")
    print(f"States: {', '.join(state.upper() for state in NORTHEAST_STATES)}")

    return download_chronologies(
        output_dir=output_dir,
        states=NORTHEAST_STATES,
        species=species,
        file_types=["rwl", "crn"],
        progress=True,
    )
