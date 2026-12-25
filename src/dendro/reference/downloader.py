"""
Download and inventory ITRDB reference files of the United States and Canada.
"""

from __future__ import annotations

import os
import re
from collections.abc import Callable, Collection, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import NamedTuple
from urllib.parse import urljoin
from uuid import uuid4

import requests
from tqdm import tqdm

from .metadata import US_STATE_CODES, decode_text, is_canadian, parse_noaa_template
from .noaa import fetch, fetch_file, find_sites, folder_url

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
# NOAA has one folder for all of Canada. The file names in it do not show the province.
ALL_STATES = [code.lower() for code in US_STATE_CODES] + ["canada"]

# File names without their ending. Letters after the number show a version or a measurement channel.
_SITE_CODES = {"usa": r"[a-z]{2}(?:\d+[a-z]{0,2})?", "canada": r"cana?(?:\d+[a-z]{0,2})?"}
_LISTING_ROW = re.compile(
    r'href="([^"/?]+)"'  # Name, then date and size in bytes
    r"(?:[^<]*</a>\s*</td>\s*<td[^>]*>\s*(\d{4}-\d\d-\d\d \d\d:\d\d)\s*</td>\s*<td[^>]*>\s*(\d+)\s*</td>)?",
    re.IGNORECASE,
)


class ListedFile(NamedTuple):
    """The date and the size of a file in the folder listing of NOAA."""

    modified: datetime
    size: int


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
    listed: dict[str, ListedFile] = field(default_factory=dict, repr=False, compare=False)

    @property
    def local_path(self) -> str:
        return f"{self.state.lower()}/{self.filename}"


def list_available_files(
    states: list[str] | None = None,
    species: list[str] | None = None,
    *,
    file_type: str = "rwl",
    local_directory: str | Path | None = None,
    sites: Collection[str] | None = None,
    workers: int = 4,
    progress: bool = False,
) -> list[ChronologyFile]:
    """
    List downloadable RWL or CRN files with NOAA sidecar metadata when available.

    ``states`` has codes of US states, or "canada". ``sites`` limits the list to
    files with these names, such as "me050". The default is the Northeast, or all
    states and Canada if ``sites`` is given.
    """
    file_type = _normalize_file_type(file_type)
    if states is None:
        states = NORTHEAST_STATES if sites is None else ALL_STATES
    states = list(dict.fromkeys(state.strip().lower() for state in states))
    if unknown := [state for state in states if state not in ALL_STATES]:
        raise ValueError(f"Unknown state codes: {', '.join(unknown)}. Use the codes of US states, or canada.")
    species = list(dict.fromkeys(code.strip().upper() for code in species)) if species else None

    countries = {"canada" if state == "canada" else "usa" for state in states}
    if sites is not None:
        countries &= {"canada" if is_canadian(site) else "usa" for site in sites}
    items = [
        item
        for country in sorted(countries, reverse=True)
        for item in _read_listing(file_type, country)
        if item.state.lower() in states and (sites is None or item.site_code.lower() in sites)
    ]
    found = _in_parallel(
        lambda item: _read_sidecar(item, local_directory), items, workers, "Reading metadata" if progress else None
    )

    files: list[ChronologyFile] = []
    for item, found_species in zip(items, found, strict=True):
        if species and found_species.isdisjoint(species):
            if not item.sidecar_failure:
                continue
            item.species_unverified = True

        files.append(item)

    return files


def _read_listing(file_type: str, country: str) -> list[ChronologyFile]:
    """Read a folder page of NOAA, which has a row with the name, date and size of each file."""
    url = folder_url(file_type, country)
    names: dict[str, str] = {}
    listed: dict[str, ListedFile] = {}
    for name, date, size in _LISTING_ROW.findall(decode_text(fetch(url))):
        names[name.lower()] = name
        if date:
            # The time is US Eastern. As UTC it is some hours early, so no file looks outdated by mistake.
            listed[name] = ListedFile(datetime.fromisoformat(date).replace(tzinfo=UTC), int(size))

    files: list[ChronologyFile] = []
    for name in sorted(names):
        match = re.fullmatch(rf"({_SITE_CODES[country]})\.{file_type}", name)
        if not match:
            continue
        filename, sidecar = names[name], names.get(f"{match[1]}-{file_type}-noaa.txt")
        files.append(ChronologyFile(
            filename=filename,
            url=urljoin(url, filename),
            state="CANADA" if country == "canada" else match[1][:2].upper(),
            site_code=match[1].upper(),
            file_type=file_type,
            sidecar_filename=sidecar,
            sidecar_url=urljoin(url, sidecar) if sidecar else "",
            listed={name: listed[name] for name in (filename, sidecar) if name in listed},
        ))
    if not files:
        raise ValueError(f"Found no {file_type.upper()} files at {url}")
    return files


def _read_sidecar(item: ChronologyFile, local_directory: str | Path | None) -> set[str]:
    """
    Read the sidecar of a file from the local directory or from NOAA.

    Keeps the content for the download. Returns the species codes in it, because the
    title can have another species than the data field.
    """
    if not item.sidecar_filename:
        return set()
    try:
        if local_directory and (local := Path(local_directory, item.state.lower(), item.sidecar_filename)).is_file():
            item.sidecar_content = local.read_bytes()
        else:
            item.sidecar_content = _fetch_artifact(item, item.sidecar_filename, item.sidecar_url)
    except (requests.RequestException, OSError, ValueError) as exc:
        item.sidecar_failure = str(exc)
        return set()
    metadata = parse_noaa_template(decode_text(item.sidecar_content), site_id=item.site_code, source="sidecar")
    item.species = metadata.species or None
    item.site_name = metadata.site_name
    return {metadata.species, metadata.title_species}


def _fetch_artifact(item: ChronologyFile, filename: str, url: str) -> bytes:
    listed = item.listed.get(filename)
    return fetch_file(url, listed.size if listed else None)


def _in_parallel[Item, Result](
    function: Callable[[Item], Result], items: Sequence[Item], workers: int, label: str | None
) -> list[Result]:
    """Apply a function to each item. The results have the order of the items. A label shows the progress."""
    with ThreadPoolExecutor(workers) as pool:
        try:
            return list(tqdm(pool.map(function, items), desc=label, total=len(items), disable=label is None))
        except BaseException:
            pool.shutdown(wait=False, cancel_futures=True)  # Ctrl-C does not wait for the remaining items.
            raise


def _normalize_file_type(file_type: str) -> str:
    normalized = str(file_type).strip().lower()
    if normalized not in {"rwl", "crn"}:
        raise ValueError(f"Unsupported chronology file type {file_type!r}; expected 'rwl' or 'crn'.")
    return normalized


@dataclass(frozen=True)
class DownloadFailure:
    """An artifact that could not be fetched or atomically installed."""

    filename: str
    error: str


class DownloadReport(list[Path]):
    """Newly downloaded paths with explicit cached and failed artifact details.

    Iteration and len retain the historical list behavior while counting only
    files actually downloaded during this call. ``outdated`` has the cached files
    that differ from the current files of NOAA.
    """

    def __init__(
        self,
        downloaded: list[Path] | None = None,
        *,
        cached: list[Path] | None = None,
        failed: list[DownloadFailure] | None = None,
        outdated: list[Path] | None = None,
    ):
        super().__init__(downloaded or [])
        self.cached = list(cached or [])
        self.failed = list(failed or [])
        self.outdated = list(outdated or [])

    @property
    def requested(self) -> int:
        return len(self) + len(self.cached) + len(self.failed)

    @property
    def downloaded(self) -> list[Path]:
        """Newly installed files, preserving the historical list return value."""
        return list(self)


def _atomic_write(path: Path, content: bytes) -> None:
    """Write a complete downloaded artifact before replacing its destination."""
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        with open(temporary, "xb") as file:
            file.write(content)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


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
    if state != "canada" and (len(state) != 2 or not state.isalpha()):
        return DownloadReport(failed=[DownloadFailure(file_info.filename, "state must be a two-letter code or canada")])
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
            saved, listed = destination.stat(), file_info.listed.get(filename)
            if listed and (saved.st_size != listed.size or saved.st_mtime < listed.modified.timestamp()):
                result.outdated.append(destination)
            continue
        try:
            if cached_content is None:
                cached_content = _fetch_artifact(file_info, filename, url)
            _atomic_write(destination, cached_content)
            result.append(destination)
        except (requests.RequestException, OSError, ValueError) as exc:
            result.failed.append(DownloadFailure(filename, str(exc)))

    return result


def download_chronologies(
    output_dir: str | Path,
    states: list[str] | None = None,
    species: list[str] | None = None,
    file_types: list[str] | None = None,
    overwrite: bool = False,
    progress: bool = True,
    near: tuple[float, float, float] | None = None,
    workers: int = 4,
) -> DownloadReport:
    """
    Download RWL/CRN files and NOAA sidecars truthfully.

    ``near`` is a latitude, a longitude and a radius in km. NOAA's study search
    then finds the sites, in all states and Canada unless ``states`` is given.
    """
    if file_types is None:
        file_types = ["rwl", "crn"]
    file_types = list(dict.fromkeys(_normalize_file_type(file_type) for file_type in file_types))

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    sites = None
    if near is not None:
        latitude, longitude, radius = near
        print(f"Searching for sites within {radius:g} km of {latitude:g}, {longitude:g}...")
        sites = find_sites(latitude, longitude, radius, species or ())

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
                sites=sites,
                workers=workers,
                progress=progress,
            )
        )

    report = DownloadReport()
    for artifact_report in _in_parallel(
        lambda file_info: download_file(file_info, output_dir, overwrite=overwrite),
        inventory, workers, "Downloading" if progress else None,
    ):
        report.extend(artifact_report)
        report.cached.extend(artifact_report.cached)
        report.failed.extend(artifact_report.failed)
        report.outdated.extend(artifact_report.outdated)

    print(
        f"Downloaded {len(report)} artifacts, reused {len(report.cached)} cached, "
        f"failed {len(report.failed)} of {report.requested} requested artifacts in {output_dir}"
    )
    for failure in report.failed:
        print(f"Warning: Failed to download {failure.filename}: {failure.error}")
    for path in report.outdated:
        print(f"Warning: Kept the cached {path.name}. It differs from NOAA's current file")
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
