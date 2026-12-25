"""A project folder: settings, scans, sessions and their earlier versions.

    project.json     name, place, possible years and the list of scans
    scans/           copies of uploaded scans
    sessions/        one <sample>.session.json for each sample
      history/       earlier versions of each session
      removed/       samples the user took out of the project
    measurements/    exported ring widths
    reports/         exported reports

Every write replaces a file in one step. Nothing here deletes a scan, a session
or a result. Only old history versions are thinned out.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import re
import secrets
import shutil
import threading
import unicodedata
from collections.abc import Mapping
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, BinaryIO

from ..imaging import session as sessions
from ..imaging.session import SessionError, utc_now
from .errors import (
    Conflict,
    NotFound,
    OtherScanName,
    ProjectUnavailable,
    ScanUnavailable,
    WorkbenchError,
)
from .scans import file_stamp

PROJECT_FORMAT = "dendro-project"
PROJECT_SCHEMA_VERSION = 1
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
FOLDERS = ("scans", "sessions", "measurements", "reports")
DEFAULT_PLACE = {"name": "Walpole, New Hampshire", "latitude": 43.08, "longitude": -72.43}
DEFAULT_YEARS = {"from": 1600, "to": 1900}
MAX_UPLOAD_BYTES = 16 * 1024**3
KEEP_NEWEST_VERSIONS = 40

_SCAN_ID = re.compile(r"[0-9a-f]{16}")
_VERSION = re.compile(r"\d{6}-\d{8}T\d{9}Z")


class Project:
    def __init__(self, folder: Path):
        self.folder = Path(folder).resolve()
        for name in FOLDERS:
            (self.folder / name).mkdir(parents=True, exist_ok=True)
        for rest in (self.folder / "scans").glob(".upload-*"):
            with contextlib.suppress(OSError):
                rest.unlink()  # The program ended in the middle of this upload. The user has the original.
        self._file = self.folder / "project.json"
        self._lock = threading.RLock()
        self.notices: list[str] = []
        self._data = self._read()

    # ----------------------------------------------------------------------
    # Settings

    def _read(self) -> dict[str, Any]:
        if not self._file.exists():
            if self.sample_ids():
                self.notices.append("project.json was missing. Samples and scans are listed again.")
            return self._start_list()
        try:
            data = json.loads(self._file.read_bytes())
            if not isinstance(data, dict) or data.get("format") != PROJECT_FORMAT:
                raise ValueError("it is not a Dendro project")
            version = data.get("schema_version")
            if not isinstance(version, int) or version < 1 or not isinstance(data.get("scans"), list):
                raise ValueError("it is incomplete")
        except ValueError as exc:
            # The sessions are separate files, so only names and settings are lost.
            kept = self._file.with_name(f"project.damaged-{_stamp()}.json")
            os.replace(self._file, kept)
            self.notices.append(
                f"project.json could not be read because {exc}. It is kept as {kept.name}. "
                "Samples and scans are listed again. Check the project settings."
            )
            return self._start_list()
        if version > PROJECT_SCHEMA_VERSION:
            raise WorkbenchError(
                f"This project uses format version {version}. Use a newer version of Dendro to open it."
            )
        self._repair(data)
        return data

    def _repair(self, data: dict[str, Any]) -> None:
        """Replace settings and scans that the pages cannot use, and say so. A person can edit this file."""
        for key, title, check, usual in (
            ("name", "project name", _project_name, self._usual_name()),
            ("place", "place", _project_place, DEFAULT_PLACE),
            ("years", "possible years", _project_years, DEFAULT_YEARS),
        ):
            try:
                data[key] = check(data.get(key))
            except WorkbenchError:
                data[key] = check(usual)
                self.notices.append(
                    f"The {title} in project.json could not be used. The usual value is in its place. "
                    "Check the project settings."
                )
        scans = [entry for entry in data["scans"] if _valid_scan_entry(entry)]
        if lost := len(data["scans"]) - len(scans):
            entries = "One scan" if lost == 1 else f"{lost} scans"
            self.notices.append(f"{entries} in project.json could not be read. Add the same files again.")
        data["scans"] = scans

    def _start_list(self) -> dict[str, Any]:
        """Write a new project.json. It lists the scans that existing samples need."""
        self._data = {
            "format": PROJECT_FORMAT,
            "schema_version": PROJECT_SCHEMA_VERSION,
            "software": sessions.SOFTWARE,
            "name": self._usual_name(),
            "created_at": utc_now(),
            "place": dict(DEFAULT_PLACE),
            "years": dict(DEFAULT_YEARS),
            "scans": [],
        }
        self._write(self._data)
        if self.sample_ids():
            for item in self.unlisted_images():
                try:
                    self.add_scan(self.folder / item["path"])
                except WorkbenchError:
                    continue
        return self._data

    def _usual_name(self) -> str:
        return self.folder.name.strip()[:120].strip() or "Project"

    def _write(self, data: Mapping[str, Any]) -> None:
        sessions.atomic_write_json(self._file, data)

    @property
    def settings(self) -> dict[str, Any]:
        with self._lock:
            return {key: self._data.get(key) for key in ("name", "place", "years")}

    def update_settings(self, values: Mapping[str, Any]) -> dict[str, Any]:
        clean = {
            "name": _project_name(values.get("name")),
            "place": _project_place(values.get("place")),
            "years": _project_years(values.get("years")),
        }
        with self._lock:
            self._data = {**self._data, **clean}
            self._write(self._data)
        return self.settings

    # ----------------------------------------------------------------------
    # Scans

    def scans(self) -> list[dict[str, Any]]:
        with self._lock:
            entries = [dict(entry) for entry in self._data["scans"]]
        for entry in entries:
            entry["available"] = self._location(entry).is_file()
        return entries

    def scan(self, scan_id: str) -> dict[str, Any]:
        with self._lock:
            for entry in self._data["scans"]:
                if entry["id"] == scan_id:
                    return dict(entry)
        raise NotFound("This scan is not part of the project.")

    def scan_file(self, scan_id: str) -> Path:
        """Location of a registered scan. Its contents are checked when it is opened."""
        entry = self.scan(scan_id)
        path = self._location(entry)
        if not entry["linked"] and not path.resolve().is_relative_to(self.folder):
            raise ScanUnavailable(
                f"{entry['file_name']} points to a file outside the project folder. "
                "Remove it from the folder and add the original scan by its location."
            )
        file_stamp(path)
        return path

    def _location(self, entry: Mapping[str, Any]) -> Path:
        return Path(entry["path"]) if entry["linked"] else self.folder / entry["path"]

    def unlisted_images(self) -> list[dict[str, Any]]:
        """Images that the user put into the project folder by hand."""
        with self._lock:
            known = {self._location(entry) for entry in self._data["scans"]}
        found = []
        for folder in (self.folder / "scans", self.folder):
            for path in sorted(folder.iterdir()):
                if _is_image(path) and path not in known and path.resolve().is_relative_to(self.folder):
                    found.append(
                        {
                            "path": path.relative_to(self.folder).as_posix(),
                            "file_name": path.name,
                            "size": path.stat().st_size,
                        }
                    )
        return found

    def add_unlisted(self, relative: str) -> dict[str, Any]:
        """Register an image from ``unlisted_images``. Any other name is refused."""
        for item in self.unlisted_images():
            if item["path"] == relative:
                return self.add_scan(self.folder / relative)
        raise NotFound("There is no such image in the project folder.")

    def link_scan(self, location: str) -> dict[str, Any]:
        """Use a scan where it is. The file is read and never changed."""
        return self.add_scan(_chosen_image(location))

    def relocate_scan(self, scan_id: str, location: str) -> dict[str, Any]:
        entry = self.scan(scan_id)
        path = _chosen_image(location)
        if sessions.file_sha256(path) != entry["sha256"]:
            raise ScanUnavailable(
                f"{path.name} is not the scan that was measured. The file contents are different."
            )
        return self.add_scan(path)

    def add_scan(self, path: Path) -> dict[str, Any]:
        """Register a scan by its contents. The same contents are listed once."""
        size, modified = file_stamp(path)
        try:
            info = sessions.read_scan_info(path)
        except SessionError as exc:
            raise WorkbenchError(str(exc)) from exc
        fingerprint = sessions.file_sha256(path)
        real = path.resolve()
        inside = real.is_relative_to(self.folder)
        entry = {
            "id": fingerprint[:16],
            "sha256": fingerprint,
            "file_name": info.file_name,
            "linked": not inside,
            "path": real.relative_to(self.folder).as_posix() if inside else str(path),
            "size": size,
            "modified_ns": modified,
            "width": info.width,
            "height": info.height,
            "bits": info.bits,
            "channels": info.channels,
            "dpi_x": info.dpi_x,
            "dpi_y": info.dpi_y,
            "added_at": utc_now(),
        }
        with self._lock:
            scans = self._data["scans"]
            for index, known in enumerate(scans):
                if known["sha256"] == fingerprint:
                    if self._location(known).is_file() and not known["linked"]:
                        return dict(known)
                    entry["added_at"] = known["added_at"]
                    scans[index] = entry
                    break
            else:
                scans.append(entry)
            self._write(self._data)
        return dict(entry)

    def remove_scan(self, scan_id: str) -> str:
        """Take a scan that no sample uses out of the list. Nothing is deleted.

        A file in the project folder moves to ``scans/removed``. A scan without a copy stays where
        it is. Returns the new place of the file, or an empty text when it did not move.
        """
        with self._lock:
            entry = self.scan(scan_id)
            for sample_id in self.sample_ids():
                try:
                    session, _ = self.load_sample(sample_id)
                except WorkbenchError as exc:
                    raise WorkbenchError(
                        f"The sample {sample_id} cannot be read, and it can need this scan. The scan stays."
                    ) from exc
                if session["scan"]["sha256"] == entry["sha256"]:
                    raise WorkbenchError(
                        f"The sample {session['sample']['name']} uses this scan. Take the sample out first."
                    )
            place = ""
            if not entry["linked"] and (path := self._location(entry)).is_file():
                folder = self.folder / "scans" / "removed"
                folder.mkdir(exist_ok=True)
                target = _free_name(folder, path.name)
                os.rename(path, target)
                place = target.relative_to(self.folder).as_posix()
            self._data["scans"] = [item for item in self._data["scans"] if item["id"] != scan_id]
            self._write(self._data)
            return place

    def receive_scan(self, name: str, stream: BinaryIO, length: int) -> dict[str, Any]:
        """Store an uploaded scan. The file appears in ``scans/`` only when it is complete."""
        name = safe_file_name(name)
        if Path(name).suffix.lower() not in IMAGE_SUFFIXES:
            raise WorkbenchError(f"{name} is not a scan. Use a TIFF, PNG, JPEG or BMP file.")
        if not 0 < length <= MAX_UPLOAD_BYTES:
            raise WorkbenchError(f"{name} is {'too large' if length > 0 else 'empty'}.")
        self._check_folder()
        folder = self.folder / "scans"
        if shutil.disk_usage(folder).free < length + 200_000_000:
            raise WorkbenchError(f"There is not enough free disk space for {name}.")
        temporary = folder / f".upload-{secrets.token_hex(8)}{Path(name).suffix.lower()}"
        digest = hashlib.sha256()
        try:
            with temporary.open("xb") as target:
                remaining = length
                while remaining:
                    block = stream.read(min(remaining, 1 << 20))
                    if not block:
                        raise WorkbenchError(f"The upload of {name} stopped early. Add the scan again.")
                    digest.update(block)
                    target.write(block)
                    remaining -= len(block)
                target.flush()
                os.fsync(target.fileno())
            try:
                sessions.read_scan_info(temporary)
            except SessionError as exc:
                raise WorkbenchError(f"{name} is not an image that this program can read.") from exc
            with self._lock:
                for known in self._data["scans"]:
                    # A linked scan is replaced by the copy, because the user chose to add it.
                    same = known["sha256"] == digest.hexdigest() and not known["linked"]
                    if same and self._location(known).is_file():
                        return dict(known)
                target_path = _free_name(folder, name)
                os.rename(temporary, target_path)
                return self.add_scan(target_path)
        finally:
            temporary.unlink(missing_ok=True)

    # ----------------------------------------------------------------------
    # Samples

    def _check_folder(self) -> None:
        """A folder on an external disk can be gone for a while. Its samples are not gone."""
        if not (self.folder / "sessions").is_dir():
            raise ProjectUnavailable(
                f"The project folder {self.folder} cannot be reached. Connect its disk or put the folder back."
            )

    def sample_ids(self) -> list[str]:
        self._check_folder()
        suffix = ".session.json"
        names = (path.name.removesuffix(suffix) for path in (self.folder / "sessions").glob(f"*{suffix}"))
        return sorted(name for name in names if _is_identifier(name))

    def create_sample(
        self,
        name: str,
        scan_id: str,
        imported: Mapping[str, Any] | None = None,
        *,
        same_scan: bool = False,
    ) -> dict[str, Any]:
        """Start a sample on a scan, or bring in a session from an earlier version.

        An older session that names another file is refused, unless the user
        says that it is the same scan.
        """
        scan = self.scan(scan_id)
        name = _text(name, "The sample name", 120, required=True)
        with self._lock:
            # A name with leftovers is taken too: they hold the versions and the date of another sample.
            folder = self.folder / "sessions"
            taken = {path.name.split(".")[0] for path in folder.glob("*.json")}
            taken |= {
                path.name for place in (folder / "history", self._removed()) for path in place.glob("*")
            }
            base = _identifier_from(name)
            sample_id = base
            number = 2
            while sample_id in taken:
                sample_id = f"{base}-{number}"
                number += 1
            identity = {
                key: scan[key] for key in ("file_name", "sha256", "width", "height", "bits", "channels")
            }
            try:
                if imported is None:
                    payload = sessions.new_session(
                        sample_id=sample_id, name=name, scan=identity, metadata_dpi=_stated_dpi(scan)
                    )
                else:
                    payload = sessions.upgrade_session(imported, sample_id=sample_id, name=name)
                    binding = sessions.check_scan(
                        payload["scan"],
                        sha256=scan["sha256"],
                        width=scan["width"],
                        height=scan["height"],
                        file_name="" if same_scan else scan["file_name"],
                    )
                    payload["scan"] = {**identity, "binding": binding}
                    payload["sample"].update(id=sample_id, name=name)
                    payload["scale"]["metadata_dpi"] = _stated_dpi(scan)
                    payload["revision"] = 0
                    payload = sessions.validate_session(payload)
            except sessions.ScanNameError as exc:
                raise OtherScanName(str(exc)) from exc
            except sessions.ScanMismatchError as exc:
                raise ScanUnavailable(str(exc)) from exc
            except SessionError as exc:
                raise WorkbenchError(f"This session cannot be used. {exc}") from exc
            return self._store(payload)

    def load_sample(self, sample_id: str) -> tuple[dict[str, Any], str]:
        """Read a session. A damaged file is kept, and the newest good version takes its place."""
        path = self._session_path(sample_id)
        with self._lock:
            if not path.exists():
                self._check_folder()
                raise NotFound("There is no such sample in this project.")
            try:
                return self._valid_session(path, sample_id), ""
            except sessions.NewerSessionError as problem:
                raise WorkbenchError(str(problem)) from problem
            except SessionError as problem:
                return self._recover(sample_id, problem)

    def save_sample(self, sample_id: str, payload: Mapping[str, Any], base_revision: int) -> dict[str, Any]:
        """Save the next revision. A save based on an older revision is refused."""
        try:
            clean = sessions.validate_session(payload)
        except SessionError as exc:
            raise WorkbenchError(f"These measurements were not saved. {exc}") from exc
        with self._lock:
            current, _ = self.load_sample(sample_id)
            if current["revision"] != base_revision:
                raise Conflict("This sample was changed in another window.")
            if clean["sample"]["id"] != sample_id:
                raise WorkbenchError("These measurements belong to another sample.")
            confirmed = clean["scan"]["binding"] == "confirmed" and current["scan"]["binding"] == "unverified"
            if clean["scan"]["sha256"] != current["scan"]["sha256"]:
                raise ScanUnavailable("These measurements belong to a different scan.")
            clean["scan"] = {**current["scan"], **({"binding": "confirmed"} if confirmed else {})}
            clean["scale"]["metadata_dpi"] = current["scale"]["metadata_dpi"]
            clean["created_at"] = current["created_at"]
            clean["revision"] = current["revision"]
            return self._store(clean)

    def _store(self, payload: dict[str, Any]) -> dict[str, Any]:
        sample_id = payload["sample"]["id"]
        payload = {
            **payload,
            "software": sessions.SOFTWARE,
            "saved_at": utc_now(),
            # The user can put back an older file. Its next version still comes after all others.
            "revision": max(payload["revision"], self._newest_revision(sample_id)) + 1,
        }
        data = sessions.session_bytes(payload)
        sessions.atomic_write_bytes(self._session_path(sample_id), data)
        try:
            self._keep_version(sample_id, payload["revision"], data)
            self._thin(self._history(sample_id))
        except (OSError, ValueError) as exc:
            # The change is saved. After an error the page would save it again and meet its own revision.
            self._tell(
                f"The changes of {payload['sample']['name']} are saved, but the list of earlier versions "
                f"is not complete: {getattr(exc, 'strerror', None) or exc}."
            )
        return payload

    def _keep_version(self, sample_id: str, revision: int, data: bytes) -> None:
        history = self._history(sample_id)
        history.mkdir(parents=True, exist_ok=True)
        sessions.atomic_write_bytes(history / f"{revision:06d}-{_stamp()}.json", data, durable=False)

    def _newest_revision(self, sample_id: str) -> int:
        files = self._version_files(sample_id)
        return int(files[0].stem.split("-")[0]) if files else 0

    def _present_is_kept(self, sample_id: str) -> bool:
        """Whether the present file is the newest version in the history. A file that the user put there is not."""
        files = self._version_files(sample_id)
        return bool(files) and files[0].read_bytes() == self._session_path(sample_id).read_bytes()

    def _tell(self, text: str) -> None:
        """Show a text on the project page until the workbench stops."""
        if text not in self.notices:
            self.notices.append(text)

    def versions(self, sample_id: str) -> list[dict[str, Any]]:
        """The present version, then the earlier ones, newest first."""
        present = self._session_path(sample_id)
        if not present.exists():
            raise NotFound("There is no such sample in this project.")
        files = self._version_files(sample_id)
        if not self._present_is_kept(sample_id):
            files.insert(0, present)
        listed = []
        for path in files:
            try:
                payload = sessions.upgrade_session(sessions.read_session(path), sample_id=sample_id)
            except SessionError:
                continue
            listed.append(
                {
                    "version": path.stem,
                    "revision": payload["revision"],
                    "saved_at": payload["saved_at"],
                    "action": payload["log"][-1]["action"] if payload["log"] else "",
                    "marks": sum(len(item["boundaries"]) for item in payload["paths"]),
                }
            )
        return listed

    def restore(self, sample_id: str, version: str) -> dict[str, Any]:
        """Make an earlier version the current one. The present state stays in the history."""
        if not _VERSION.fullmatch(version):
            raise NotFound("There is no such version.")
        with self._lock:
            path = self._history(sample_id) / f"{version}.json"
            if not path.exists():
                raise NotFound("There is no such version.")
            current, _ = self.load_sample(sample_id)
            try:
                payload = self._valid_session(path, sample_id)
            except SessionError as exc:
                raise WorkbenchError(f"This version cannot be used. {exc}") from exc
            if payload["scan"]["sha256"] != current["scan"]["sha256"]:
                raise ScanUnavailable("This version belongs to a different scan.")
            if not self._present_is_kept(sample_id):
                present = self._session_path(sample_id).read_bytes()
                self._keep_version(sample_id, self._newest_revision(sample_id) + 1, present)
            log = [
                *current["log"],
                {"at": utc_now(), "action": f"Restored the version saved {payload['saved_at']}"},
            ]
            return self._store(
                {**payload, "log": log, "revision": current["revision"], "scan": current["scan"]}
            )

    def remove_sample(self, sample_id: str) -> None:
        """Move a sample and its history out of the project list. Nothing is deleted."""
        with self._lock:
            session = self._session_path(sample_id)
            if not session.exists():
                raise NotFound("There is no such sample in this project.")
            # The folder exists when the user took the sample out before and put its file back.
            target = _free_name(self._removed(), sample_id)
            target.mkdir(parents=True)
            for path in (self.dating_path(sample_id), self._history(sample_id), session):
                if path.exists():
                    os.rename(path, target / path.name)

    def dating_path(self, sample_id: str) -> Path:
        return self._session_path(sample_id).with_name(f"{sample_id}.dating.json")

    def load_dating(self, sample_id: str) -> dict[str, Any] | None:
        try:
            return sessions.read_session(self.dating_path(sample_id))
        except SessionError:
            return None  # A dating result can always be computed again.

    def save_dating(self, sample_id: str, payload: Mapping[str, Any]) -> None:
        with self._lock:
            if self._session_path(sample_id).exists():
                sessions.atomic_write_json(self.dating_path(sample_id), payload)

    def _session_path(self, sample_id: str) -> Path:
        if not _is_identifier(sample_id):
            raise NotFound("There is no such sample in this project.")
        return self.folder / "sessions" / f"{sample_id}.session.json"

    def _history(self, sample_id: str) -> Path:
        self._session_path(sample_id)
        return self.folder / "sessions" / "history" / sample_id

    def _removed(self) -> Path:
        return self.folder / "sessions" / "removed"

    def _version_files(self, sample_id: str) -> list[Path]:
        folder = self._history(sample_id)
        if not folder.is_dir():
            return []
        return sorted((path for path in folder.glob("*.json") if _VERSION.fullmatch(path.stem)), reverse=True)

    def _valid_session(self, path: Path, sample_id: str) -> dict[str, Any]:
        payload = sessions.upgrade_session(sessions.read_session(path), sample_id=sample_id)
        if payload["sample"]["id"] != sample_id:
            payload["sample"]["id"] = sample_id  # The user copied or renamed the file.
        return payload

    def _recover(self, sample_id: str, problem: SessionError) -> tuple[dict[str, Any], str]:
        for path in self._version_files(sample_id):
            try:
                payload = self._valid_session(path, sample_id)
            except SessionError:
                continue
            kept = self._history(sample_id) / f"damaged-{_stamp()}.json"
            payload["log"].append({"at": utc_now(), "action": f"Recovered revision {payload['revision']}"})
            try:
                # A copy, because a sample without its file would disappear when the next step fails.
                sessions.atomic_write_bytes(kept, self._session_path(sample_id).read_bytes())
                payload = self._store(payload)
            except OSError as exc:
                raise WorkbenchError(
                    "The saved file of this sample is damaged, and it cannot be recovered now: "
                    f"{exc.strerror or exc}. The earlier versions are still there."
                ) from exc
            text = (
                f"was damaged. The version saved {_version_time(path):%Y-%m-%d %H:%M:%S} UTC was recovered "
                f"from the history. The damaged file is kept as {kept.name}."
            )
            # The project page loads every sample first, so the page of the sample rarely gets this text.
            self._tell(f"The saved file of {payload['sample']['name']} {text}")
            return payload, f"The saved file of this sample {text}"
        raise WorkbenchError(
            f"This sample cannot be opened, and there is no earlier version. {problem}"
        ) from problem

    def _thin(self, history: Path) -> None:
        """Keep the newest versions, then one for each ten minutes of the last day, then one for each day."""
        files = sorted(
            (path for path in history.glob("*.json") if _VERSION.fullmatch(path.stem)), reverse=True
        )
        yesterday = datetime.now(UTC) - timedelta(days=1)
        kept: set[str] = set()
        for path in files[KEEP_NEWEST_VERSIONS:]:
            saved = _version_time(path)
            slot = (
                saved.strftime("%Y%m%d%H") + str(saved.minute // 10)
                if saved > yesterday
                else saved.strftime("%Y%m%d")
            )
            if slot in kept:
                path.unlink(missing_ok=True)
            kept.add(slot)


# --------------------------------------------------------------------------
# Checks shared with the server


def check_number(value: Any, label: str, low: float, high: float, *, optional: bool = False) -> float | None:
    if value is None and optional:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise WorkbenchError(f"{label} must be a number.")
    if not low <= value <= high:
        raise WorkbenchError(f"{label} must be from {low:g} to {high:g}.")
    return value


def check_years(earliest: Any, latest: Any) -> dict[str, int]:
    first = check_number(earliest, "The earliest year", 1, 3000)
    last = check_number(latest, "The latest year", 1, 3000)
    if first != int(first) or last != int(last):
        raise WorkbenchError("Years must be whole numbers.")
    if first > last:
        raise WorkbenchError("The earliest year must not be after the latest year.")
    return {"from": int(first), "to": int(last)}


def _project_name(value: Any) -> str:
    return _text(value, "The project name", 120, required=True)


def _project_place(value: Any) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise WorkbenchError("The project settings are incomplete.")
    latitude, longitude = value.get("latitude"), value.get("longitude")
    if (latitude is None) != (longitude is None):
        raise WorkbenchError("Enter both latitude and longitude, or leave both empty.")
    return {
        "name": _text(value.get("name"), "The place name", 120),
        "latitude": check_number(latitude, "The latitude", -90, 90, optional=True),
        "longitude": check_number(longitude, "The longitude", -180, 180, optional=True),
    }


def _project_years(value: Any) -> dict[str, int]:
    if not isinstance(value, Mapping):
        raise WorkbenchError("The project settings are incomplete.")
    return check_years(value.get("from"), value.get("to"))


def safe_file_name(name: str) -> str:
    """Turn an uploaded name into one plain file name."""
    name = unicodedata.normalize("NFC", re.split(r"[\\/]", str(name))[-1])
    name = re.sub(r'[\x00-\x1f\x7f<>:"|?*]', "", name).strip(" .")
    stem, suffix = os.path.splitext(name)
    return f"{stem[:100]}{suffix[:10]}" if stem else "scan"


def _version_time(path: Path) -> datetime:
    return datetime.strptime(path.stem.split("-")[1], "%Y%m%dT%H%M%S%fZ").replace(tzinfo=UTC)


def _stamp() -> str:
    now = datetime.now(UTC)
    return f"{now:%Y%m%dT%H%M%S}{now.microsecond // 1000:03d}Z"


def _text(value: Any, label: str, limit: int, *, required: bool = False) -> str:
    if value is None:
        value = ""
    if not isinstance(value, str) or len(value.strip()) > limit:
        raise WorkbenchError(f"{label} must be text of at most {limit} characters.")
    if required and not value.strip():
        raise WorkbenchError(f"{label} is empty.")
    return value.strip()


def _is_image(path: Path) -> bool:
    return path.suffix.lower() in IMAGE_SUFFIXES and not path.name.startswith(".") and path.is_file()


def _is_identifier(value: str) -> bool:
    try:
        sessions.identifier(value, "id")
    except SessionError:
        return False
    return True


def _identifier_from(name: str) -> str:
    plain = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]+", "-", plain).strip("-")[:48].strip("-") or "sample"


def _free_name(folder: Path, name: str) -> Path:
    stem, suffix = os.path.splitext(name)
    candidate = folder / name
    number = 2
    while candidate.exists():
        candidate = folder / f"{stem} ({number}){suffix}"
        number += 1
    return candidate


def _chosen_image(location: str) -> Path:
    """The image at a location the user typed. Folders and other files are refused."""
    text = str(location).strip().strip("\"'")
    path = Path(text).expanduser()
    if not text or not path.is_absolute():
        raise WorkbenchError("Enter the full location of the scan, from the top folder to the file name.")
    if path.suffix.lower() not in IMAGE_SUFFIXES:
        raise WorkbenchError("This is not a scan. Use a TIFF, PNG, JPEG or BMP file.")
    if not path.is_file():
        raise NotFound(f"There is no file at {path}.")
    return path


def _stated_dpi(scan: Mapping[str, Any]) -> float | None:
    """The resolution in the file. Two different values are none, because widths need one for all directions."""
    across, down = scan["dpi_x"], scan["dpi_y"]
    return None if across and down and abs(across / down - 1) > 0.01 else across


def _valid_scan_entry(entry: Any) -> bool:
    return (
        isinstance(entry, dict)
        and isinstance(entry.get("id"), str)
        and bool(_SCAN_ID.fullmatch(entry["id"]))
        and isinstance(entry.get("sha256"), str)
        and entry["sha256"].startswith(entry["id"])
        and isinstance(entry.get("path"), str)
        and isinstance(entry.get("file_name"), str)
        and isinstance(entry.get("linked"), bool)
        and all(isinstance(entry.get(key), int) for key in ("width", "height", "bits", "channels"))
        and all(
            entry.get(key, "") is None or isinstance(entry.get(key), (int, float))
            for key in ("dpi_x", "dpi_y")
        )
    )
