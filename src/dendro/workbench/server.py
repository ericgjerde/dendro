"""The local web server of the workbench.

Only this computer can reach it, because it listens on 127.0.0.1. Other web
pages in the same browser could still send requests to that address, so every
call must name this server in the Host header and carry a token that is new for
each run. Paths never come from a request, except where the user names a scan.
"""

from __future__ import annotations

import json
import mimetypes
import os
import re
import secrets
import socketserver
import sys
import threading
import time
import traceback
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, quote, urlsplit

from ..imaging.session import (
    SOFTWARE,
    SessionError,
    atomic_write_bytes,
    atomic_write_json,
    read_session,
    session_bytes,
    utc_now,
)
from .charts import Line, curve_chart, line_chart, offset_chart, probability_chart
from .compare import RING_COUNTS, Combination, combine, shift_table
from .dating import DatingEngine, DatingRequest
from .errors import NotFound, ScanUnavailable, WorkbenchError, sentence
from .exports import combined_csv, widths_csv, widths_tucson
from .jobs import Jobs
from .project import Project, check_number, check_years
from .report import build_report
from .results import (
    UNREADABLE,
    confirmed_years,
    in_words,
    mark_needed,
    ring_count_by_hand,
    stored_dating,
    view_dating,
)
from .scans import DETECTION, OpenScan, ScanCache, find_rings, jpeg
from .series import Series, json_widths, sample_series
from .summary import describe_combination, describe_sample

MAX_JSON_BYTES = 32 * 1024 * 1024
PRESENCE_SECONDS = 15
THUMBNAIL_SIDE = 640
REPORT_IMAGE_SIDE = 1800
PAGE_POLICY = (
    "default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self' blob: data:; connect-src 'self'; "
    "base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
)
# Reports carry their own styles and pictures and never run a script.
REPORT_POLICY = "default-src 'none'; style-src 'unsafe-inline'; img-src data:; frame-ancestors 'none'"


@dataclass(slots=True)
class Reply:
    body: bytes
    content_type: str
    status: int = 200
    headers: dict[str, str] = field(default_factory=dict)


class Body:
    """The body of one request. It counts what is left, so nothing reads past the end."""

    def __init__(self, stream: Any, length: int):
        self._stream = stream
        self.left = length

    def read(self, size: int) -> bytes:
        data = self._stream.read(min(size, self.left))
        self.left -= len(data)
        return data


@dataclass(slots=True)
class Call:
    """One request, after the access checks."""

    names: tuple[str, ...]  # The variable parts of the address.
    query: dict[str, str]
    json: Callable[[], dict[str, Any]]
    body: Body

    def number(self, name: str, default: float, low: float, high: float) -> float:
        try:
            value = float(self.query.get(name, default))
        except ValueError as exc:
            raise WorkbenchError(f"{name} must be a number.") from exc
        return check_number(value, name, low, high)


class AccessError(WorkbenchError):
    def __init__(self, status: int, code: str, message: str):
        super().__init__(message)
        self.status = status
        self.code = code


ROUTES: list[tuple[str, re.Pattern[str], Callable[[Workbench, Call], Any]]] = []


def route(method: str, pattern: str) -> Callable:
    """Register a handler. ``:id`` is a sample or scan name, ``:n`` is a whole number."""
    parts = pattern.replace(":id", r"([a-z0-9][a-z0-9-]{0,63})").replace(":n", r"(-?\d{1,6})")

    def register(function: Callable) -> Callable:
        ROUTES.append((method, re.compile(f"/api{parts}"), function))
        return function

    return register


def json_reply(payload: Any, status: int = 200) -> Reply:
    data = json.dumps(payload, allow_nan=False, ensure_ascii=False).encode("utf-8")
    return Reply(data, "application/json; charset=utf-8", status, {"Cache-Control": "no-store"})


def picture(data: bytes, content_type: str = "image/png") -> Reply:
    # The address holds the fingerprint of the scan, so the picture never changes.
    return Reply(data, content_type, headers={"Cache-Control": "private, max-age=31536000, immutable"})


class Workbench:
    """The application behind the pages. One instance serves one project."""

    def __init__(self, project: Project, engine: DatingEngine):
        self.project = project
        self.engine = engine
        self.scans = ScanCache()
        self.jobs = Jobs()
        self.stop: Callable[[], None] = lambda: None
        self._lock = threading.Lock()
        self._present: dict[str, dict[str, float]] = {}
        self._tickets: dict[str, tuple[Path, str]] = {}
        self._building_job = ""

    # ----------------------------------------------------------------------
    # Project

    @route("GET", "/status")
    def status(self, call: Call) -> dict[str, Any]:
        return {"software": SOFTWARE, "folder": str(self.project.folder)}

    @route("GET", "/project")
    def show_project(self, call: Call) -> dict[str, Any]:
        scans = self.project.scans()
        available = {scan["sha256"]: scan for scan in scans}
        samples = []
        for sample_id in self.project.sample_ids():
            try:
                session, notice = self.project.load_sample(sample_id)
            except WorkbenchError as exc:
                samples.append({"id": sample_id, "name": sample_id, "problem": sentence(exc)})
                continue
            description = describe_sample(session, self.project.load_dating(sample_id))
            scan = available.get(session["scan"]["sha256"])
            samples.append(
                {
                    "id": sample_id,
                    "name": session["sample"]["name"],
                    "wood": session["sample"]["wood"],
                    "saved_at": session["saved_at"],
                    "scan_id": scan["id"] if scan else None,
                    "scan_name": session["scan"]["file_name"],
                    "scan_available": bool(scan and scan["available"]),
                    "path_count": len(session["paths"]),
                    "rings": description["combined"]["rings"] if description["combined"] else 0,
                    "open_points": len(description["open_points"]),
                    "dating": _short_dating(description["dating"]),
                    "notice": notice,
                }
            )
        return {
            **self.project.settings,
            "folder": str(self.project.folder),
            "software": SOFTWARE,
            "samples": samples,
            "scans": scans,
            "unlisted": self.project.unlisted_images(),
            "notices": self.project.notices,
        }

    @route("PUT", "/project")
    def change_project(self, call: Call) -> dict[str, Any]:
        return self.project.update_settings(call.json())

    @route("GET", "/references")
    def references(self, call: Call) -> dict[str, Any]:
        return self.engine.describe()

    @route("POST", "/quit")
    def quit(self, call: Call) -> dict[str, Any]:
        threading.Timer(0.2, self.stop).start()
        return {"stopping": True}

    # ----------------------------------------------------------------------
    # Scans

    @route("POST", "/scans")
    def upload_scan(self, call: Call) -> dict[str, Any]:
        return self.project.receive_scan(call.query.get("name", ""), call.body, call.body.left)

    @route("POST", "/scans/link")
    def link_scan(self, call: Call) -> dict[str, Any]:
        return self.project.link_scan(str(call.json().get("path", "")))

    @route("POST", "/scans/unlisted")
    def add_unlisted_scan(self, call: Call) -> dict[str, Any]:
        return self.project.add_unlisted(str(call.json().get("path", "")))

    @route("POST", "/scans/:id/location")
    def relocate_scan(self, call: Call) -> dict[str, Any]:
        return self.project.relocate_scan(call.names[0], str(call.json().get("path", "")))

    @route("POST", "/scans/:id/remove")
    def remove_scan(self, call: Call) -> dict[str, Any]:
        return {"removed": call.names[0], "file": self.project.remove_scan(call.names[0])}

    @route("GET", "/scans/:id")
    def show_scan(self, call: Call) -> dict[str, Any]:
        """Open the scan. This checks the fingerprint and decodes the picture."""
        entry = self.project.scan(call.names[0])
        scan = self._scan(call.names[0])
        return {
            **entry,
            "width": scan.width,
            "height": scan.height,
            "levels": len(scan.levels),
            "detection": DETECTION,
        }

    @route("GET", "/scans/:id/thumbnail")
    def thumbnail(self, call: Call) -> Reply:
        scan_id = self.project.scan(call.names[0])["id"]
        folder = self.project.folder / ".thumbnails"
        stored = folder / f"{scan_id}.jpg"
        if not stored.exists():
            folder.mkdir(exist_ok=True)
            atomic_write_bytes(stored, jpeg(self._scan(scan_id).thumbnail(THUMBNAIL_SIDE)), durable=False)
        return picture(stored.read_bytes(), "image/jpeg")

    @route("GET", "/scans/:id/tile/:n/:n/:n")
    def tile(self, call: Call) -> Reply:
        scan_id, level, column, row = call.names
        return picture(self._scan(scan_id).tile(int(level), int(column), int(row)))

    @route("GET", "/scans/:id/strip/:n/:n/:n")
    def strip_tile(self, call: Call) -> Reply:
        scan_id, level, column, row = call.names
        try:
            points = [[float(value) for value in pair.split(",")] for pair in call.query["points"].split(";")]
            if not 2 <= len(points) <= 200 or any(len(point) != 2 for point in points):
                raise ValueError("wrong number of values")
        except (KeyError, ValueError) as exc:
            raise WorkbenchError("The path in this address is not valid.") from exc
        return picture(self._scan(scan_id).strip_tile(points, int(level), int(column), int(row)))

    @route("POST", "/scans/:id/profile")
    def profile(self, call: Call) -> dict[str, Any]:
        return {"values": self._scan(call.names[0]).profile(_points(call.json()))}

    @route("POST", "/scans/:id/detect")
    def detect(self, call: Call) -> dict[str, Any]:
        values = call.json()
        self._scan(call.names[0])  # Checks that the file is still the scan that is on the screen.
        smallest = check_number(values.get("min_ring_width_mm"), "The smallest width", 0.01, 50)
        largest = check_number(values.get("max_ring_width_mm"), "The largest width", 0.02, 100)
        if smallest >= largest:
            raise WorkbenchError("The smallest width must be below the largest width.")
        return find_rings(
            self.project.scan_file(call.names[0]),
            _points(values),
            dpi=check_number(values.get("dpi"), "The scale", 1, 100_000),
            sensitivity=check_number(values.get("sensitivity"), "The sensitivity", 0, 1),
            min_ring_width_mm=smallest,
            max_ring_width_mm=largest,
        )

    def _scan(self, scan_id: str) -> OpenScan:
        entry = self.project.scan(scan_id)
        return self.scans.open(self.project.scan_file(scan_id), entry["sha256"])

    # ----------------------------------------------------------------------
    # Samples

    @route("POST", "/samples")
    def create_sample(self, call: Call) -> dict[str, Any]:
        values = call.json()
        imported = values.get("session")
        if imported is not None and not isinstance(imported, dict):
            raise WorkbenchError("This is not a Dendro session file.")
        session = self.project.create_sample(
            values.get("name"),
            str(values.get("scan_id", "")),
            imported,
            same_scan=values.get("same_scan") is True,
        )
        return self._sample(session)

    @route("GET", "/samples/:id")
    def show_sample(self, call: Call) -> dict[str, Any]:
        session, notice = self.project.load_sample(call.names[0])
        return self._sample(session, notice)

    @route("PUT", "/samples/:id")
    def save_sample(self, call: Call) -> dict[str, Any]:
        values = call.json()
        base = values.get("base_revision")
        if isinstance(base, bool) or not isinstance(base, int) or not isinstance(values.get("session"), dict):
            raise WorkbenchError("These measurements were not saved. The request is incomplete.")
        session = self.project.save_sample(call.names[0], values["session"], base)
        return {
            "revision": session["revision"],
            "saved_at": session["saved_at"],
            "binding": session["scan"]["binding"],
            "description": describe_sample(session, self.project.load_dating(call.names[0])),
        }

    @route("POST", "/samples/:id/presence")
    def presence(self, call: Call) -> dict[str, Any]:
        """Tell a window whether the same sample is open in another one."""
        values, now = call.json(), time.monotonic()
        window = str(values.get("window", ""))[:64]
        with self._lock:
            windows = self._present.setdefault(call.names[0], {})
            for key in [key for key, seen in windows.items() if now - seen > PRESENCE_SECONDS]:
                del windows[key]
            if values.get("leaving"):
                windows.pop(window, None)
            elif window:
                windows[window] = now
            others = len(windows) - (window in windows)
        session, _ = self.project.load_sample(call.names[0])
        return {"others": others, "revision": session["revision"]}

    @route("GET", "/samples/:id/versions")
    def versions(self, call: Call) -> dict[str, Any]:
        return {"versions": self.project.versions(call.names[0])}

    @route("POST", "/samples/:id/restore")
    def restore(self, call: Call) -> dict[str, Any]:
        return self._sample(self.project.restore(call.names[0], str(call.json().get("version", ""))))

    @route("POST", "/samples/:id/remove")
    def remove(self, call: Call) -> dict[str, Any]:
        self.project.remove_sample(call.names[0])
        return {"removed": call.names[0]}

    def _sample(self, session: dict[str, Any], notice: str = "") -> dict[str, Any]:
        sample_id, sha256 = session["sample"]["id"], session["scan"]["sha256"]
        scan = next((item for item in self.project.scans() if item["sha256"] == sha256), None)
        return {
            "session": session,
            "notice": notice,
            "scan": scan,
            "description": describe_sample(session, self.project.load_dating(sample_id)),
        }

    # ----------------------------------------------------------------------
    # Charts

    @route("GET", "/samples/:id/chart/:id")
    def chart(self, call: Call) -> Reply:
        session, _ = self.project.load_sample(call.names[0])
        width, height = int(call.number("width", 800, 200, 6000)), int(call.number("height", 240, 100, 2000))
        kind = call.names[1]
        if kind in ("pair", "shifts"):
            svg = self._pair_chart(session, call, kind, width, height)
        elif kind in ("probability", "curve"):
            dating = view_dating(session, self.project.load_dating(call.names[0]))
            if not dating:
                raise NotFound("This sample has not been dated yet.")
            result = dating["result"]
            if kind == "probability":
                svg = probability_chart(
                    result["posterior"] or [],
                    width=width,
                    height=height,
                    year_range=result["year_range"],
                    best=result["outer_ring_year"],
                )
            else:
                svg = curve_chart(result["curve"], result["local_support"], width=width)
        else:
            raise NotFound("There is no such chart.")
        return Reply(svg.encode("utf-8"), "image/svg+xml", headers={"Cache-Control": "no-store"})

    def _pair_chart(self, session: dict[str, Any], call: Call, kind: str, width: int, height: int) -> str:
        series = {item.key: item for item in sample_series(session)}
        first, second = series.get(call.query.get("first", "")), series.get(call.query.get("second", ""))
        if first is None or second is None:
            raise NotFound("These paths have no rings to compare yet.")
        shift = int(call.number("shift", 0, -10_000, 10_000))
        if kind == "shifts":
            middle = int(call.number("middle", 0, -10_000, 10_000))
            rows = shift_table(first, second, middle)
            return offset_chart(rows, width=width, height=height, chosen=shift)
        # Both paths end together at shift 0. The numbers on the axis are those of the first path.
        moved = len(first.rings) - len(second.rings) + shift
        lines = [_line(first, "s1", 0), _line(second, "s2", moved)]
        return line_chart(
            lines,
            width=width,
            height=height,
            x_name=f"Ring of path {first.name}, counted from the pith side",
            log=True,
        )

    # ----------------------------------------------------------------------
    # Dating

    @route("GET", "/samples/:id/combined")
    def combined(self, call: Call) -> dict[str, Any] | None:
        """The common series of a sample when some paths are left out."""
        session, _ = self.project.load_sample(call.names[0])
        without = [key for key in call.query.get("without", "").split(",") if key]
        return describe_combination(session, combine(session, without))

    @route("POST", "/samples/:id/date")
    def date_sample(self, call: Call) -> dict[str, Any]:
        sample_id, values = call.names[0], call.json()
        session, _ = self.project.load_sample(sample_id)
        without = values.get("without", [])
        if not isinstance(without, list) or not all(isinstance(key, str) for key in without):
            raise WorkbenchError("The paths to leave out are not valid.")
        rings = combine(session, without)
        if rings is None:
            raise WorkbenchError("Choose at least one path with measured rings.")
        years = check_years(values.get("year_from"), values.get("year_to"))
        latitude = check_number(values.get("latitude"), "The latitude", -90, 90, optional=True)
        longitude = check_number(values.get("longitude"), "The longitude", -180, 180, optional=True)
        if (latitude is None) != (longitude is None):
            raise WorkbenchError("Enter both latitude and longitude, or leave both empty.")
        place = None if latitude is None else (float(latitude), float(longitude))
        by_hand = values.get("ring_count")
        if by_hand is not None and by_hand not in RING_COUNTS:
            raise WorkbenchError("Say how well the ring count is known.")
        request = self._request(session, rings, str(values.get("species") or ""), by_hand)
        span = (years["from"], years["to"])

        def work(progress: Callable[[str], None]) -> dict[str, Any]:
            result = self.engine.date(request, place, span, progress)
            self.project.save_dating(
                sample_id,
                stored_dating(
                    request, result, place=place, years=span, by_hand=by_hand is not None, without=without
                ),
            )
            return {"status": result["status"]}

        return {"job": self.jobs.start(work)}

    def _request(
        self, session: Mapping[str, Any], rings: Combination, species: str, by_hand: str | None
    ) -> DatingRequest:
        description = describe_combination(session, rings)
        return DatingRequest(
            name=session["sample"]["name"],
            rings=rings,
            species=self.engine.check_wood(species),
            ring_count=by_hand or rings.ring_count,
            bark_edge=description["meaning"]["kind"] == "cutting_date",
        )

    @route("GET", "/jobs/:id")
    def job(self, call: Call) -> dict[str, Any]:
        return self.jobs.get(call.names[0])

    @route("POST", "/building")
    def date_building(self, call: Call) -> dict[str, Any]:
        """Date every measured sample of the project together. Each sample gets its result from this."""
        settings = self.project.settings
        latitude, longitude = settings["place"]["latitude"], settings["place"]["longitude"]
        if latitude is None or longitude is None:
            raise WorkbenchError(
                "Enter the latitude and longitude of the building in the project settings first."
            )
        place, years = (latitude, longitude), (settings["years"]["from"], settings["years"]["to"])
        chosen, left_out = [], []
        for sample_id in self.project.sample_ids():
            try:
                session, _ = self.project.load_sample(sample_id)
            except WorkbenchError:
                left_out.append({"name": sample_id, "reason": "Its file cannot be read."})
                continue
            name = session["sample"]["name"]
            dating = view_dating(session, self.project.load_dating(sample_id))
            without = dating["settings"]["without"] if dating else []
            rings = combine(session, without)
            if rings is None:
                without, rings = [], combine(session)
            if rings is None:
                left_out.append({"name": name, "reason": "It has no measured rings."})
                continue
            by_hand = ring_count_by_hand(dating)
            try:
                request = self._request(session, rings, session["sample"]["wood"], by_hand)
            except WorkbenchError as exc:
                if exc.code != "invalid":
                    raise
                raise WorkbenchError(f"{name}: {sentence(exc)}") from exc
            chosen.append((sample_id, request, {"by_hand": by_hand is not None, "without": without}))
        requests = [request for _, request, _ in chosen]
        if len(requests) < 2:
            raise WorkbenchError("Measure at least two samples first.")
        name, uses = Counter(request.name for request in requests).most_common(1)[0]
        if uses > 1:
            raise WorkbenchError(f"{uses} samples have the name {name}. Give each sample its own name first.")

        def work(progress: Callable[[str], None]) -> dict[str, Any]:
            found = self.engine.date_together(requests, place, years, progress)
            rows = []
            for (sample_id, request, asked), result in zip(chosen, found["timbers"], strict=True):
                stored = stored_dating(
                    request,
                    result,
                    place=place,
                    years=years,
                    together={
                        "timbers": len(chosen),
                        "matches": _own_matches(request.name, found["matches"]),
                        "warnings": found["warnings"],
                    },
                    **asked,
                )
                self.project.save_dating(sample_id, stored)
                rows.append({"sample_id": sample_id, "name": request.name, **stored})
            record = {
                "at": utc_now(),
                "rows": rows,
                "matches": found["matches"],
                "left_out": left_out,
                "warnings": found["warnings"],
            }
            atomic_write_json(self._building_file, record)
            return {"timbers": len(rows)}

        self._building_job = self.jobs.start(work)
        return {"job": self._building_job}

    @route("GET", "/building")
    def show_building(self, call: Call) -> dict[str, Any]:
        """The last joint result. ``job`` names a calculation that still runs."""
        job = self._building_job if self.jobs.active(self._building_job) else None
        empty = {
            "job": job, "at": None, "rows": [], "matches": [], "left_out": [], "warnings": [], "problem": "",
        }  # fmt: skip
        again = f"{UNREADABLE} Date all timbers again."
        if not self._building_file.exists():
            return empty
        try:
            stored = {**empty, **read_session(self._building_file)}
        except SessionError:
            return {**empty, "problem": again}
        rows, names, left_out = [], {}, list(stored["left_out"])
        for row in stored["rows"]:
            try:
                session, _ = self.project.load_sample(row["sample_id"])
            except NotFound:
                continue  # The sample was taken out of the project.
            except WorkbenchError:
                left_out.append({"name": row["name"], "reason": "Its file cannot be read."})
                continue
            view = view_dating(session, row)
            if view is None:
                # The timbers depend on each other, so a part of the result says nothing.
                return {**empty, "problem": again}
            names[row["name"]] = session["sample"]["name"]
            latest = self.project.load_dating(row["sample_id"])
            replaced = latest is not None and latest["at"] != row["at"]
            rows.append({**view, "name": session["sample"]["name"], "replaced": replaced})
        for row in rows:
            # A timber with too few rings has no partners.
            partners = row["result"].get("supported_by", [])
            row["supported_by"] = [names[name] for name in partners if name in names]
        # A sample can have a new name since then.
        matches = mark_needed(
            [
                in_words({**match, "first": names[match["first"]], "second": names[match["second"]]})
                for match in stored["matches"]
                if match["first"] in names and match["second"] in names
            ]
        )
        return {**stored, "job": job, "rows": rows, "matches": matches, "left_out": left_out}

    @property
    def _building_file(self) -> Path:
        return self.project.folder / "building-date.json"

    # ----------------------------------------------------------------------
    # Files

    @route("POST", "/samples/:id/export")
    def export(self, call: Call) -> dict[str, Any]:
        """Write files into the project folder and return addresses to open them."""
        sample_id, kind = call.names[0], call.json().get("kind")
        session, _ = self.project.load_sample(sample_id)
        description = describe_sample(session, self.project.load_dating(sample_id))
        dating, series = description["dating"], sample_series(session)
        years = confirmed_years(dating)
        folder = self.project.folder / "measurements"
        if kind == "session":
            return {"files": [self._write(folder / f"{sample_id}.session.json", session_bytes(session))]}
        if kind == "report":
            scan = next(
                (item for item in self.project.scans() if item["sha256"] == session["scan"]["sha256"]), None
            )
            if scan is None:
                raise ScanUnavailable("The scan of this sample is not part of the project.")
            page = build_report(
                project=self.project.settings,
                session=session,
                scan=scan,
                description=description,
                preview=self._scan(scan["id"]).preview(REPORT_IMAGE_SIDE),
            )
            return {
                "files": [
                    self._write(self.project.folder / "reports" / f"{sample_id}.html", page.encode("utf-8"))
                ]
            }
        if not series:
            raise WorkbenchError("There are no measured rings to export.")
        if kind == "csv":
            files = {item.key: widths_csv(item, years.get(item.key)) for item in series}
            rings = combine(session, dating["settings"]["without"] if dating else [])
            if rings and len(rings.used) > 1:
                last = dating["result"]["outer_ring_year"] if years and not dating["news"] else None
                files["average"] = combined_csv(rings, last)
            else:
                (folder / f"{sample_id}-average.csv").unlink(missing_ok=True)
            return {
                "files": [
                    self._write(folder / f"{sample_id}-{name}.csv", text.encode())
                    for name, text in files.items()
                ]
            }
        if kind == "tucson":
            # Calendar years and ring numbers never share a file.
            groups = {
                "": [(item, years[item.key]) for item in series if item.key in years],
                "-ring-numbers": [(item, None) for item in series if item.key not in years],
            }
            for suffix, group in groups.items():
                if not group:  # The older file shows years that no longer hold, or a sample without its years.
                    (folder / f"{sample_id}{suffix}.rwl").unlink(missing_ok=True)
            return {
                "files": [
                    self._write(
                        folder / f"{sample_id}{suffix}.rwl", widths_tucson(sample_id, group).encode("ascii")
                    )
                    for suffix, group in groups.items()
                    if group
                ]
            }
        raise WorkbenchError("This file type is not known.")

    def _write(self, path: Path, data: bytes) -> dict[str, Any]:
        atomic_write_bytes(path, data)
        ticket = secrets.token_urlsafe(24)
        with self._lock:
            self._tickets[ticket] = (path, path.name)
        return {
            "file": path.relative_to(self.project.folder).as_posix(),
            "view": f"/view/{ticket}" if path.suffix == ".html" else None,
            "download": f"/download/{ticket}",
        }

    def ticket(self, kind: str, ticket: str) -> Reply:
        """Serve a file that this run has written. The address cannot be guessed."""
        with self._lock:
            path, name = self._tickets.get(ticket, (None, ""))
        if path is None or not path.is_file() or (kind == "view" and path.suffix != ".html"):
            raise NotFound("This link has expired. Create the file again in the workbench.")
        headers = {"Cache-Control": "no-store", "Content-Security-Policy": REPORT_POLICY}
        if kind == "download":
            headers["Content-Disposition"] = f"attachment; filename*=UTF-8''{quote(name)}"
        types = {
            ".html": "text/html; charset=utf-8",
            ".csv": "text/csv; charset=utf-8",
            ".json": "application/json",
        }
        return Reply(
            path.read_bytes(), types.get(path.suffix, "text/plain; charset=us-ascii"), headers=headers
        )


# --------------------------------------------------------------------------
# Helpers for the routes


def _points(values: Mapping[str, Any]) -> list[list[float]]:
    points = values.get("points")
    if not isinstance(points, list) or not 2 <= len(points) <= 200:
        raise WorkbenchError("A path needs from 2 to 200 points.")
    for point in points:
        if not isinstance(point, list) or len(point) != 2:
            raise WorkbenchError("Each point of a path needs two numbers.")
        for value in point:
            check_number(value, "A point of the path", -10_000_000, 10_000_000)
    return points


def _line(series: Series, style: str, moved: int) -> Line:
    points = []
    for ring, width in zip(series.rings, json_widths(series)):
        text = {"missing": "no width", "absent": "absent ring"}.get(ring.kind) or f"{width:.2f} mm"
        points.append((ring.number + moved, width, f"Path {series.path_name}, ring {ring.number}: {text}"))
    return Line(f"Path {series.path_name}", style, points)


def _own_matches(name: str, matches: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """The matches of one timber. ``offset`` is the last ring of the other timber minus its own."""
    own = []
    for match in matches:
        if name in (match["first"], match["second"]):
            first = match["first"] == name
            other = match["second"] if first else match["first"]
            own.append(
                {**match, "first": name, "second": other, "offset": match["offset"] * (1 if first else -1)}
            )
    return own


def _short_dating(dating: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if not dating:
        return None
    return {
        "status": dating["result"]["status"],
        "label": dating["label"],
        "stale": dating["stale"],
        "headline": dating["meaning"]["headline"] if dating["meaning"] else "",
    }


# --------------------------------------------------------------------------
# HTTP


class WorkbenchServer(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 128
    allow_reuse_address = os.name != "nt"
    allow_reuse_port = False  # Two servers on one port would share the requests.

    def __init__(self, workbench: Workbench, port: int = 0, token: str | None = None):
        super().__init__(("127.0.0.1", port), Handler)
        self.workbench = workbench
        self.token = token or secrets.token_urlsafe(32)
        self.allowed_hosts = {f"127.0.0.1:{self.server_port}", f"localhost:{self.server_port}"}
        self.pages = _static_files()
        workbench.stop = self.shutdown

    @property
    def url(self) -> str:
        # The part after # stays in the browser. It is not sent or logged.
        return f"http://127.0.0.1:{self.server_port}/#token={self.token}"

    def server_bind(self) -> None:
        # HTTPServer looks up the host name here, which can wait for a slow name server.
        socketserver.TCPServer.server_bind(self)
        self.server_name, self.server_port = "127.0.0.1", self.server_address[1]

    def handle_error(self, request: Any, client_address: Any) -> None:
        if not isinstance(sys.exc_info()[1], (ConnectionError, TimeoutError)):
            super().handle_error(request, client_address)


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "Dendro"
    sys_version = ""
    timeout = 300
    server: WorkbenchServer

    def do_GET(self) -> None:
        self._respond("GET")

    def do_HEAD(self) -> None:
        self._respond("GET")

    def do_POST(self) -> None:
        self._respond("POST")

    def do_PUT(self) -> None:
        self._respond("PUT")

    def log_message(self, *_: Any) -> None:
        """Requests are not logged. Problems are printed by ``_respond``."""

    def _respond(self, method: str) -> None:
        self._body = Body(self.rfile, 0)
        try:
            reply = self._answer(method)
        except WorkbenchError as exc:
            if not isinstance(exc, AccessError):
                self._discard_rest()
            reply = json_reply({"error": {"code": exc.code, "message": sentence(exc)}}, exc.status)
        except ConnectionError, TimeoutError:
            self.close_connection = True
            return
        except OSError as exc:
            traceback.print_exc(file=sys.stderr)
            self._discard_rest()
            message = f"The computer could not finish this step: {exc.strerror or exc}."
            reply = json_reply(
                {"error": {"code": "system", "message": message}}, HTTPStatus.INTERNAL_SERVER_ERROR
            )
        except Exception:
            traceback.print_exc(file=sys.stderr)
            self._discard_rest()
            message = (
                "Something went wrong in the workbench. Your saved work is not affected. "
                "Details are in the terminal."
            )
            reply = json_reply(
                {"error": {"code": "internal", "message": message}}, HTTPStatus.INTERNAL_SERVER_ERROR
            )
        self._send(reply)

    def _answer(self, method: str) -> Reply:
        self._body.left = self._content_length()
        if self.headers.get("Host", "").lower() not in self.server.allowed_hosts:
            raise AccessError(
                HTTPStatus.FORBIDDEN, "wrong_host", "This address does not belong to the workbench."
            )
        address = urlsplit(self.path)
        if method == "GET" and address.path in self.server.pages:
            return self._page(address.path)
        if method == "GET" and (match := re.fullmatch(r"/(view|download)/([\w-]{32})", address.path)):
            return self.server.workbench.ticket(*match.groups())
        if not address.path.startswith("/api/"):
            raise NotFound("There is no such page.")
        self._check_access()

        known = False
        for allowed, pattern, function in ROUTES:
            match = pattern.fullmatch(address.path)
            if not match:
                continue
            known = True
            if allowed != method:
                continue
            query = {key: values[-1] for key, values in parse_qs(address.query).items()}
            result = function(self.server.workbench, Call(match.groups(), query, self._json, self._body))
            return result if isinstance(result, Reply) else json_reply(result)
        if known:
            raise AccessError(
                HTTPStatus.METHOD_NOT_ALLOWED, "method", "This address does not support that request."
            )
        raise NotFound("There is no such address.")

    def _check_access(self) -> None:
        """Only the page that this server delivered may use the API."""
        own = {f"http://{host}" for host in self.server.allowed_hosts}
        if self.headers.get("Origin", next(iter(own))) not in own:
            raise AccessError(
                HTTPStatus.FORBIDDEN, "wrong_origin", "Another web page tried to use the workbench."
            )
        if self.headers.get("Sec-Fetch-Site", "same-origin") not in ("same-origin", "none"):
            raise AccessError(
                HTTPStatus.FORBIDDEN, "wrong_origin", "Another web page tried to use the workbench."
            )
        given = self.headers.get("X-Dendro-Token", "")
        if not secrets.compare_digest(given.encode(), self.server.token.encode()):
            raise AccessError(
                HTTPStatus.UNAUTHORIZED,
                "token",
                "This page belongs to an earlier run of the workbench. Use the page that the new run opened.",
            )

    def _content_length(self) -> int:
        if self.headers.get("Transfer-Encoding"):
            self.close_connection = True
            raise AccessError(HTTPStatus.LENGTH_REQUIRED, "length", "The request must state its length.")
        text = self.headers.get("Content-Length", "0")
        if not re.fullmatch(r"\d{1,15}", text):
            self.close_connection = True
            raise AccessError(HTTPStatus.BAD_REQUEST, "length", "The length of the request is not valid.")
        return int(text)

    def _json(self) -> dict[str, Any]:
        if self.headers.get_content_type() != "application/json":
            raise AccessError(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, "media_type", "The request must be JSON.")
        if self._body.left > MAX_JSON_BYTES:
            raise AccessError(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, "too_large", "The request is too large.")
        data = self._body.read(self._body.left)
        try:
            payload = json.loads(data, parse_constant=_no_constant)
        except (ValueError, RecursionError) as exc:
            raise WorkbenchError("The request is not valid JSON.") from exc
        if not isinstance(payload, dict):
            raise WorkbenchError("The request must be a JSON object.")
        return payload

    def _discard_rest(self) -> None:
        """Read what is left of a refused upload, so that the browser receives the reason."""
        stop = time.monotonic() + 10
        try:
            while self._body.left and time.monotonic() < stop and self._body.read(1 << 20):
                pass
        except OSError:
            pass  # The browser gave up. There is nobody to answer.

    def _page(self, path: str) -> Reply:
        source, content_type = self.server.pages[path]
        headers = {"Cache-Control": "no-cache"}
        if path == "/":
            headers["Content-Security-Policy"] = PAGE_POLICY
        return Reply(source.read_bytes(), content_type, headers=headers)

    def _send(self, reply: Reply) -> None:
        if self._body.left:
            self.close_connection = True  # The rest of the request would be read as the next one.
        try:
            self.send_response(reply.status)
            self.send_header("Content-Type", reply.content_type)
            self.send_header("Content-Length", str(len(reply.body)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Cross-Origin-Resource-Policy", "same-origin")
            self.send_header("Cross-Origin-Opener-Policy", "same-origin")
            for name, value in reply.headers.items():
                self.send_header(name, value)
            if self.close_connection:
                self.send_header("Connection", "close")
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(reply.body)
        except ConnectionError, TimeoutError:
            self.close_connection = True


def _no_constant(name: str) -> None:
    raise ValueError(f"{name} is not allowed")


def _static_files() -> dict[str, tuple[Any, str]]:
    """Every page file by its address. Nothing else on the disk can be asked for."""
    folder = resources.files(__package__) / "static"
    types = {
        ".js": "text/javascript; charset=utf-8",
        ".css": "text/css; charset=utf-8",
        ".svg": "image/svg+xml",
    }
    pages = {}
    for item in folder.iterdir():
        suffix = Path(item.name).suffix
        if item.name == "index.html":
            pages["/"] = (item, "text/html; charset=utf-8")
        elif suffix in types or suffix == ".png":
            pages[f"/static/{item.name}"] = (item, types.get(suffix) or mimetypes.types_map[suffix])
    return pages
