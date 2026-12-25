"""Measurement sessions: file format, validation, scan identity and safe saving.

Two layouts are in use.

* Schema 1 and 2 hold one path with complete widths, ordered bark to pith.
  ``dendro measure`` writes version 2, and ``dendro date`` reads it.
* Schema 3 holds several paths with gaps, absent rings and the edge condition.
  The workbench reads and writes it. Points run from the pith side to the bark
  side, and every position is a distance in scan pixels from the pith end.

``upgrade_session`` turns any version into version 3. Positions are stored in
pixels, so a corrected scale changes every width without touching the marks.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import secrets
import stat
import threading
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field, fields
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from .. import __version__

SESSION_FORMAT = "dendro-session"
SCHEMA_VERSION = 3
SINGLE_PATH_SCHEMA_VERSION = 2
SOFTWARE = f"dendro {__version__}"
MM_PER_INCH = 25.4

SCALE_SOURCES = ("unknown", "metadata", "entered", "calibrated", "imported")
SCAN_BINDINGS = ("verified", "unverified", "confirmed")
BOUNDARY_SOURCES = ("detected", "manual", "imported")
YES_NO_UNKNOWN = ("yes", "no", "unknown")
OUTER_EDGES = ("bark", "waney", "none", "unknown")

MAX_PATHS = 26
MAX_POINTS = 200
MAX_BOUNDARIES = 10_000
MAX_GAPS = 500
MAX_LOG_ENTRIES = 2_000
MIN_PATH_LENGTH_PX = 9.0

_SHA256 = re.compile(r"[0-9a-f]{64}")
_IDENTIFIER = re.compile(r"[a-z0-9](?:[a-z0-9-]{0,62}[a-z0-9])?")


class SessionError(ValueError):
    """A session file cannot be read or does not make sense."""


class ScanMismatchError(SessionError):
    """A session belongs to a different scan."""


class ScanNameError(ScanMismatchError):
    """A session without a fingerprint names another file. A person can know that it is the same scan."""


class NewerSessionError(SessionError):
    """A newer program wrote this session, so it must not be changed here."""


# --------------------------------------------------------------------------
# Files


def utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def file_sha256(path: str | Path) -> str:
    """Identify a file by its bytes, whatever its name or folder."""
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def atomic_write_bytes(path: str | Path, data: bytes, *, durable: bool = True) -> None:
    """Replace a file in one step.

    The data goes to a temporary file in the same folder, is flushed to disk,
    and is then renamed. An interrupted save leaves the old file or the new
    file, never a partial one.
    """
    target = Path(os.path.realpath(path))
    temporary = target.with_name(f".dendro-{secrets.token_hex(8)}.tmp")
    descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(data)
            stream.flush()
            if durable:
                os.fsync(stream.fileno())
        try:
            os.chmod(temporary, stat.S_IMODE(target.stat().st_mode))
        except FileNotFoundError:
            pass
        os.replace(temporary, target)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    if durable:
        _sync_directory(target.parent)


def _sync_directory(directory: Path) -> None:
    """Record the rename itself. Some filesystems do not allow this."""
    try:
        descriptor = os.open(directory, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(descriptor)
    except OSError:
        pass
    finally:
        os.close(descriptor)


def atomic_write_text(path: str | Path, text: str) -> None:
    atomic_write_bytes(path, text.encode("utf-8"))


def session_bytes(payload: Mapping[str, Any]) -> bytes:
    return (json.dumps(payload, indent=2, allow_nan=False, ensure_ascii=False) + "\n").encode("utf-8")


def atomic_write_json(path: str | Path, payload: Mapping[str, Any], *, durable: bool = True) -> None:
    atomic_write_bytes(path, session_bytes(payload), durable=durable)


def read_session(path: str | Path) -> dict[str, Any]:
    """Read a session file of any version without changing it."""
    path = Path(path)
    try:
        payload = json.loads(path.read_bytes())
    except OSError as exc:
        raise SessionError(f"Could not read measurement session {path}: {exc}") from exc
    except ValueError as exc:
        raise SessionError(f"Measurement session {path} is damaged or is not JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise SessionError(f"Measurement session {path} is not a session: expected a JSON object")
    return payload


# --------------------------------------------------------------------------
# Scan identity


@dataclass(frozen=True, slots=True)
class ScanInfo:
    """What the header of a scan file says. The pixels are not decoded."""

    file_name: str
    width: int
    height: int
    bits: int
    channels: int
    dpi_x: float | None
    dpi_y: float | None


_PILLOW_LIMIT = threading.Lock()


def read_scan_info(path: str | Path) -> ScanInfo:
    """Read size, depth and resolution from an image header.

    Pillow refuses images above 179 megapixels, and a 20 x 8 inch section at
    1200 DPI passes that. Only the header is read here, so the limit is lifted
    for that step.
    """
    from PIL import Image

    path = Path(path)
    try:
        with _PILLOW_LIMIT:
            limit, Image.MAX_IMAGE_PIXELS = Image.MAX_IMAGE_PIXELS, None
            try:
                image = Image.open(path)
            finally:
                Image.MAX_IMAGE_PIXELS = limit
        with image:
            bits = 8
            if image.format == "TIFF":
                bits = max(image.tag_v2.get(258) or (1,))
            elif image.format == "PNG":
                with path.open("rb") as stream:
                    bits = stream.read(25)[24]
            dpi_x, dpi_y = (_clean_dpi(value) for value in (image.info.get("dpi") or (None, None)))
            width, height = image.size
            return ScanInfo(path.name, width, height, bits, len(image.getbands()), dpi_x, dpi_y)
    except (OSError, SyntaxError, ValueError, TypeError) as exc:
        raise SessionError(f"{path.name} is not an image this program can read: {exc}") from exc


def _clean_dpi(value: Any) -> float | None:
    """Tidy a stored resolution, or return None when it cannot be real.

    PNG and BMP store pixels per metre, so 1200 DPI reads back as 1199.998.
    Some programs, OpenCV among them, store 1 when they do not know. No ring
    can be measured below 1 pixel per millimetre, so such values are dropped.
    """
    try:
        dpi = float(value)
    except (TypeError, ValueError, ZeroDivisionError):
        return None
    if not math.isfinite(dpi) or dpi < MM_PER_INCH:
        return None
    nearest = round(dpi)
    return float(nearest) if abs(dpi - nearest) < 0.05 else round(dpi, 3)


def check_scan(
    session_scan: Mapping[str, Any],
    *,
    sha256: str,
    width: int,
    height: int,
    file_name: str = "",
) -> str:
    """Compare the scan a session was made from with the scan that is open.

    Returns ``"verified"`` when the fingerprints agree. Older sessions have no
    fingerprint: they return ``"unverified"`` when nothing contradicts the
    match. Any contradiction raises ``ScanMismatchError``.
    """
    recorded = str(session_scan.get("sha256") or "")
    recorded_name = str(session_scan.get("file_name") or "")
    label = recorded_name or "another scan"
    if recorded:
        if recorded != sha256:
            raise ScanMismatchError(
                f"This session was made from a different scan ({label}). "
                "The file contents do not match, so the ring positions cannot be used here."
            )
        return "verified"
    recorded_size = (session_scan.get("width"), session_scan.get("height"))
    if None not in recorded_size and recorded_size != (width, height):
        raise ScanMismatchError(
            f"This session was made from a scan of {recorded_size[0]} x {recorded_size[1]} pixels ({label}). "
            f"The open scan has {width} x {height} pixels."
        )
    if file_name and recorded_name and recorded_name != file_name:
        raise ScanNameError(
            f"This session was made from {recorded_name}, not from {file_name}. "
            "Older sessions identify their scan only by its file name."
        )
    return "unverified"


# --------------------------------------------------------------------------
# Schema 1 and 2: one path, complete widths


@dataclass
class MeasurementSession:
    """One reviewed path, as written by ``dendro measure``.

    Points and boundaries run from bark to pith. ``ring_boundaries_px`` holds
    indices into the profile sampled along the path. ``ring_boundaries_mm``
    holds the true distances.
    """

    image_path: str
    dpi: int
    image_shape: tuple[int, int]
    path_points: list[tuple[int, int]] = field(default_factory=list)
    ring_boundaries_px: list[int] = field(default_factory=list)
    ring_widths_mm_bark_to_pith: list[float] = field(default_factory=list)
    exported_widths_mm_oldest_to_newest: list[float] = field(default_factory=list)
    measured_orientation: str = "bark_to_pith"
    export_orientation: str = "oldest_to_newest"
    warnings: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    is_finalized: bool = False
    schema_version: int = SINGLE_PATH_SCHEMA_VERSION
    ring_boundaries_mm: list[float] = field(default_factory=list)
    image_sha256: str = ""
    metadata_dpi: float | None = None
    software: str = SOFTWARE
    saved_at: str = ""

    def to_dict(self) -> dict:
        payload = asdict(self)
        payload["image_shape"] = list(self.image_shape)
        return payload

    def save(self, output_path: str | Path) -> None:
        self.saved_at = utc_now()
        atomic_write_json(output_path, self.to_dict())

    @property
    def scan(self) -> dict[str, Any]:
        """The recorded scan identity, in the form ``check_scan`` takes."""
        height, width = self.image_shape if len(self.image_shape) == 2 else (None, None)
        return {
            "sha256": self.image_sha256,
            "file_name": _base_name(self.image_path),
            "width": width,
            "height": height,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> MeasurementSession:
        """Read a version 1 or 2 session, including an unfinished draft."""
        version = _schema_version(payload)
        if version not in (1, 2):
            raise SessionError(
                f"This session uses schema version {version}. Open it with `dendro workbench`."
            )
        dpi = _number(payload.get("dpi"), "dpi", low=1, high=100_000)
        shape = _sequence(payload.get("image_shape") or [], "image_shape", 3)[:2]
        raw_points = _sequence(payload.get("path_points") or [], "path_points", MAX_POINTS)
        points = [(round(x), round(y)) for x, y in (_point(item, "path_points") for item in raw_points)]
        boundaries = [
            _integer(value, "ring_boundaries_px", low=0)
            for value in _sequence(payload.get("ring_boundaries_px") or [], "ring_boundaries_px", MAX_BOUNDARIES)
        ]
        if any(later <= earlier for earlier, later in zip(boundaries, boundaries[1:])):
            raise SessionError("ring_boundaries_px must increase")
        known = {item.name for item in fields(cls)}
        values = {key: value for key, value in payload.items() if key in known}
        values.update(
            image_path=str(payload.get("image_path") or ""),
            dpi=int(dpi) if float(dpi).is_integer() else dpi,
            image_shape=tuple(_integer(value, "image_shape", low=1) for value in shape),
            path_points=points,
            ring_boundaries_px=boundaries,
            schema_version=version,
            warnings=[str(value) for value in payload.get("warnings") or []],
            notes=[str(value) for value in payload.get("notes") or []],
            image_sha256=str(payload.get("image_sha256") or ""),
        )
        return cls(**values)


# --------------------------------------------------------------------------
# Schema 3: several paths, gaps, absent rings and the edge condition


def new_session(
    *,
    sample_id: str,
    name: str,
    scan: Mapping[str, Any],
    metadata_dpi: float | None = None,
) -> dict[str, Any]:
    """Start an empty session for one scan."""
    now = utc_now()
    return validate_session(
        {
            "format": SESSION_FORMAT,
            "schema_version": SCHEMA_VERSION,
            "software": SOFTWARE,
            "created_at": now,
            "saved_at": now,
            "revision": 0,
            "sample": {"id": sample_id, "name": name},
            "scan": {**scan, "binding": "verified"},
            "scale": {
                "dpi": metadata_dpi,
                "source": "metadata" if metadata_dpi else "unknown",
                "confirmed": False,
                "metadata_dpi": metadata_dpi,
            },
            "paths": [],
            "log": [{"at": now, "action": "Started the session"}],
        }
    )


def new_path(path_id: str, name: str, points: Sequence[Sequence[float]]) -> dict[str, Any]:
    return {"id": path_id, "name": name, "points": [list(point) for point in points]}


def validate_session(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Check a version 3 session and return a clean copy.

    Every accepted session can be measured, exported and drawn, so callers do
    not need to check positions again.
    """
    if not isinstance(payload, Mapping):
        raise SessionError("A session must be a JSON object")
    if payload.get("format") != SESSION_FORMAT:
        raise SessionError("This file is not a Dendro session")
    version = _schema_version(payload)
    if version > SCHEMA_VERSION:
        raise NewerSessionError(
            f"This session uses schema version {version}. This program reads up to version "
            f"{SCHEMA_VERSION}. Use a newer version of Dendro."
        )
    if version != SCHEMA_VERSION:
        raise SessionError(f"Expected schema version {SCHEMA_VERSION}, not {version}")

    sample = _mapping(payload.get("sample"), "sample")
    scan = _clean_scan(_mapping(payload.get("scan"), "scan"))
    paths = [
        _clean_path(_mapping(item, f"paths[{index}]"), index, scan)
        for index, item in enumerate(_sequence(payload.get("paths") or [], "paths", MAX_PATHS))
    ]
    for key in ("id", "name"):
        values = [path[key] for path in paths]
        if len(set(values)) != len(values):
            raise SessionError(f"Two paths have the same {key}")
    log = _sequence(payload.get("log") or [], "log", 50_000)[-MAX_LOG_ENTRIES:]
    return {
        "format": SESSION_FORMAT,
        "schema_version": SCHEMA_VERSION,
        "software": _text(payload.get("software") or SOFTWARE, "software", 100),
        "created_at": _text(payload.get("created_at") or "", "created_at", 40),
        "saved_at": _text(payload.get("saved_at") or "", "saved_at", 40),
        "revision": _integer(payload.get("revision", 0), "revision", low=0),
        "sample": {
            "id": identifier(sample.get("id"), "sample.id"),
            "name": _text(sample.get("name") or sample.get("id"), "sample.name", 120),
            "wood": _text(sample.get("wood") or "", "sample.wood", 60),
            "notes": _text(sample.get("notes") or "", "sample.notes", 10_000),
        },
        "scan": scan,
        "scale": _clean_scale(_mapping(payload.get("scale") or {}, "scale")),
        "paths": paths,
        "log": [
            {
                "at": _text(_mapping(item, "log").get("at") or "", "log.at", 40),
                "action": _text(_mapping(item, "log").get("action") or "", "log.action", 300),
            }
            for item in log
        ],
    }


def _clean_scan(scan: Mapping[str, Any]) -> dict[str, Any]:
    sha256 = scan.get("sha256") or None
    if sha256 is not None and not (isinstance(sha256, str) and _SHA256.fullmatch(sha256)):
        raise SessionError("scan.sha256 is not a SHA-256 fingerprint")
    binding = _choice(scan.get("binding", "unverified"), "scan.binding", SCAN_BINDINGS)
    if sha256 is None and binding != "unverified":
        raise SessionError("A scan without a fingerprint cannot be verified")
    return {
        "file_name": _base_name(_text(scan.get("file_name") or "", "scan.file_name", 400)),
        "sha256": sha256,
        "binding": binding,
        "width": _integer(scan.get("width"), "scan.width", low=1, high=10_000_000),
        "height": _integer(scan.get("height"), "scan.height", low=1, high=10_000_000),
        "bits": _integer(scan.get("bits") or 8, "scan.bits", low=1, high=64),
        "channels": _integer(scan.get("channels") or 1, "scan.channels", low=1, high=16),
    }


def _clean_scale(scale: Mapping[str, Any]) -> dict[str, Any]:
    dpi = _optional(scale.get("dpi"), "scale.dpi", low=1, high=100_000)
    confirmed = _flag(scale.get("confirmed", False), "scale.confirmed")
    if confirmed and dpi is None:
        raise SessionError("The scale cannot be confirmed without a value")
    calibration = scale.get("calibration")
    if calibration is not None:
        calibration = _mapping(calibration, "scale.calibration")
        points = _sequence(calibration.get("points"), "scale.calibration.points", 2)
        if len(points) != 2:
            raise SessionError("A calibration needs two points")
        calibration = {
            "points": [list(_point(point, "scale.calibration.points")) for point in points],
            "distance_mm": _number(
                calibration.get("distance_mm"), "scale.calibration.distance_mm", low=0.001, high=100_000
            ),
        }
    return {
        "dpi": dpi,
        "source": _choice(scale.get("source", "unknown"), "scale.source", SCALE_SOURCES),
        "confirmed": confirmed,
        "metadata_dpi": _optional(scale.get("metadata_dpi"), "scale.metadata_dpi", low=0.001, high=1_000_000),
        "calibration": calibration,
    }


def _clean_path(path: Mapping[str, Any], index: int, scan: Mapping[str, Any]) -> dict[str, Any]:
    where = f"paths[{index}]"
    raw_points = _sequence(path.get("points"), f"{where}.points", MAX_POINTS)
    points = [list(_point(item, f"{where}.points")) for item in raw_points]
    for x, y in points:
        if not (0 <= x <= scan["width"] - 1 and 0 <= y <= scan["height"] - 1):
            raise SessionError(f"{where} has a point outside the scan")
    length = path_length_px(points)
    if length < MIN_PATH_LENGTH_PX:
        raise SessionError(f"{where} is too short to measure")
    limit = length + 1e-6

    boundaries = []
    for item in _sequence(path.get("boundaries") or [], f"{where}.boundaries", MAX_BOUNDARIES):
        item = _mapping(item, f"{where}.boundaries")
        boundaries.append(
            {
                "position_px": _number(item.get("position_px"), f"{where}.boundaries.position_px", low=0, high=limit),
                "source": _choice(item.get("source", "manual"), f"{where}.boundaries.source", BOUNDARY_SOURCES),
                "confidence": _optional(item.get("confidence"), f"{where}.boundaries.confidence", low=0, high=1),
                "uncertain": _flag(item.get("uncertain", False), f"{where}.boundaries.uncertain"),
                "checked": _flag(item.get("checked", False), f"{where}.boundaries.checked"),
                "absent": _integer(item.get("absent", 0), f"{where}.boundaries.absent", low=0, high=20),
            }
        )
    positions = [boundary["position_px"] for boundary in boundaries]
    if any(later <= earlier for earlier, later in zip(positions, positions[1:])):
        raise SessionError(f"{where} has boundaries out of order or on top of each other")

    gaps = []
    for item in _sequence(path.get("gaps") or [], f"{where}.gaps", MAX_GAPS):
        item = _mapping(item, f"{where}.gaps")
        rings = item.get("rings")
        gaps.append(
            {
                "start_px": _number(item.get("start_px"), f"{where}.gaps.start_px", low=0, high=limit),
                "end_px": _number(item.get("end_px"), f"{where}.gaps.end_px", low=0, high=limit),
                "rings": None if rings is None else _integer(rings, f"{where}.gaps.rings", low=1, high=1_000),
            }
        )
    previous_end = -1.0
    for gap in gaps:
        if gap["end_px"] <= gap["start_px"] or gap["start_px"] < previous_end:
            raise SessionError(f"{where} has gaps that are empty, overlap or are out of order")
        if any(gap["start_px"] < position < gap["end_px"] for position in positions):
            raise SessionError(f"{where} has a ring boundary inside a gap")
        previous_end = gap["end_px"]

    edge = _mapping(path.get("edge") or {}, f"{where}.edge")
    unmeasured = edge.get("unmeasured_outer_rings", 0)
    detection = path.get("detection")
    return {
        "id": identifier(path.get("id"), f"{where}.id"),
        "name": _text(path.get("name") or path.get("id"), f"{where}.name", 40),
        "points": points,
        "direction_confirmed": _flag(path.get("direction_confirmed", False), f"{where}.direction_confirmed"),
        "reviewed": _flag(path.get("reviewed", False), f"{where}.reviewed"),
        "last_rings_checked": _flag(path.get("last_rings_checked", False), f"{where}.last_rings_checked"),
        "boundaries": boundaries,
        "gaps": gaps,
        "sapwood_px": _optional(path.get("sapwood_px"), f"{where}.sapwood_px", low=0, high=limit),
        "edge": {
            "pith": _choice(edge.get("pith", "unknown"), f"{where}.edge.pith", YES_NO_UNKNOWN),
            "outer_edge": _choice(edge.get("outer_edge", "unknown"), f"{where}.edge.outer_edge", OUTER_EDGES),
            "last_ring_complete": _choice(
                edge.get("last_ring_complete", "unknown"), f"{where}.edge.last_ring_complete", YES_NO_UNKNOWN
            ),
            "unmeasured_outer_rings": (
                None
                if unmeasured is None
                else _integer(unmeasured, f"{where}.edge.unmeasured_outer_rings", low=0, high=1_000)
            ),
        },
        "detection": _clean_detection(detection, where, limit) if detection is not None else None,
    }


def _clean_detection(detection: Any, where: str, limit: float) -> dict[str, Any]:
    """What the ring detector said. ``swapped``: the ends of the path were exchanged after the search."""
    where = f"{where}.detection"
    detection = _mapping(detection, where)
    agrees = detection.get("direction_agrees")
    missed = []
    for item in _sequence(detection.get("missed") or [], f"{where}.missed", MAX_BOUNDARIES):
        item = _mapping(item, f"{where}.missed")
        missed.append(
            {
                "start_px": _number(item.get("start_px"), f"{where}.missed.start_px", low=0, high=limit),
                "end_px": _number(item.get("end_px"), f"{where}.missed.end_px", low=0, high=limit),
                "probability": _number(item.get("probability"), f"{where}.missed.probability", low=0, high=1),
            }
        )
    return {
        "sensitivity": _number(detection.get("sensitivity"), f"{where}.sensitivity", low=0, high=1),
        "min_ring_width_mm": _number(detection.get("min_ring_width_mm"), f"{where}.min_ring_width_mm", low=0),
        "max_ring_width_mm": _number(detection.get("max_ring_width_mm"), f"{where}.max_ring_width_mm", low=0),
        "found": _integer(detection.get("found", 0), f"{where}.found", low=0),
        "weak_below": _number(detection.get("weak_below", 0.5), f"{where}.weak_below", low=0, high=1),
        "missed": missed,
        "expected_errors": _optional(detection.get("expected_errors"), f"{where}.expected_errors", low=0),
        "direction_agrees": None if agrees is None else _flag(agrees, f"{where}.direction_agrees"),
        "swapped": _flag(detection.get("swapped", False), f"{where}.swapped"),
        "warnings": [
            _text(item, f"{where}.warnings", 1_000)
            for item in _sequence(detection.get("warnings") or [], f"{where}.warnings", 20)
        ],
        "at": _text(detection.get("at") or "", f"{where}.at", 40),
        "software": _text(detection.get("software") or SOFTWARE, f"{where}.software", 100),
    }


# --------------------------------------------------------------------------
# Older versions


def upgrade_session(payload: Mapping[str, Any], *, sample_id: str = "sample", name: str = "") -> dict[str, Any]:
    """Return a version 3 session made from any supported version.

    Widths do not change. Version 1 stored profile indices and treated them as
    pixel distances, so this keeps that meaning.
    """
    if not isinstance(payload, Mapping):
        raise SessionError("A session must be a JSON object")
    if not {"format", "schema_version", "path_points"} & payload.keys():
        raise SessionError("This file does not hold a Dendro session")
    if _schema_version(payload) >= SCHEMA_VERSION:
        return validate_session(payload)
    old = MeasurementSession.from_dict(payload)
    if len(old.image_shape) != 2:
        raise SessionError("This session does not record the size of its scan")
    height, width = old.image_shape
    now = utc_now()
    paths = []
    if len(old.path_points) >= 2:
        points = [list(point) for point in reversed(old.path_points)]
        length = path_length_px(points)
        distances = _old_distances_px(old, length)
        paths.append(
            {
                **new_path("a", "A", points),
                "direction_confirmed": True,
                "reviewed": old.is_finalized,
                "boundaries": [
                    {
                        "position_px": min(max(length - distance, 0.0), length),
                        "source": "imported",
                        "checked": old.is_finalized,
                    }
                    for distance in reversed(distances)
                ],
            }
        )
    return validate_session(
        {
            "format": SESSION_FORMAT,
            "schema_version": SCHEMA_VERSION,
            "software": SOFTWARE,
            "created_at": now,
            "saved_at": now,
            "revision": 0,
            "sample": {
                "id": sample_id,
                "name": name or Path(_base_name(old.image_path)).stem or sample_id,
                "notes": "\n".join(old.notes),
            },
            "scan": {
                **old.scan,
                "sha256": old.image_sha256 or None,
                "binding": "verified" if old.image_sha256 else "unverified",
            },
            "scale": {
                "dpi": old.dpi,
                "source": "imported",
                "confirmed": False,
                "metadata_dpi": old.metadata_dpi,
            },
            "paths": paths,
            "log": [{"at": now, "action": f"Imported a version {old.schema_version} session"}],
        }
    )


def _old_distances_px(old: MeasurementSession, length: float) -> list[float]:
    """Distances from the bark end in pixels, as each older version meant them."""
    if old.schema_version == 2 and old.ring_boundaries_mm:
        distances = [
            _number(value, "ring_boundaries_mm", low=0) * old.dpi / MM_PER_INCH for value in old.ring_boundaries_mm
        ]
    elif old.schema_version == 2:
        spacing = length / math.ceil(length)
        distances = [index * spacing for index in old.ring_boundaries_px]
    else:
        distances = [float(index) for index in old.ring_boundaries_px]
    if any(later <= earlier for earlier, later in zip(distances, distances[1:])):
        raise SessionError("The ring boundaries in this session do not increase")
    if distances and distances[-1] > length + 1.5:
        raise SessionError("This session has ring boundaries beyond the end of its path")
    return distances


# --------------------------------------------------------------------------
# From positions to rings


@dataclass(frozen=True, slots=True)
class Ring:
    """One annual ring. Ring 1 is the innermost ring of its part."""

    number: int
    kind: str  # "measured", "missing" (inside a gap) or "absent" (no growth on this path)
    width_mm: float
    inner_px: float
    outer_px: float
    uncertain: bool


def path_length_px(points: Sequence[Sequence[float]]) -> float:
    return math.fsum(math.dist(first, second) for first, second in zip(points, points[1:]))


def point_on_path(points: Sequence[Sequence[float]], distance_px: float) -> tuple[float, float]:
    """The place on the scan at this distance from the first point."""
    for (x, y), end in zip(points, points[1:]):
        length = math.dist((x, y), end)
        if distance_px < length:
            share = distance_px / length
            return x + share * (end[0] - x), y + share * (end[1] - y)
        distance_px -= length
    return points[-1][0], points[-1][1]


def rings_along_path(path: Mapping[str, Any], mm_per_px: float) -> list[list[Ring]]:
    """Turn boundaries, gaps and absent marks into rings, innermost first.

    A gap never becomes a wide ring. When the user knows how many rings a gap
    touches, each of them is a missing width. When the number is unknown, the
    series ends there and a new part starts, because the years no longer join.
    """
    boundaries = path["boundaries"]
    gaps = path["gaps"]
    parts: list[list[Ring]] = [[]]
    joined = False  # True when the ring just inside this boundary is part of the open series.
    for inner, outer in zip(boundaries, boundaries[1:]):
        start, end = inner["position_px"], outer["position_px"]
        touching = [gap for gap in gaps if gap["start_px"] < end and gap["end_px"] > start]
        if any(gap["rings"] is None for gap in touching):
            parts.append([])
            joined = False
            continue
        rings = parts[-1]
        uncertain = inner["uncertain"] or outer["uncertain"]
        if joined:
            for _ in range(inner["absent"]):
                rings.append(Ring(len(rings) + 1, "absent", 0.0, start, start, inner["uncertain"]))
        if touching:
            for _ in range(1 + sum(gap["rings"] - 1 for gap in touching)):
                rings.append(Ring(len(rings) + 1, "missing", math.nan, start, end, uncertain))
        else:
            rings.append(Ring(len(rings) + 1, "measured", (end - start) * mm_per_px, start, end, uncertain))
        joined = True
    return [part for part in parts if part]


def ring_widths(rings: Sequence[Ring]) -> np.ndarray:
    """Widths oldest to newest: NaN for a missing ring, 0 for an absent ring."""
    return np.asarray([ring.width_mm for ring in rings], dtype=np.float64)


# --------------------------------------------------------------------------
# Field checks


def identifier(value: Any, label: str) -> str:
    """Accept only names that are safe to use as one part of a file name."""
    if not isinstance(value, str) or not _IDENTIFIER.fullmatch(value):
        raise SessionError(f"{label} must use lowercase letters, digits and hyphens")
    return value


def _base_name(value: str) -> str:
    return re.split(r"[\\/]", value)[-1]


def _schema_version(payload: Mapping[str, Any]) -> int:
    version = payload.get("schema_version", 1)
    if isinstance(version, bool) or not isinstance(version, int) or version < 1:
        raise SessionError(f"This session has an invalid schema version: {version!r}")
    return version


def _mapping(value: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise SessionError(f"{label} must be an object")
    return value


def _sequence(value: Any, label: str, limit: int) -> list[Any]:
    if not isinstance(value, (list, tuple)):
        raise SessionError(f"{label} must be a list")
    if len(value) > limit:
        raise SessionError(f"{label} has {len(value)} entries. The limit is {limit}")
    return list(value)


def _number(value: Any, label: str, *, low: float | None = None, high: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise SessionError(f"{label} must be a number")
    if (low is not None and value < low) or (high is not None and value > high):
        raise SessionError(f"{label} is out of range: {value}")
    return value


def _optional(value: Any, label: str, **limits: float) -> float | None:
    return None if value is None else _number(value, label, **limits)


def _integer(value: Any, label: str, *, low: int | None = None, high: int | None = None) -> int:
    number = _number(value, label, low=low, high=high)
    if number != int(number):
        raise SessionError(f"{label} must be a whole number")
    return int(number)


def _point(value: Any, label: str) -> tuple[float, float]:
    pair = _sequence(value, label, 2)
    if len(pair) != 2:
        raise SessionError(f"{label} needs an x and a y for each point")
    return _number(pair[0], label), _number(pair[1], label)


def _choice(value: Any, label: str, choices: Sequence[str]) -> str:
    if value not in choices:
        raise SessionError(f"{label} must be one of {', '.join(choices)}")
    return value


def _flag(value: Any, label: str) -> bool:
    if not isinstance(value, bool):
        raise SessionError(f"{label} must be true or false")
    return value


def _text(value: Any, label: str, limit: int) -> str:
    if not isinstance(value, str):
        raise SessionError(f"{label} must be text")
    if len(value) > limit:
        raise SessionError(f"{label} is too long. The limit is {limit} characters")
    return value
