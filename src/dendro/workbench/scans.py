"""Scan pixels: tiles for the screen, original values for measurement.

A scan is decoded once. The original gray values stay in memory for the
brightness profile. An 8-bit copy with reduced levels serves the screen, so
contrast on the screen never changes a measurement.

Coordinates: whole numbers are pixel centres, as in the ring detector. Level
``n`` is reduced by ``2**n``. Its pixel ``k`` covers ``k * 2**n - 0.5`` to
``(k + 1) * 2**n - 0.5`` in scan pixels.
"""

from __future__ import annotations

import math
import re
import threading
from collections import OrderedDict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from ..imaging.path_sampler import SamplePath, sample_along_path
from ..imaging.ring_detector import DetectionResult, detect_rings, load_image, to_grayscale
from ..imaging.session import MIN_PATH_LENGTH_PX, file_sha256, path_length_px
from .errors import NotFound, ScanUnavailable, WorkbenchError, sentence

TILE_SIZE = 512
MAX_CACHE_BYTES = 2_500_000_000
OUTSIDE_SCAN = (128, 128, 128)
PROFILE_SCALE = 1000
THUMBNAIL_RATIO = 2.5  # The project page shows pictures of this shape.
# Start values for the detection. The study in docs/imaging-validation.md used this sensitivity and
# this smallest width. The largest width only leads to a warning.
DETECTION = {"sensitivity": 0.5, "min_ring_width_mm": 0.1, "max_ring_width_mm": 10.0}
CHECK_RISK = 0.05  # A place with at least this probability of an error is shown to the user.
# The pages say these two things in their own words.
SAID_BY_THE_PAGES = (
    "Places that need a review",
    "The rings suggest that the path runs",
    "Rings wider than the expected maximum",
)


class OpenScan:
    """One decoded scan."""

    def __init__(self, raw: np.ndarray):
        if raw.ndim == 3 and raw.shape[2] == 4:
            raw = cv2.cvtColor(raw, cv2.COLOR_BGRA2BGR)
        self.gray = to_grayscale(raw)
        self.height, self.width = self.gray.shape
        self.low, self.high = _display_range(self.gray)
        self.levels = [_to_8_bit(raw, self.low, self.high)]
        while max(self.levels[-1].shape[:2]) > TILE_SIZE:
            self.levels.append(_half(self.levels[-1]))

    @property
    def bytes_used(self) -> int:
        return self.gray.nbytes + sum(level.nbytes for level in self.levels if level is not self.gray)

    def tile(self, level: int, column: int, row: int) -> bytes:
        image = self._level(level)
        top, left = row * TILE_SIZE, column * TILE_SIZE
        if row < 0 or column < 0 or top >= image.shape[0] or left >= image.shape[1]:
            raise NotFound("There is no such tile")
        return _png(image[top : top + TILE_SIZE, left : left + TILE_SIZE])

    def strip_tile(self, points: Sequence[Sequence[float]], level: int, column: int, row: int) -> bytes:
        """A tile of the straightened path: pith end on the left, path in the middle of row 0."""
        image = self._level(level)
        step = 2**level
        self._check_path(points)
        length = path_length_px(points)
        width = min(TILE_SIZE, math.ceil((length + 1) / step) - column * TILE_SIZE)
        if column < 0 or width <= 0 or abs(row) > 64:
            raise NotFound("There is no such tile")

        along = (np.arange(width) + column * TILE_SIZE + 0.5) * step - 0.5
        across = (np.arange(TILE_SIZE) + row * TILE_SIZE - TILE_SIZE // 2 + 0.5) * step - 0.5
        corners = np.asarray(points, dtype=np.float64)
        corners = corners[np.concatenate(([True], np.any(np.diff(corners, axis=0) != 0, axis=1)))]
        steps = np.diff(corners, axis=0)
        lengths = np.hypot(steps[:, 0], steps[:, 1])
        starts = np.concatenate(([0.0], np.cumsum(lengths)[:-1]))
        segment = np.clip(np.searchsorted(starts, along, side="right") - 1, 0, len(steps) - 1)
        direction = (steps / lengths[:, None])[segment]
        centre = corners[segment] + direction * (along - starts[segment])[:, None]
        x = centre[:, 0] - direction[:, 1] * across[:, None]
        y = centre[:, 1] + direction[:, 0] * across[:, None]
        x = (x + 0.5) / step - 0.5
        y = (y + 0.5) / step - 0.5

        left, top = max(0, math.floor(x.min()) - 1), max(0, math.floor(y.min()) - 1)
        part = image[top : max(0, math.ceil(y.max()) + 2), left : max(0, math.ceil(x.max()) + 2)]
        if not part.size:
            return _png(np.full((TILE_SIZE, width), OUTSIDE_SCAN[0], dtype=np.uint8))
        return _png(
            cv2.remap(
                part,
                (x - left).astype(np.float32),
                (y - top).astype(np.float32),
                cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=OUTSIDE_SCAN,
            )
        )

    def profile(self, points: Sequence[Sequence[float]]) -> list[int]:
        """Original brightness along the path, pith end first, on a scale of 0 to 1000."""
        self._check_path(points)
        sample = sample_along_path(self.gray, SamplePath.from_points([tuple(point) for point in points]))
        scaled = (sample.intensities - self.low) * (PROFILE_SCALE / (self.high - self.low))
        return np.rint(np.clip(np.nan_to_num(scaled), 0, PROFILE_SCALE)).astype(int).tolist()

    def preview(self, longest_side: int) -> np.ndarray:
        level = next(
            (item for item in reversed(self.levels) if max(item.shape[:2]) >= longest_side), self.levels[0]
        )
        return _scaled(level, longest_side)

    def thumbnail(self, longest_side: int) -> np.ndarray:
        """A small picture to recognize the wood by. Of a long core it shows a piece from the middle."""

        def middle(size: int, other: int) -> slice:
            kept = min(size, round(THUMBNAIL_RATIO * other))
            return slice((size - kept) // 2, (size - kept) // 2 + kept)

        pieces = [
            item[middle(item.shape[0], item.shape[1]), middle(item.shape[1], item.shape[0])]
            for item in reversed(self.levels)
        ]
        piece = next((item for item in pieces if max(item.shape[:2]) >= longest_side), pieces[-1])
        return _scaled(piece, longest_side)

    def _level(self, level: int) -> np.ndarray:
        if not 0 <= level < len(self.levels):
            raise NotFound("There is no such zoom level")
        return self.levels[level]

    def _check_path(self, points: Sequence[Sequence[float]]) -> None:
        if any(not (0 <= x <= self.width - 1 and 0 <= y <= self.height - 1) for x, y in points):
            raise WorkbenchError("The path has a point outside the scan.")
        if path_length_px(points) < MIN_PATH_LENGTH_PX:
            raise WorkbenchError("The path is too short to measure.")


def find_rings(
    path: Path,
    points: Sequence[Sequence[float]],
    *,
    dpi: float,
    sensitivity: float,
    min_ring_width_mm: float,
    max_ring_width_mm: float,
) -> dict[str, Any]:
    """Run the shared ring detector and return positions measured from the pith end.

    ``weak_below`` is the confidence under which a mark needs a look. ``missed`` holds the
    stretches in which the detector may have missed an edge. ``expected_errors`` is the number of
    false and missed marks that it expects on the whole path. ``direction_agrees`` is False when
    the rings look as if the pith end and the bark end are swapped.
    """
    try:
        result = detect_rings(
            path,
            [(round(x), round(y)) for x, y in reversed(points)],  # The detector wants the bark end first.
            dpi=int(dpi) if float(dpi).is_integer() else dpi,
            min_ring_width_mm=min_ring_width_mm,
            max_ring_width_mm=max_ring_width_mm,
            sensitivity=sensitivity,
        )
    except ValueError as exc:
        raise WorkbenchError(f"Ring detection could not run: {sentence(exc)}") from exc
    length = path_length_px(points)

    def place(share: float) -> float:
        return min(max(length * (1.0 - float(share)), 0.0), length)

    boundaries = [
        {
            "position_px": place(boundary.position),
            "confidence": round(min(max(float(boundary.confidence), 0.0), 1.0), 3),
        }
        for boundary in reversed(result.boundaries)
    ]
    missed = [
        {
            "start_px": place(item.end_mm / result.path_length_mm),
            "end_px": place(item.start_mm / result.path_length_mm),
            "probability": round(min(float(item.risk), 1.0), 3),
        }
        for item in result.review_list(CHECK_RISK)
        if item.kind == "interval" and item.end_mm > item.start_mm
    ]
    return {
        "boundaries": boundaries,
        "weak_below": 1.0 - CHECK_RISK,
        "missed": sorted(missed, key=lambda item: item["start_px"]),
        "expected_errors": round(float(result.expected_errors), 1),
        "direction_agrees": result.direction_agrees,
        "warnings": _warnings(result),
    }


def _warnings(result: DetectionResult) -> list[str]:
    """The detector's warnings in words for the user."""
    warnings = []
    for text in map(str, result.warnings):
        # The step Scale compares the DPI value with the one in the file.
        if text.startswith(SAID_BY_THE_PAGES) or (result.dpi_check and text == result.dpi_check.message):
            continue
        if few := re.match(r"Only (\d+) rings detected", text):
            warnings.append(
                f"The program found only {few[1]} rings on this path. If you see more, search again with a higher "
                "sensitivity, or mark them by hand."
                if int(few[1]) > 1
                else "The program found no rings on this path. Does the path lie on the wood?"
            )
            continue
        if slanted := re.search(r"crosses the rings at an angle.* (\d+) % too wide", text):
            warnings.append(
                f"The path crosses the rings at an angle, so the widths are about {slanted[1]}% too large. "
                "Draw it at right angles to the rings to get exact widths. On a narrow core this is not possible. "
                "The same angle along the whole path does no harm to the date."
            )
            continue
        # Leave out sentences that name a function or a field.
        sentences = [item for item in re.split(r"(?<=[.!?]) ", text) if not re.search(r"\w_\w|\(\)", item)]
        if sentences:
            warnings.append(re.sub(r"(?<=\d) %", "%", " ".join(sentences)))
    return warnings


class ScanCache:
    """Keeps recently used scans decoded, up to a memory limit."""

    def __init__(self, limit: int = MAX_CACHE_BYTES):
        self._limit = limit
        self._lock = threading.Lock()
        self._opening = threading.Lock()  # One at a time, because decoding a large scan needs much memory.
        self._scans: OrderedDict[str, tuple[tuple[int, int], OpenScan]] = OrderedDict()

    def open(self, path: Path, sha256: str) -> OpenScan:
        """Decode a scan after checking that the file is still the one that was measured."""
        stamp = file_stamp(path)
        if scan := self._held(sha256, stamp):
            return scan
        with self._opening:
            if scan := self._held(sha256, stamp):
                return scan
            try:
                fingerprint = file_sha256(path)
            except OSError as exc:
                raise ScanUnavailable(f"The scan {path} cannot be read: {exc.strerror or exc}.") from exc
            if fingerprint != sha256:
                raise ScanUnavailable(
                    f"{path.name} is not the scan that was measured. The file contents have changed. "
                    "Put the original file back, or start a new sample with this scan."
                )
            try:
                scan = OpenScan(load_image(path))
            except (ValueError, cv2.error) as exc:
                raise ScanUnavailable(f"The scan {path.name} cannot be opened: {exc}") from exc
            with self._lock:
                self._scans[sha256] = (stamp, scan)
                self._scans.move_to_end(sha256)
                while len(self._scans) > 1 and self._bytes_used() > self._limit:
                    self._scans.popitem(last=False)
            return scan

    def _held(self, sha256: str, stamp: tuple[int, int]) -> OpenScan | None:
        with self._lock:
            held = self._scans.get(sha256)
            if held is None or held[0] != stamp:
                return None
            self._scans.move_to_end(sha256)
            return held[1]

    def _bytes_used(self) -> int:
        return sum(scan.bytes_used for _, scan in self._scans.values())


def file_stamp(path: Path) -> tuple[int, int]:
    """Size and time of a file. A change means that the contents must be checked again."""
    try:
        status = path.stat()
    except OSError as exc:
        raise ScanUnavailable(
            f"The scan is not at {path}. Connect the drive or move the file back, "
            "or tell the workbench where the scan is now."
        ) from exc
    return status.st_size, status.st_mtime_ns


def _display_range(gray: np.ndarray) -> tuple[float, float]:
    """The brightness range that fills the screen, without a few hot or dead pixels."""
    if gray.dtype == np.uint8:
        return 0.0, 255.0
    stride = max(1, math.isqrt(gray.size // 4_000_000))
    low, high = (float(value) for value in np.nanpercentile(gray[::stride, ::stride], (0.5, 99.5)))
    return low, high if high > low else low + 1.0


def _to_8_bit(image: np.ndarray, low: float, high: float) -> np.ndarray:
    if image.dtype == np.uint8:
        return image
    scale = 255.0 / (high - low)
    if image.dtype == np.uint16:
        # Two fast steps without a float copy. The subtraction stops at zero.
        floor = (low,) * (1 if image.ndim == 2 else image.shape[2])
        return cv2.convertScaleAbs(cv2.subtract(image, np.array(floor)), alpha=scale)
    scaled = (image.astype(np.float32) - low) * scale
    return np.nan_to_num(np.clip(scaled, 0, 255)).astype(np.uint8)


def _half(image: np.ndarray) -> np.ndarray:
    """Reduce by exactly 2, so that every level lines up with the scan."""
    height, width = image.shape[:2]
    if height % 2 or width % 2:
        image = cv2.copyMakeBorder(image, 0, height % 2, 0, width % 2, cv2.BORDER_REPLICATE)
    return cv2.resize(image, (image.shape[1] // 2, image.shape[0] // 2), interpolation=cv2.INTER_AREA)


def _scaled(image: np.ndarray, longest_side: int) -> np.ndarray:
    scale = min(1.0, longest_side / max(image.shape[:2]))
    size = (max(1, round(image.shape[1] * scale)), max(1, round(image.shape[0] * scale)))
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA)


def _png(image: np.ndarray) -> bytes:
    return cv2.imencode(".png", image, (cv2.IMWRITE_PNG_COMPRESSION, 1))[1].tobytes()


def jpeg(image: np.ndarray, quality: int = 85) -> bytes:
    return cv2.imencode(".jpg", image, (cv2.IMWRITE_JPEG_QUALITY, quality))[1].tobytes()
