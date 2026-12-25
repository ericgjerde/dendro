"""
Ring boundary detection from scanned wood cross-sections.

``detect_rings`` reads a scan, ``detect_rings_in_array`` takes an image that is
already in memory. Both measure along a path from the bark to the pith:

1. Take a band of parallel lanes on both sides of the path and straighten it. The band covers
   1 mm on each side from 300 DPI on, and more on coarser images.
2. Normalise the brightness locally. A crack, a pen mark or a glue line then cannot
   outweigh the rings on the rest of the path.
3. Estimate the tilt of the rings against the path and shift the lanes, so that a
   tilted boundary lines up in all of them.
4. Rate every position with a small network that was trained on annotated wood
   (``ring_network``). It looks for the change from the bright earlywood of one ring to
   the dark latewood of the ring inside it, so the direction of the path matters.
5. Accept the positions with enough probability. State for each boundary how probable it
   is, and for each ring how probable it is that another boundary was missed there.

``docs/imaging-validation.md`` gives the measured accuracy for each kind of wood.

For best results:
- Scan at 1200+ DPI (2400+ for narrow rings)
- Sand the surface to 400+ grit
- Ensure even lighting and no reflections
- Draw the path from the bark to the pith, at right angles to the rings
- Start it at the outer edge of the wood, because marks in the bark count as rings.
  The outermost ring is then ``intervals[0]``; it is not in ``ring_widths``
- End it where the rings begin to run along the path. That happens when a core passes
  beside the pith, and there the wood rays cross the path and look like rings
"""

from __future__ import annotations

import struct
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from .path_sampler import (
    SamplePath,
    _directional_gradient,
    _pick_peaks,
    _sample_profile,
    _smooth_profile,
    sample_along_path,
)
from .scan_checks import DpiCheck, check_contrast, check_dpi, read_dpi

if TYPE_CHECKING:
    from .ring_network import RingModel

try:
    import cv2
except ImportError:
    cv2 = None


@dataclass
class RingBoundary:
    """A detected ring boundary position."""

    position: float  # Position along the measurement path (0-1 normalized)
    pixel_position: int  # Index of the nearest sample of the intensity profile
    confidence: float  # Probability that this is a ring boundary (0-1)
    width_before: float | None = None  # Raw width of the ring between the previous boundary and this one (mm)


@dataclass
class RingInterval:
    """The wood between two neighbouring boundaries, or between a path end and the nearest boundary."""

    start_mm: float  # Distance along the path from the bark end
    end_mm: float
    width_mm: float  # Raw width along the path
    width_perpendicular_mm: float  # Width at right angles to the rings
    tilt_degrees: float  # Mean angle between the path and the shortest way across the ring
    missed_probability: float  # Probability that at least one more boundary lies in here (0-1)
    expected_missed: float = 0.0  # Expected number of missed boundaries in here. It can exceed 1.
    complete: bool = True  # False for the two pieces at the path ends, which are not measured rings


@dataclass
class ReviewItem:
    """One place that a person should check."""

    kind: str  # "boundary" (possibly false) or "interval" (possibly a missed ring)
    index: int  # Index into DetectionResult.boundaries or DetectionResult.intervals
    start_mm: float
    end_mm: float
    risk: float  # Probability that the ring count is wrong here (0-1)
    reason: str


@dataclass
class DetectionResult:
    """Result of ring boundary detection.

    ``ring_widths`` holds raw widths along the path. ``ring_widths_perpendicular``
    holds the same rings corrected for the angle between the path and the rings.
    Both hold the rings between two boundaries. When the path starts at the edge of
    the wood, the outermost ring lies before the first boundary: see ``intervals[0]``.
    """

    boundaries: list[RingBoundary]
    ring_widths: np.ndarray  # Raw ring widths along the path in mm, bark to pith
    profile: np.ndarray  # Intensity profile along path
    gradient: np.ndarray  # Directional gradient of the profile, for display; detection does not use it
    path_length_mm: float  # Total path length in mm
    dpi: int
    warnings: list[str]
    intervals: list[RingInterval] = field(default_factory=list)  # len(boundaries) + 1 pieces, bark to pith
    ring_widths_perpendicular: np.ndarray = field(default_factory=lambda: np.array([]))
    boundary_probability: np.ndarray = field(default_factory=lambda: np.array([]))  # one value per profile sample
    direction_agrees: bool | None = None  # False: the rings suggest a path from pith to bark. None: not clear
    dpi_check: DpiCheck | None = None  # Comparison with the resolution stored in the file

    @property
    def expected_errors(self) -> float:
        """Expected number of false plus missed boundaries along the path."""
        return sum(1.0 - b.confidence for b in self.boundaries) + sum(i.expected_missed for i in self.intervals)

    def review_list(self, min_risk: float = 0.05) -> list[ReviewItem]:
        """Places where the ring count may be wrong, the weakest first."""
        items = []
        for index, boundary in enumerate(self.boundaries):
            place = boundary.position * self.path_length_mm
            items.append(
                ReviewItem("boundary", index, place, place, 1.0 - boundary.confidence, "This boundary may be false")
            )
        for index, interval in enumerate(self.intervals):
            items.append(
                ReviewItem(
                    "interval", index, interval.start_mm, interval.end_mm, interval.missed_probability,
                    "Possible missed ring here",
                )
            )
        return sorted((i for i in items if i.risk >= min_risk), key=lambda i: -i.risk)


def detect_rings(
    image_path: str | Path,
    path_points: list[tuple[int, int]],
    dpi: int = 1200,
    min_ring_width_mm: float = 0.1,
    max_ring_width_mm: float = 10.0,
    sensitivity: float = 0.5,
) -> DetectionResult:
    """
    Detect ring boundaries along a specified measurement path.

    Args:
        image_path: Path to the scanned image (TIFF, PNG, JPG).
        path_points: List of (x, y) points defining the measurement path
                    from bark (outer) to pith (inner). Start at the edge of the
                    wood and end before the rings run along the path.
        dpi: Scanner resolution in dots per inch. The result carries a warning
            when the image file states another resolution.
        min_ring_width_mm: Minimum expected ring width.
        max_ring_width_mm: Maximum expected ring width. A warning names wider rings.
            They stay in the result, because fast-grown trees have them.
        sensitivity: Detection sensitivity (0-1). Higher = more boundaries.
            A boundary is accepted when its probability is at least ``1 - sensitivity``.

    Returns:
        DetectionResult with boundaries, widths, and diagnostics.
    """
    if cv2 is None:
        raise ImportError("OpenCV (cv2) required for image processing. "
                         "Install with: pip install opencv-python")
    _check_options(dpi, min_ring_width_mm, max_ring_width_mm, sensitivity)

    result = detect_rings_in_array(
        load_image(image_path),
        path_points,
        dpi=dpi,
        min_ring_width_mm=min_ring_width_mm,
        max_ring_width_mm=max_ring_width_mm,
        sensitivity=sensitivity,
    )
    result.dpi_check = check_dpi(image_path, dpi)
    if not result.dpi_check.ok:
        result.warnings.insert(0, result.dpi_check.message)
    return result


def _check_options(dpi: float, min_ring_width_mm: float, max_ring_width_mm: float, sensitivity: float) -> None:
    if not np.isfinite(dpi) or dpi <= 0:
        raise ValueError("DPI must be finite and positive")
    if (
        not np.isfinite(min_ring_width_mm)
        or not np.isfinite(max_ring_width_mm)
        or min_ring_width_mm <= 0
        or max_ring_width_mm <= min_ring_width_mm
    ):
        raise ValueError("Ring widths must be positive and max width must exceed min width")
    if not np.isfinite(sensitivity) or not 0 <= sensitivity <= 1:
        raise ValueError("Sensitivity must lie between 0 and 1")


def detect_rings_in_array(
    image: np.ndarray,
    path_points: Sequence[Sequence[float]],
    dpi: float = 1200,
    min_ring_width_mm: float = 0.1,
    max_ring_width_mm: float = 10.0,
    sensitivity: float = 0.5,
    *,
    model: RingModel | None = None,
) -> DetectionResult:
    """
    Detect ring boundaries in an image that is already in memory.

    ``image`` is a grayscale or an OpenCV BGR/BGRA array at its original bit
    depth. Only the pixels near the path are converted and analysed. ``model``
    replaces the networks that ship with Dendro. The other arguments and the
    result are those of ``detect_rings``.
    """
    if cv2 is None:
        raise ImportError("OpenCV (cv2) required for image processing. "
                         "Install with: pip install opencv-python")
    from .ring_network import load_model
    from .strip import straighten

    _check_options(dpi, min_ring_width_mm, max_ring_width_mm, sensitivity)
    image = np.asarray(image)
    path = SamplePath.from_points([tuple(point) for point in path_points])
    sampled = _sample_profile(image, path, dpi, to_gray=None if image.ndim == 2 else to_grayscale)
    mm_per_pixel = 25.4 / dpi
    path_length_mm = path.total_length_px * mm_per_pixel

    model = model or load_model()
    strip = straighten(image, path, dpi, min(min_ring_width_mm, _NARROWEST_RING_MM))
    each = model.probabilities(strip.features)
    probability = each.mean(axis=0)
    spacing_mm = path_length_mm / (len(sampled.positions_mm) - 1)
    step_mm = strip.factor * spacing_mm
    picked = _pick_boundaries(each, 1.0 - sensitivity, min_ring_width_mm / step_mm)

    # Working sample i stands for path sample factor * i + (factor - 1) / 2.
    samples = np.clip(
        strip.factor * _refine(probability, picked.samples) + (strip.factor - 1) / 2, 0, len(sampled.positions_mm) - 1
    )
    places_mm = samples * spacing_mm
    ring_widths = np.diff(places_mm)
    boundaries = [
        RingBoundary(
            position=float(place / path_length_mm),
            pixel_position=int(round(sample)),
            confidence=float(confidence),
            width_before=float(ring_widths[i - 1]) if i else None,
        )
        for i, (place, sample, confidence) in enumerate(zip(places_mm, samples, picked.confidence, strict=True))
    ]

    # Distance across the rings: each step along the path counts with the cosine of the local tilt.
    cosine = 1.0 / np.sqrt(1.0 + strip.slope.astype(np.float64) ** 2)
    working_mm = (strip.factor * np.arange(len(cosine)) + (strip.factor - 1) / 2) * spacing_mm
    across = np.concatenate([[0.0], np.cumsum(0.5 * (cosine[1:] + cosine[:-1]) * np.diff(working_mm))])
    edges = np.concatenate([[0.0], places_mm, [path_length_mm]])
    straight = np.diff(np.interp(edges, working_mm, across))
    intervals = []
    for i, (start, end) in enumerate(zip(edges[:-1], edges[1:], strict=True)):
        ratio = min(1.0, straight[i] / (end - start)) if end - start > 1e-9 and straight[i] > 0 else 1.0
        intervals.append(
            RingInterval(
                start_mm=float(start),
                end_mm=float(end),
                width_mm=float(end - start),
                width_perpendicular_mm=float((end - start) * ratio),
                tilt_degrees=float(np.degrees(np.arccos(ratio))),
                missed_probability=float(picked.missed[i]),
                expected_missed=float(picked.expected_missed[i]),
                complete=0 < i < len(edges) - 2,
            )
        )
    rings = [i for i in intervals if i.complete]
    direction_agrees = _direction_agrees(probability, model.probabilities(strip.features[:, :, ::-1]).mean(axis=0))

    result = DetectionResult(
        boundaries=boundaries,
        ring_widths=ring_widths,
        profile=sampled.intensities,
        gradient=_calculate_gradient(sampled.intensities, spacing_mm),
        path_length_mm=path_length_mm,
        dpi=dpi,
        warnings=[],
        intervals=intervals,
        ring_widths_perpendicular=np.array([i.width_perpendicular_mm for i in rings]),
        boundary_probability=np.interp(
            np.arange(len(sampled.positions_mm)), working_mm / spacing_mm, probability
        ),
        direction_agrees=direction_agrees,
    )
    result.warnings = _warnings(result, max_ring_width_mm)
    return result


# The working resolution keeps rings of this width at 4 samples or more, as in the training images.
_NARROWEST_RING_MM = 0.1
_REACH_SHARE, _MIN_REACH, _MAX_REACH = 0.15, 2, 8  # samples on each side that belong to one boundary
_MIN_EVIDENCE = 0.01  # Peaks below this probability are not looked at one by one.
_MIN_DIRECTION_EVIDENCE = 10.0  # Total log-odds of about three clear boundaries.


@dataclass
class _Picked:
    samples: np.ndarray  # accepted peaks, in working samples
    confidence: np.ndarray  # probability of a boundary around each peak
    missed: np.ndarray  # probability of another boundary in each piece, len(samples) + 1 values
    expected_missed: np.ndarray  # expected number of other boundaries in each piece


def _no_boundary(probability: np.ndarray) -> np.ndarray:
    """Logarithm of the probability that a sample holds no boundary. These values add up over a stretch."""
    return np.log1p(-np.minimum(probability, 1.0 - 1e-9))


def _events(each: np.ndarray, reach: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Sum up the evidence around each peak of the mean probability. ``each`` has one row per network.

    The place of a boundary is uncertain by a few samples, so its probability is
    spread over neighbours. The highest peak takes all evidence within its reach
    first. No evidence counts twice. Each network is summed up by itself and the
    results are averaged: two networks that see the same boundary one sample
    apart are as sure as two that agree on the sample.
    """
    probability = each.mean(axis=0)
    padded = np.concatenate([[-1.0], probability, [-1.0]])
    peaks = np.flatnonzero((padded[1:-1] > padded[:-2]) & (padded[1:-1] >= padded[2:]) & (probability > _MIN_EVIDENCE))
    free = _no_boundary(each)
    taken = np.zeros(len(probability), dtype=bool)
    found = []
    for peak in peaks[np.argsort(-probability[peaks], kind="stable")]:
        if taken[peak]:
            continue
        window = slice(max(0, peak - reach[peak]), peak + reach[peak] + 1)
        found.append((peak, np.mean(1.0 - np.exp(free[:, window].sum(axis=1)))))
        free[:, window] = 0.0
        taken[window] = True
    found.sort()
    return np.array([f[0] for f in found], dtype=np.intp), np.array([f[1] for f in found], dtype=np.float64)


def _pick_boundaries(each: np.ndarray, threshold: float, min_distance: float) -> _Picked:
    """Turn the probabilities of every sample (networks x samples) into boundaries.

    ``min_distance`` is in working samples.
    """
    count = each.shape[1]
    threshold = float(np.clip(threshold, 0.01, 0.99))
    reach = np.full(count, _MIN_REACH)
    samples, confidence = _events(each, reach)
    # The first pass only measures how wide the rings are, so it may accept weaker peaks.
    first = samples[confidence >= 0.5 * threshold]
    if len(first) > 2:
        # Boundaries of wide rings are placed less exactly, so the reach grows with the local ring width.
        widths = np.diff(first)
        local = [np.median(widths[max(0, i - 3) : i + 4]) for i in range(len(widths))]
        width = np.interp(np.arange(count), (first[1:] + first[:-1]) / 2, local)
        reach = np.clip(np.rint(_REACH_SHARE * width), _MIN_REACH, _MAX_REACH).astype(int)
        samples, confidence = _events(each, reach)

    accepted: list[int] = []
    too_close = np.zeros(count, dtype=bool)
    apart = max(1, int(np.ceil(min_distance)))
    for i in np.argsort(-confidence, kind="stable"):
        if confidence[i] < threshold:
            break
        if not too_close[samples[i]]:
            accepted.append(int(i))
            too_close[max(0, samples[i] - apart + 1) : samples[i] + apart] = True
    accepted.sort()

    left_over = each.copy()
    for i in accepted:
        left_over[:, max(0, samples[i] - reach[samples[i]]) : samples[i] + reach[samples[i]] + 1] = 0.0
    edges = np.concatenate([[0], samples[accepted], [count]]).astype(np.intp)

    def sums(values: np.ndarray) -> np.ndarray:
        total = np.pad(np.cumsum(values, axis=1), ((0, 0), (1, 0)))
        return total[:, edges[1:]] - total[:, edges[:-1]]

    missed = np.mean(1.0 - np.exp(sums(_no_boundary(left_over))), axis=0)
    return _Picked(samples[accepted], confidence[accepted], missed, np.mean(sums(left_over), axis=0))


def _refine(probability: np.ndarray, samples: np.ndarray) -> np.ndarray:
    """Place each peak between samples with a parabola through the log-odds of three neighbours."""
    samples = np.asarray(samples, dtype=np.intp)
    if not len(samples):
        return samples.astype(np.float64)
    clipped = np.clip(probability, 1e-9, 1.0 - 1e-9)
    odds = np.log(clipped / (1.0 - clipped))
    before = odds[np.maximum(samples - 1, 0)]
    after = odds[np.minimum(samples + 1, len(odds) - 1)]
    bend = before - 2.0 * odds[samples] + after
    shift = np.where(np.abs(bend) > 1e-6, 0.5 * (before - after) / np.where(bend == 0.0, 1.0, bend), 0.0)
    return samples + np.clip(shift, -0.5, 0.5)


def _direction_agrees(forward: np.ndarray, backward: np.ndarray) -> bool | None:
    """Compare the evidence for rings in the given direction with that in the opposite one.

    The evidence is the sum of all log-odds above zero. The analysis itself always
    follows the direction that the caller gives: on development images a switch to
    the stronger direction doubled the errors on paths where this comparison is wrong.
    """
    ahead, behind = (
        float(np.sum(np.log(clear / (1.0 - clear))))
        for clear in (np.clip(p[p > 0.5], None, 1.0 - 1e-9) for p in (forward, backward))
    )
    if max(ahead, behind) < _MIN_DIRECTION_EVIDENCE:
        return None
    share = ahead / (ahead + behind)
    return False if share < 0.35 else True if share > 0.65 else None


def _warnings(result: DetectionResult, max_ring_width_mm: float) -> list[str]:
    """Problems that a person should know about before using the widths."""
    warnings = []
    widths = result.ring_widths
    contrast = check_contrast(result.profile)
    if contrast.low:
        warnings.append(contrast.message)
    if len(widths) < 10:
        warnings.append(f"Only {len(widths)} rings detected. Consider adjusting sensitivity or path.")
    if result.direction_agrees is False:
        warnings.append(
            "The rings suggest that the path runs from the pith to the bark. "
            "Draw it from the bark to the pith, or the boundaries and the order of the widths are wrong."
        )
    rings = [i for i in result.intervals if i.complete]
    pixel_mm = 25.4 / result.dpi
    narrow = sum(1 for i in rings if i.width_mm < 5 * pixel_mm)
    if narrow:
        warnings.append(
            f"Rings narrower than 5 pixels at {result.dpi:g} DPI: {narrow}. Scan at a higher resolution to measure them."
        )
    wide = [i for i in rings if i.width_mm > max_ring_width_mm]
    if wide:
        places = ", ".join(f"{i.start_mm:.1f}-{i.end_mm:.1f}" for i in wide[:5])
        warnings.append(
            f"Rings wider than the expected maximum of {max_ring_width_mm:g} mm: {len(wide)} "
            f"(at {places} mm). Check them for missed boundaries."
        )
    weak = result.review_list(0.25)
    if weak:
        warnings.append(
            f"Places that need a review: {len(weak)}. The expected number of errors in the ring count is "
            f"{result.expected_errors:.1f}. See review_list()."
        )
    if rings:
        raw, corrected = sum(i.width_mm for i in rings), sum(i.width_perpendicular_mm for i in rings)
        if raw > 1.05 * corrected:
            warnings.append(
                f"The path crosses the rings at an angle. The raw widths are {100 * (raw / corrected - 1):.0f} % "
                "too wide in total. Use ring_widths_perpendicular, or draw the path at right angles to the rings."
            )
    return warnings


_DISPLAY_BLOCK = 1 << 20  # image values that are converted at a time


def _display_range(gray: np.ndarray, blocks: list[slice]) -> tuple[float, float]:
    """The 0.5th and 99.5th percentile of the finite values, or the full range if these are equal."""
    if gray.dtype in (np.uint16, np.int16):
        # Count the 65,536 possible values. A sorted copy of a large scan would need gigabytes.
        lowest = int(np.iinfo(gray.dtype).min)
        counts = np.zeros(1 << 16, dtype=np.int64)
        for rows in blocks:
            counts += np.bincount(gray[rows].ravel().astype(np.int32) - lowest, minlength=1 << 16)
        total = np.cumsum(counts)
        ranks = np.array([0.005, 0.995]) * (gray.size - 1)
        below, above = (np.searchsorted(total, f(ranks), side="right") + lowest for f in (np.floor, np.ceil))
        low, high = below + (ranks - np.floor(ranks)) * (above - below)
        if high <= low:
            low, high = np.flatnonzero(counts)[[0, -1]] + lowest
        return float(low), float(high)
    finite = gray[np.isfinite(gray)].astype(np.float64)
    if not finite.size:
        return 0.0, 0.0
    low, high = np.percentile(finite, (0.5, 99.5))
    if high <= low:
        low, high = finite.min(), finite.max()
    return float(low), float(high)


def _to_uint8(gray: np.ndarray) -> np.ndarray:
    """Normalize numeric image values to uint8 for display or CLAHE.

    uint8 input is returned unchanged. Other numeric input is stretched by its
    finite 0.5th to 99.5th percentiles, so a few hot or dead pixels do not set
    the scale. Analytical ring profiles retain the source bit depth; this helper
    is used only for rendering and the optional CLAHE preprocessing.
    """
    gray = np.asarray(gray)
    if gray.dtype == np.uint8:
        return gray
    result = np.zeros(gray.shape, dtype=np.uint8)
    if not gray.size:
        return result
    rows = max(1, _DISPLAY_BLOCK // gray[:1].size)
    blocks = [slice(start, start + rows) for start in range(0, len(gray), rows)]
    low, high = _display_range(gray, blocks)
    if high <= low:
        return result
    for block in blocks:
        values = gray[block].astype(np.float64)
        scaled = np.clip((values - low) / (high - low), 0.0, 1.0) * 255.0
        scaled[~np.isfinite(values)] = 0.0
        result[block] = np.rint(scaled)
    return result


def to_grayscale(image: np.ndarray) -> np.ndarray:
    """Convert an OpenCV BGR/BGRA or grayscale image without changing bit depth."""
    if cv2 is None:
        raise ImportError("OpenCV required")
    image = np.asarray(image)
    if image.ndim == 2:
        return image
    if image.ndim != 3:
        raise ValueError("Expected a grayscale or color image array")
    if image.shape[2] in (1, 2):  # gray, or gray with transparency
        return image[:, :, 0]
    if image.shape[2] == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    raise ValueError(f"Unsupported image channel count: {image.shape[2]}")


def to_display_image(image: np.ndarray) -> np.ndarray:
    """Create an 8-bit image for the viewer while retaining the original scan separately."""
    image = np.asarray(image)
    if image.ndim == 2:
        return _to_uint8(image)
    if cv2 is None:
        raise ImportError("OpenCV required")
    if image.ndim != 3:
        raise ValueError("Expected a grayscale or color image array")
    if image.shape[2] in (1, 2):
        return _to_uint8(image[:, :, 0])
    if image.shape[2] not in (3, 4):
        raise ValueError(f"Unsupported image channel count: {image.shape[2]}")
    order = cv2.COLOR_BGR2RGB if image.shape[2] == 3 else cv2.COLOR_BGRA2RGBA
    return cv2.cvtColor(_to_uint8(image), order)


def _enhance_contrast(gray: np.ndarray) -> np.ndarray:
    """Apply contrast enhancement for better ring visibility."""
    gray_u8 = _to_uint8(gray)
    if cv2 is None:
        return gray_u8

    # CLAHE (Contrast Limited Adaptive Histogram Equalization)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(gray_u8)


def _sample_path(
    image: np.ndarray,
    path_points: list[tuple[int, int]],
    sample_width: int = 5,
) -> tuple[np.ndarray, float]:
    """
    Sample image intensity along a path with averaging.

    Args:
        image: Grayscale image array.
        path_points: List of (x, y) points defining the path.
        sample_width: Width of sampling band (perpendicular to path).

    Returns:
        Tuple of (intensity profile, path length in pixels).
    """
    sampled = sample_along_path(image, path_points, dpi=1200, sample_width=sample_width)
    return sampled.intensities, sampled.path.total_length_px


def _calculate_gradient(profile: np.ndarray, spacing_mm: float | None = None) -> np.ndarray:
    """
    Calculate a directional gradient profile for annual ring boundary detection.

    Annual ring boundaries are sharp transitions between dark latewood and
    bright earlywood of one polarity (unlike ``abs(gradient)``, which
    double-counts both sides of every latewood band). The polarity rule and the
    edge-padded smoothing are shared with ``path_sampler``.

    With ``spacing_mm`` the smoothing covers 0.1 mm of wood at any resolution.
    Without it the smoothing follows the length of the profile, so the same wood
    looks different on a longer path.
    """
    if len(profile) < 3:
        return np.zeros_like(profile, dtype=np.float64)

    span = len(profile) // 100 if spacing_mm is None else int(round(0.1 / spacing_mm))
    kernel_size = max(3, min(11 if spacing_mm is None else 51, span))
    if kernel_size % 2 == 0:
        kernel_size += 1

    return _directional_gradient(_smooth_profile(profile, kernel_size))


def _find_boundaries(
    gradient: np.ndarray,
    min_distance: int,
    max_distance: int,
    threshold: float,
) -> list[int]:
    """
    Find ring boundary positions as peaks in the directional gradient.

    Args:
        gradient: Non-negative directional gradient profile.
        min_distance: Minimum pixels between boundaries.
        max_distance: Maximum expected pixels between boundaries.
        threshold: Detection sensitivity (0-1); higher = more sensitive.

    Returns:
        List of boundary positions (pixel indices).
    """
    return [int(p) for p in _pick_peaks(np.asarray(gradient), min_distance, max_distance, threshold)]


def load_image(path: str | Path) -> np.ndarray:
    """Load an image file and return as numpy array.

    A rotation mark turns the pixels of a TIFF file. In JPEG and PNG files the
    mark (EXIF) is ignored. Pillow treats the size of an image in the same way.
    Path coordinates refer to this array.
    """
    if cv2 is None:
        raise ImportError("OpenCV required. Install with: pip install opencv-python")

    separate_colors, zero_is_white = _tiff_layout(path)
    # When the colors are stored one after the other, OpenCV reads only a copy with 8 bits correctly.
    flags = cv2.IMREAD_COLOR if separate_colors else cv2.IMREAD_UNCHANGED
    try:
        img = cv2.imread(str(path), flags)
    except cv2.error as error:
        raise ValueError(
            f"Could not load image: {path}. OpenCV reads at most 2**30 pixels. Crop the scan to the "
            "measured wood, or set the environment variable OPENCV_IO_MAX_IMAGE_PIXELS."
        ) from error
    if img is None:
        # imread gives up on a TIFF file that is marked as turned by 90 degrees. From memory OpenCV reads it.
        try:
            img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), flags)
        except (OSError, cv2.error):
            img = None
    if img is None:
        raise ValueError(f"Could not load image: {path}")

    # OpenCV turns such a picture around only when it has 8 bits. Otherwise it returns a negative.
    if zero_is_white and img.dtype != np.uint8:
        img = -img if img.dtype.kind == "f" else np.invert(img, out=img)
    return img


def _tiff_layout(path: str | Path) -> tuple[bool, bool]:
    """Two facts from a TIFF header that OpenCV respects only for 8 bits.

    The first is True when a file with more bits stores its colors one after
    the other. The second is True when 0 stands for white.
    """
    from PIL.TiffImagePlugin import (
        BITSPERSAMPLE,
        PHOTOMETRIC_INTERPRETATION,
        PLANAR_CONFIGURATION,
        SAMPLESPERPIXEL,
        ImageFileDirectory_v2,
    )

    try:
        with open(path, "rb") as file:  # Pillow's own reader refuses some files that OpenCV reads.
            start = file.read(8)
            tags = ImageFileDirectory_v2(start + file.read(8) if start[2:3] == b"+" else start)
            file.seek(tags.next)
            tags.load(file)
        separate = tags.get(PLANAR_CONFIGURATION) == 2 and tags.get(SAMPLESPERPIXEL, 1) > 1
        return separate and max(tags.get(BITSPERSAMPLE, (1,))) > 8, tags.get(PHOTOMETRIC_INTERPRETATION) == 0
    except (OSError, SyntaxError, TypeError, ValueError, struct.error):  # Another format, or a damaged header.
        return False, False


def estimate_dpi(image_path: str | Path) -> int | None:
    """
    Try to read DPI from image metadata.

    Returns None if DPI cannot be determined, or if the horizontal and vertical
    values differ. ``scan_checks.check_dpi`` compares the value with a given one
    and explains a difference.
    """
    try:
        stored = read_dpi(image_path)
    except (OSError, ValueError):
        return None
    if stored is None or abs(stored[0] - stored[1]) > 0.005 * max(stored):
        return None
    return round(stored[0])


def preprocess_for_rings(
    image: np.ndarray,
    enhance_contrast: bool = True,
    denoise: bool = True,
) -> np.ndarray:
    """
    Preprocess image for optimal ring detection.

    Args:
        image: Input image (color or grayscale).
        enhance_contrast: Apply contrast enhancement.
        denoise: Apply noise reduction.

    Returns:
        Preprocessed grayscale image.
    """
    if cv2 is None:
        raise ImportError("OpenCV required")

    gray = to_grayscale(image)

    # Denoise
    if denoise:
        gray = cv2.fastNlMeansDenoising(_to_uint8(gray), h=10)

    # Enhance contrast
    if enhance_contrast:
        gray = _enhance_contrast(gray)

    return gray
