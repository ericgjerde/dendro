"""
Path-based sampling for ring width extraction.

This module provides tools for sampling image intensity along
a user-defined measurement path and converting the results
to ring width measurements.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class SamplePath:
    """A measurement path through a wood sample image."""

    points: np.ndarray  # Nx2 array of (x, y) coordinates
    total_length_px: float
    bark_end: int = 0  # Index of bark end (usually 0)
    pith_end: int = -1  # Index of pith end (usually -1)

    @classmethod
    def from_points(cls, points: list[tuple[int, int]]) -> SamplePath:
        """Create path from list of (x, y) points."""
        pts = np.array(points, dtype=np.float64)
        if pts.ndim != 2 or pts.shape[1] != 2 or len(pts) < 2:
            raise ValueError("Path must contain at least two (x, y) points")
        if not np.all(np.isfinite(pts)):
            raise ValueError("Path coordinates must be finite")

        # Ignore repeated consecutive clicks. They do not add path distance and
        # create duplicate interpolation coordinates.
        keep = np.concatenate(([True], np.any(np.diff(pts, axis=0) != 0.0, axis=1)))
        pts = pts[keep]
        if len(pts) < 2:
            raise ValueError("Path must have a non-zero length")

        # Calculate total length
        diffs = np.diff(pts, axis=0)
        lengths = np.sqrt(np.sum(diffs**2, axis=1))
        total_length = np.sum(lengths)
        if not np.isfinite(total_length) or total_length <= 0:
            raise ValueError("Path must have a finite, non-zero length")

        return cls(
            points=pts,
            total_length_px=total_length,
            bark_end=0,
            pith_end=len(pts) - 1,
        )

    def interpolate(self, n_samples: int) -> np.ndarray:
        """
        Interpolate path to get evenly-spaced sample points.

        Returns:
            Nx2 array of (x, y) coordinates.
        """
        if n_samples < 2:
            raise ValueError("At least two samples are required to interpolate a path")

        # Calculate cumulative distance
        diffs = np.diff(self.points, axis=0)
        segment_lengths = np.sqrt(np.sum(diffs**2, axis=1))
        cum_dist = np.concatenate([[0], np.cumsum(segment_lengths)])

        # Normalize to 0-1
        cum_dist_norm = cum_dist / cum_dist[-1]

        # Target positions
        t = np.linspace(0, 1, n_samples)

        # Interpolate x and y
        x_interp = np.interp(t, cum_dist_norm, self.points[:, 0])
        y_interp = np.interp(t, cum_dist_norm, self.points[:, 1])

        return np.column_stack([x_interp, y_interp])

    def to_mm(self, dpi: int) -> float:
        """Convert path length to millimeters."""
        return self.total_length_px * 25.4 / dpi


@dataclass
class ProfileSample:
    """Intensity profile sampled along a path."""

    intensities: np.ndarray  # 1D array of intensity values
    positions_px: np.ndarray  # Cumulative pixel distance along path
    positions_mm: np.ndarray  # Millimeter positions along path
    path: SamplePath
    dpi: int


def sample_along_path(
    image: np.ndarray,
    path: SamplePath | list[tuple[int, int]],
    dpi: int = 1200,
    sample_width: int = 5,
) -> ProfileSample:
    """
    Sample image intensity along a measurement path.

    Args:
        image: Grayscale image array.
        path: SamplePath object or list of (x, y) points.
        dpi: Image resolution in dots per inch.
        sample_width: Side of the square that is averaged around each sample, in
            pixels. Even values count as the next odd number. The square is
            aligned with the image and not with the path.

    Returns:
        ProfileSample with intensity values and position info.
    """
    return _sample_profile(image, path, dpi, sample_width)


def _sample_profile(
    image: np.ndarray,
    path: SamplePath | list[tuple[int, int]],
    dpi: float,
    sample_width: int = 5,
    to_gray: Callable[[np.ndarray], np.ndarray] | None = None,
) -> ProfileSample:
    """``sample_along_path``, with color images when ``to_gray`` converts them."""
    if not np.isfinite(dpi) or dpi <= 0:
        raise ValueError("DPI must be finite and positive")
    if (
        not isinstance(sample_width, (int, np.integer))
        or isinstance(sample_width, bool)
        or sample_width < 1
    ):
        raise ValueError("Sampling width must be at least one pixel")

    # Convert to SamplePath if needed
    if isinstance(path, list):
        path = SamplePath.from_points(path)

    image = np.asarray(image)
    if image.ndim != 2 and to_gray is None:
        raise ValueError("Path sampling requires a grayscale image")
    if image.size == 0:
        raise ValueError("Cannot sample an empty image")
    if not np.issubdtype(image.dtype, np.number):
        raise ValueError("Image values must be numeric")

    height, width = image.shape[:2]
    if np.any(path.points[:, 0] < 0) or np.any(path.points[:, 0] >= width):
        raise ValueError("Path x-coordinates must fall within the image")
    if np.any(path.points[:, 1] < 0) or np.any(path.points[:, 1] >= height):
        raise ValueError("Path y-coordinates must fall within the image")

    # Use no more than one pixel between samples and include both endpoints.
    # This preserves the true path length when it is not an integer number of
    # pixels, which matters when converting reviewed boundaries to millimeters.
    n_samples = max(2, int(np.ceil(path.total_length_px)) + 1)
    if n_samples < 10:
        raise ValueError("Path too short for sampling")

    intensities = _box_means(image, path.interpolate(n_samples), sample_width, to_gray)

    # Calculate positions using the actual endpoint-to-endpoint spacing.
    mm_per_pixel = 25.4 / dpi
    positions_px = np.linspace(0.0, path.total_length_px, n_samples, dtype=np.float64)
    positions_mm = positions_px * mm_per_pixel

    return ProfileSample(
        intensities=intensities,
        positions_px=positions_px,
        positions_mm=positions_mm,
        path=path,
        dpi=dpi,
    )


def _box_means(
    image: np.ndarray,
    points: np.ndarray,
    sample_width: int,
    to_gray: Callable[[np.ndarray], np.ndarray] | None = None,
) -> np.ndarray:
    """Mean brightness of the square around each point.

    The work runs in chunks of the path. ``to_gray`` converts only the part of a
    color image that a chunk needs, which saves memory on large scans.
    """
    height, width = image.shape[:2]
    # Whole numbers are pixel centres, so the nearest pixel is the rounded coordinate.
    centers = np.minimum(np.floor(points + 0.5).astype(np.intp), [width - 1, height - 1])
    reach = sample_width // 2
    offsets = np.arange(-reach, reach + 1, dtype=np.intp)
    means = np.empty(len(centers), dtype=np.float64)
    for start in range(0, len(centers), 1024):
        chunk = centers[start : start + 1024]
        left, top = np.maximum(chunk.min(axis=0) - reach, 0)
        right, bottom = np.minimum(chunk.max(axis=0) + reach + 1, [width, height])
        part = image[top:bottom, left:right]
        if to_gray is not None:
            part = to_gray(part)
        xs = (chunk[:, 0, None] + offsets - left)[:, None, :]
        ys = (chunk[:, 1, None] + offsets - top)[:, :, None]
        valid = (xs >= 0) & (xs < right - left) & (ys >= 0) & (ys < bottom - top)
        values = part[np.clip(ys, 0, bottom - top - 1), np.clip(xs, 0, right - left - 1)]
        sums = np.sum(np.where(valid, values, 0), axis=(1, 2), dtype=np.float64)
        means[start : start + 1024] = sums / np.sum(valid, axis=(1, 2))
    return means


def profile_to_ring_positions(
    profile: ProfileSample,
    sensitivity: float = 0.5,
    min_width_mm: float = 0.1,
    max_width_mm: float = 10.0,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Detect ring boundaries from intensity profile.

    Args:
        profile: ProfileSample from sample_along_path.
        sensitivity: Detection sensitivity (0-1). Higher = more boundaries.
        min_width_mm: Minimum ring width to detect.
        max_width_mm: Maximum expected ring width. A wider gap is searched again
            for a weaker boundary.

    Returns:
        Tuple of (boundary_positions_mm, ring_widths_mm).

    This function sees only the brightness along one line.
    ``ring_detector.detect_rings`` uses a band around the path and is more accurate.
    """
    gradient = _directional_gradient(_smooth_profile(profile.intensities))
    if len(gradient) == 0 or float(np.max(gradient)) <= 0.0:
        return np.array([]), np.array([])

    sample_spacing_mm = float(np.median(np.diff(profile.positions_mm)))
    if not np.isfinite(sample_spacing_mm) or sample_spacing_mm <= 0:
        raise ValueError("Profile positions must increase by a positive distance")
    boundaries_px = _pick_peaks(
        gradient,
        min_distance=max(3, int(round(min_width_mm / sample_spacing_mm))),
        max_distance=int(round(max_width_mm / sample_spacing_mm)),
        sensitivity=sensitivity,
    )

    boundaries_mm = np.asarray(profile.positions_mm[boundaries_px], dtype=np.float64)

    if len(boundaries_mm) >= 2:
        widths_mm = np.diff(boundaries_mm)
    else:
        widths_mm = np.array([])

    return boundaries_mm, widths_mm


def _strong_peak_level(gradient: np.ndarray, max_distance: int) -> float:
    """Typical height of the strong peaks, taken from the highest value in each stretch of the profile.

    The global maximum is often a crack, a pencil line or glue. One such mark
    would raise the cutoff for the whole path. The upper quartile over at least
    eight stretches ignores marks in up to a quarter of them.
    """
    block = max(1, min(int(max_distance), -(-len(gradient) // 8)))
    starts = np.arange(0, len(gradient), block)
    return float(np.quantile(np.maximum.reduceat(gradient, starts), 0.75, method="lower"))


def _pick_peaks(gradient: np.ndarray, min_distance: int, max_distance: int, sensitivity: float) -> np.ndarray:
    """Pick ring boundaries from a non-negative directional gradient."""
    from scipy.signal import find_peaks

    level = _strong_peak_level(gradient, max_distance) if len(gradient) else 0.0
    if level <= 0.0:
        level = float(np.max(gradient)) if len(gradient) else 0.0
    if level <= 0.0:
        return np.array([], dtype=np.intp)
    # Higher sensitivity => lower peak height requirement.
    cutoff = ((1.0 - float(np.clip(sensitivity, 0.05, 0.99))) * 0.5 + 0.05) * level
    peaks, _ = find_peaks(gradient, height=cutoff, prominence=cutoff * 0.4, distance=max(2, int(min_distance)))

    # A gap wider than the widest expected ring probably hides a weaker boundary.
    weak, _ = find_peaks(gradient, height=cutoff * 0.5, prominence=cutoff * 0.2, distance=max(2, int(min_distance)))
    picked = list(peaks)
    i = 0
    while i < len(picked) - 1:
        left, right = picked[i], picked[i + 1]
        inside = weak[(weak >= left + min_distance) & (weak <= right - min_distance)]
        if right - left > max_distance and len(inside):
            picked.insert(i + 1, inside[np.argmax(gradient[inside])])
        else:
            i += 1
    return np.asarray(picked, dtype=np.intp)


def _smooth_profile(profile: np.ndarray, window: int = 5) -> np.ndarray:
    """Apply moving-average smoothing to an intensity profile.

    The ends are padded with the edge values. Zero padding would pull both ends
    toward zero and create a false gradient there that can exceed every real
    ring boundary.
    """
    if window < 3 or len(profile) == 0:
        return profile

    kernel = np.ones(window) / window
    left = window // 2
    padded = np.pad(np.asarray(profile, dtype=np.float64), (left, window - 1 - left), mode="edge")
    return np.convolve(padded, kernel, mode="valid")


def _mean_steepness(slopes: np.ndarray) -> float:
    """Slope-weighted mean of non-negative slopes: sum(s^2) / sum(s)."""
    total = float(np.sum(slopes))
    if total <= 0.0:
        return 0.0
    return float(np.sum(slopes * slopes)) / total


def _directional_gradient(smoothed: np.ndarray) -> np.ndarray:
    """
    Non-negative gradient of the polarity that carries the ring boundaries.

    Annual ring boundaries are sharp transitions of one polarity; the change
    back happens gradually across the ring. ``abs(gradient)`` would count both.
    The polarity is the one whose intensity change happens at the steeper
    slope (slope-weighted mean slope of the rising part against the falling
    part). That is a ratio, so it does not depend on how many samples the
    boundaries occupy: wide rings at high resolution get the same answer as
    narrow ones. Ties keep the rising (dark-to-bright) polarity.

    Shared by ``profile_to_ring_positions`` and ``ring_detector._calculate_gradient``.
    """
    grad = np.gradient(smoothed)
    pos = np.maximum(grad, 0.0)
    neg = np.maximum(-grad, 0.0)
    if _mean_steepness(neg) > _mean_steepness(pos):
        return neg
    return pos


def manual_ring_widths(
    boundary_positions_mm: list[float],
) -> np.ndarray:
    """
    Calculate ring widths from manually marked boundary positions.

    Args:
        boundary_positions_mm: List of boundary positions in mm from bark.

    Returns:
        Array of ring widths in mm.
    """
    positions = np.array(sorted(boundary_positions_mm))

    if len(positions) < 2:
        return np.array([])

    return np.diff(positions)


def widths_to_tucson(
    widths_mm: np.ndarray,
    series_id: str,
    end_year: int,
    orientation: str = "oldest_to_newest",
    output_path: str | Path | None = None,
) -> str:
    """
    Convert ring widths to Tucson format for export.

    Args:
        widths_mm: Ring widths in mm.
        series_id: Series identifier (max 8 characters).
        end_year: Year of the outermost ring (bark).
        orientation: Input orientation, one of "oldest_to_newest" or "bark_to_pith".
        output_path: Optional path to write the file.

    Returns:
        Tucson format string.
    """
    # Convert mm to 0.01mm units (standard Tucson, rounded rather than truncated).
    # If any rounded measurement equals 999 (the 0.01mm stop marker), switch to
    # 0.001mm precision with -9999 stop marker so the file round-trips losslessly.
    widths_arr = np.asarray(widths_mm, dtype=np.float64)
    if not np.all(np.isfinite(widths_arr)) or np.any(widths_arr < 0):
        raise ValueError("Ring widths must be finite and non-negative for Tucson export")
    widths_001mm = np.rint(widths_arr * 100.0).astype(int)
    if np.any(widths_001mm == 999):
        widths_int = np.rint(widths_arr * 1000.0).astype(int)
        stop_marker_str = " -9999"
    else:
        widths_int = widths_001mm
        stop_marker_str = "   999"

    if orientation == "bark_to_pith":
        widths_int = widths_int[::-1]

    start_year = end_year - len(widths_int) + 1

    # Format series ID
    series_id = series_id[:8].ljust(8)

    # Build output lines
    lines = []

    # Process in decades
    year = start_year
    idx = 0

    while idx < len(widths_int):
        # How many values fit in this decade
        values_in_decade = min(10 - (year % 10), len(widths_int) - idx)

        # Build line
        line = f"{series_id}{year:4d}"

        for i in range(values_in_decade):
            val = widths_int[idx + i]
            line += f"{val:6d}"

        # Add stop marker at end
        if idx + values_in_decade >= len(widths_int):
            line += stop_marker_str

        lines.append(line)

        idx += values_in_decade
        year += values_in_decade

    result = "\n".join(lines)

    if output_path:
        Path(output_path).write_text(result)

    return result


def widths_to_csv(
    widths_mm: np.ndarray,
    end_year: int | None = None,
    orientation: str = "oldest_to_newest",
    output_path: str | Path | None = None,
) -> str:
    """
    Export ring widths to CSV format.

    Args:
        widths_mm: Ring widths in mm.
        end_year: Optional year of outermost ring.
        orientation: Input orientation, one of "oldest_to_newest" or "bark_to_pith".
        output_path: Optional path to write the file.

    Returns:
        CSV format string.
    """
    export_widths = np.asarray(widths_mm, dtype=np.float64)
    if orientation == "bark_to_pith":
        export_widths = export_widths[::-1]

    lines = ["ring_index,width_mm"]

    if end_year is not None:
        start_year = end_year - len(export_widths) + 1
        lines[0] = "ring_index,calendar_year,width_mm"
        for i, w in enumerate(export_widths):
            lines.append(f"{i + 1},{start_year + i},{w:.3f}")
    else:
        for i, w in enumerate(export_widths):
            lines.append(f"{i + 1},{w:.3f}")

    result = "\n".join(lines)

    if output_path:
        Path(output_path).write_text(result)

    return result
