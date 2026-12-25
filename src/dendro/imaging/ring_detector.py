"""
Ring boundary detection from scanned wood cross-sections.

This module detects annual ring boundaries in high-resolution scans of
wood samples. Ring detection works by:

1. Converting to grayscale and enhancing contrast
2. Applying gradient filters to detect transitions (latewood/earlywood)
3. Finding peaks in the gradient profile along a measurement path
4. Refining peak positions for accurate ring boundary placement

For best results:
- Scan at 1200+ DPI (2400+ preferred)
- Sand surface to 400+ grit
- Ensure good lighting and no reflections
- Mark a clear radial path from bark to pith
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .path_sampler import SamplePath, _directional_gradient, _pick_peaks, _smooth_profile, sample_along_path
from .scan_checks import DpiCheck, check_contrast, check_dpi, read_dpi

try:
    import cv2
except ImportError:
    cv2 = None


@dataclass
class RingBoundary:
    """A detected ring boundary position."""

    position: float  # Position along the measurement path (0-1 normalized)
    pixel_position: int  # Pixel position along path
    confidence: float  # Detection confidence (0-1)
    width_before: float | None = None  # Width of ring before this boundary (mm)


@dataclass
class DetectionResult:
    """Result of ring boundary detection."""

    boundaries: list[RingBoundary]
    ring_widths: np.ndarray  # Ring widths in mm
    profile: np.ndarray  # Intensity profile along path
    gradient: np.ndarray  # Gradient profile used for detection
    path_length_mm: float  # Total path length in mm
    dpi: int
    warnings: list[str]
    dpi_check: DpiCheck | None = None  # Comparison with the resolution stored in the file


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
                    from bark (outer) to pith (inner).
        dpi: Scanner resolution in dots per inch. The result carries a warning
            when the image file states another resolution.
        min_ring_width_mm: Minimum expected ring width.
        max_ring_width_mm: Maximum expected ring width.
        sensitivity: Detection sensitivity (0-1). Higher = more boundaries.

    Returns:
        DetectionResult with boundaries, widths, and diagnostics.
    """
    if cv2 is None:
        raise ImportError("OpenCV (cv2) required for image processing. "
                         "Install with: pip install opencv-python")

    if not np.isfinite(dpi) or dpi <= 0:
        raise ValueError("DPI must be finite and positive")
    if (
        not np.isfinite(min_ring_width_mm)
        or not np.isfinite(max_ring_width_mm)
        or min_ring_width_mm <= 0
        or max_ring_width_mm <= min_ring_width_mm
    ):
        raise ValueError("Ring widths must be positive and max width must exceed min width")

    img = load_image(image_path)
    # Analyze the native grayscale values. Scaling a 16-bit scan to 8 bits
    # would discard precision and can change subtle ring contrast.
    gray = preprocess_for_rings(img, enhance_contrast=False, denoise=False)
    path = SamplePath.from_points(path_points)
    sampled = sample_along_path(gray, path, dpi=dpi)
    profile = sampled.intensities
    path_length_px = sampled.path.total_length_px

    # Calculate path length in mm
    mm_per_pixel = 25.4 / dpi
    path_length_mm = path_length_px * mm_per_pixel

    # Calculate gradient (detect transitions)
    gradient = _calculate_gradient(profile)

    # Find ring boundaries (peaks in directional gradient)
    sample_spacing_mm = float(sampled.positions_mm[1] - sampled.positions_mm[0])
    min_ring_px = max(2, int(round(min_ring_width_mm / sample_spacing_mm)))
    max_ring_px = max(min_ring_px + 1, int(round(max_ring_width_mm / sample_spacing_mm)))

    boundary_positions = _find_boundaries(
        gradient,
        min_distance=min_ring_px,
        max_distance=max_ring_px,
        threshold=sensitivity,
    )

    # Convert to RingBoundary objects
    boundaries = []
    for pos in boundary_positions:
        boundaries.append(RingBoundary(
            position=float(sampled.positions_px[pos] / path_length_px),
            pixel_position=pos,
            confidence=_boundary_confidence(gradient, pos),
        ))

    # Convert boundary sample indices through the actual sampled path positions.
    # The path may have a fractional pixel length, so index * mm_per_pixel alone
    # would accumulate a small measurement error along long paths.
    boundary_positions_mm = sampled.positions_mm[boundary_positions]
    ring_widths = np.diff(boundary_positions_mm)

    # Assign widths to boundaries
    for i, boundary in enumerate(boundaries[:-1]):
        boundary.width_before = ring_widths[i]

    # Generate warnings
    warnings = []
    dpi_check = check_dpi(image_path, dpi)
    if not dpi_check.ok:
        warnings.append(dpi_check.message)
    contrast = check_contrast(profile)
    if contrast.low:
        warnings.append(contrast.message)
    if len(ring_widths) < 10:
        warnings.append(f"Only {len(ring_widths)} rings detected. "
                       "Consider adjusting sensitivity or path.")

    narrow_rings = np.sum(ring_widths < 0.2)
    if narrow_rings > len(ring_widths) * 0.3:
        warnings.append(f"{narrow_rings} very narrow rings detected. "
                       "May indicate false positives or need higher DPI.")

    return DetectionResult(
        boundaries=boundaries,
        ring_widths=ring_widths,
        profile=profile,
        gradient=gradient,
        path_length_mm=path_length_mm,
        dpi=dpi,
        warnings=warnings,
        dpi_check=dpi_check,
    )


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


def _boundary_confidence(gradient: np.ndarray, position: int) -> float:
    """Calculate confidence score for a boundary detection."""
    if position < 0 or position >= len(gradient):
        return 0.0

    # Confidence based on gradient magnitude relative to local context
    window_size = min(50, len(gradient) // 10)
    start = max(0, position - window_size)
    end = min(len(gradient), position + window_size)

    local_max = np.max(gradient[start:end])
    if local_max == 0:
        return 0.0

    return float(gradient[position] / local_max)


def _calculate_widths(
    boundary_positions: list[int],
    mm_per_pixel: float,
) -> np.ndarray:
    """Calculate ring widths from boundary positions."""
    if len(boundary_positions) < 2:
        return np.array([])

    positions = np.array(boundary_positions)
    widths_px = np.diff(positions)
    widths_mm = widths_px * mm_per_pixel

    return widths_mm


def load_image(path: str | Path) -> np.ndarray:
    """Load an image file and return as numpy array.

    The pixels come as they are stored: a rotation flag in the file (EXIF) is
    ignored. Path coordinates refer to this array.
    """
    if cv2 is None:
        raise ImportError("OpenCV required. Install with: pip install opencv-python")

    try:
        img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    except cv2.error as error:
        raise ValueError(
            f"Could not load image: {path}. OpenCV reads at most 2**30 pixels. Crop the scan to the "
            "measured wood, or set the environment variable OPENCV_IO_MAX_IMAGE_PIXELS."
        ) from error
    if img is None:
        raise ValueError(f"Could not load image: {path}")

    return img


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
