"""
Straightened strips around a measuring path and the local tilt of the rings.

A strip has one row per lane. Lanes run parallel to the path, and samples lie at
the same distances along the path as in ``path_sampler.sample_along_path``. A
ring boundary that crosses the path at a right angle is a vertical line in the
strip. A tilted boundary is a slanted line: the lane at offset ``y`` meets it at
``s + slope * y``. ``estimate_slope`` finds that slope along the path and
``align_lanes`` removes it, so that all lanes meet a boundary at the same place.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .path_sampler import SamplePath

# Rings tilted more than this against the path (tangent of the angle) are not searched for.
MAX_SLOPE = 1.25
_SLOPES = np.linspace(-MAX_SLOPE, MAX_SLOPE, 41)
_CHUNK = 4096


@dataclass
class Strip:
    """Image values around a path. Values outside the image are NaN."""

    values: np.ndarray  # lanes x samples, float32
    offsets: np.ndarray  # signed distance of each lane from the path, in image pixels
    spacing: float  # distance between samples along the path, in image pixels


def _path_frame(path: SamplePath, n_samples: int, half_width: float) -> tuple[np.ndarray, np.ndarray]:
    """Return sample points and unit normals. Normals turn gradually at bends in the path."""
    points = path.interpolate(n_samples)
    lengths = np.hypot(*np.diff(path.points, axis=0).T)
    ends = np.cumsum(lengths)
    segment = np.searchsorted(ends[:-1], np.linspace(0.0, ends[-1], n_samples), side="right")
    tangents = (np.diff(path.points, axis=0) / lengths[:, None])[segment]
    if len(lengths) > 1:
        reach = max(1, int(round(half_width)))
        padded = np.pad(tangents, ((reach, reach), (0, 0)), mode="edge")
        total = np.cumsum(np.vstack([np.zeros((1, 2)), padded]), axis=0)
        smooth = total[2 * reach + 1 :] - total[: -2 * reach - 1]
        norm = np.hypot(smooth[:, 0], smooth[:, 1])
        turn = norm > 1e-6  # A path that folds back on itself has no mean direction.
        tangents = np.where(turn[:, None], smooth / np.maximum(norm, 1e-6)[:, None], tangents)
    return points, np.column_stack([-tangents[:, 1], tangents[:, 0]])


def sample_strip(gray: np.ndarray, path: SamplePath, half_width: int) -> Strip:
    """Sample lanes one pixel apart up to ``half_width`` pixels on both sides of the path.

    ``gray`` may also be a color image. Only the part near the path is converted,
    so the cost depends on the path length and not on the size of the scan.
    """
    from .ring_detector import to_grayscale

    height, width = gray.shape[:2]
    n_samples = max(2, int(np.ceil(path.total_length_px)) + 1)
    points, normals = _path_frame(path, n_samples, half_width)
    offsets = np.arange(-half_width, half_width + 1, dtype=np.float64)
    values = np.empty((len(offsets), n_samples), dtype=np.float32)
    for start in range(0, n_samples, _CHUNK):
        part = slice(start, min(start + _CHUNK, n_samples))
        x = points[part, 0] + offsets[:, None] * normals[part, 0]
        y = points[part, 1] + offsets[:, None] * normals[part, 1]
        inside = (x >= 0) & (x <= width - 1) & (y >= 0) & (y <= height - 1)
        # cv2.remap cannot address images wider than 32,767 pixels, so crop first.
        left, right = int(max(0, np.floor(x.min()))), int(min(width, np.ceil(x.max()) + 2))
        top, bottom = int(max(0, np.floor(y.min()))), int(min(height, np.ceil(y.max()) + 2))
        crop = to_grayscale(gray[top:bottom, left:right])
        if crop.dtype not in (np.uint8, np.uint16, np.int16, np.float32):
            crop = crop.astype(np.float32)
        sampled = cv2.remap(
            np.ascontiguousarray(crop), (x - left).astype(np.float32), (y - top).astype(np.float32),
            interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE,
        ).astype(np.float32)
        sampled[~inside] = np.nan
        values[:, part] = sampled
    return Strip(values, offsets, path.total_length_px / (n_samples - 1))


def reduce_strip(strip: Strip, factor: int) -> Strip:
    """Average ``factor`` x ``factor`` blocks. Sample ``i`` then stands for ``factor * i + (factor - 1) / 2``."""
    if factor <= 1:
        return strip
    lanes = strip.values.shape[0] // factor * factor
    skip = (strip.values.shape[0] - lanes) // 2
    samples = -(-strip.values.shape[1] // factor) * factor
    block = np.pad(strip.values[skip : skip + lanes], ((0, 0), (0, samples - strip.values.shape[1])), mode="edge")
    block = block.reshape(lanes // factor, factor, samples // factor, factor)
    offsets = strip.offsets[skip : skip + lanes].reshape(-1, factor).mean(1)
    # A block that touches the outside of the image counts as outside.
    return Strip(block.mean(axis=(1, 3)), offsets, strip.spacing * factor)


def _running_mean(values: np.ndarray, reach: int) -> np.ndarray:
    """Mean over ``2 * reach + 1`` samples along the last axis, with edge padding."""
    size = 2 * reach + 1
    return cv2.blur(values, (size, 1), borderType=cv2.BORDER_REPLICATE)


def normalize_lanes(values: np.ndarray, reach: int) -> tuple[np.ndarray, np.ndarray]:
    """Remove slow changes of brightness and contrast along the path.

    Each value is compared with the mean and spread of the surrounding
    ``2 * reach + 1`` samples of all lanes and limited to +/-3, so a crack or a
    pen mark cannot outweigh real boundaries. Returns the normalised lanes (0
    outside the image) and the mask of valid values.
    """
    valid = np.isfinite(values)
    weight = valid.astype(np.float32)
    filled = np.where(valid, values, 0.0).astype(np.float32)
    share = _running_mean(weight.mean(0, keepdims=True), reach)
    share = np.maximum(share, 1e-6)
    level = _running_mean(filled.mean(0, keepdims=True), reach) / share
    # Two passes: the second ignores the outliers that the first one finds.
    spread = np.sqrt(_running_mean((np.where(valid, filled - level, 0.0) ** 2).mean(0, keepdims=True), reach) / share)
    floor = max(1e-6, 0.05 * float(np.median(spread)))
    core = np.where(valid, np.clip(filled - level, -2 * spread, 2 * spread), 0.0)
    level = level + _running_mean(core.mean(0, keepdims=True), reach) / share
    core = np.where(valid, np.clip(filled - level, -2 * spread, 2 * spread), 0.0)
    spread = np.sqrt(_running_mean((core**2).mean(0, keepdims=True), reach) / share)
    scaled = np.clip((filled - level) / np.maximum(spread, floor), -3.0, 3.0)
    return np.where(valid, scaled, 0.0).astype(np.float32), valid


def _derivative_kernel(sigma: float) -> np.ndarray:
    reach = max(2, int(np.ceil(3 * sigma)))
    x = np.arange(-reach, reach + 1, dtype=np.float64)
    kernel = x * np.exp(-0.5 * (x / sigma) ** 2)
    return (kernel / np.abs(kernel).sum()).astype(np.float32)


def _filter_rows(values: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    return cv2.filter2D(values, cv2.CV_32F, kernel[None, :], borderType=cv2.BORDER_REPLICATE)


def shift_rows(values: np.ndarray, shifts: np.ndarray) -> np.ndarray:
    """Read each row at ``index + shift`` with linear interpolation and edge padding.

    ``shifts`` holds one value per row, or one value per row and sample.
    """
    rows, count = values.shape
    shifts = np.asarray(shifts, dtype=np.float32)
    shifts = shifts[:, None] if shifts.ndim == 1 else shifts
    position = np.arange(count, dtype=np.float32) + shifts
    base = np.floor(position)
    share = position - base
    base = base.astype(np.int64)
    first = np.take_along_axis(values, np.clip(base, 0, count - 1), axis=1)
    second = np.take_along_axis(values, np.clip(base + 1, 0, count - 1), axis=1)
    return first + share * (second - first)


def _halve(values: np.ndarray) -> np.ndarray:
    lanes, count = values.shape
    values = np.pad(values, ((0, lanes % 2), (0, count % 2)), mode="edge")
    return 0.25 * (values[::2, ::2] + values[1::2, ::2] + values[::2, 1::2] + values[1::2, 1::2])


def _sheared_means(values: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    """Mean over the lanes for every candidate slope. Shifts are rounded to whole samples."""
    count = values.shape[1]
    reach = int(np.ceil(np.abs(offsets).max() * MAX_SLOPE)) + 1
    padded = np.pad(values, ((0, 0), (reach, reach)), mode="edge")
    means = np.zeros((len(_SLOPES), count), dtype=np.float32)
    for mean, slope in zip(means, _SLOPES, strict=True):
        starts = reach + np.rint(offsets * slope).astype(int)
        for row, start in zip(padded, starts, strict=True):
            mean += row[start : start + count]
    return means / len(values)


def estimate_slope(lanes: np.ndarray, valid: np.ndarray, offsets: np.ndarray, hop: int = 16) -> tuple[np.ndarray, np.ndarray]:
    """Find the tilt of the ring boundaries along the path.

    For each candidate slope the lanes are shifted and averaged. Boundaries stay
    sharp only at the right slope, so the energy of the averaged edge signal has
    its maximum there. Wood rays and scratches along the path have no such
    maximum. The search uses four resolutions, for narrow and wide rings. A
    Viterbi pass keeps the slope smooth along the path.

    ``offsets`` is in samples. Returns the slope for every sample, and the
    agreement of the lanes at that slope: 1 when all lanes show the same edges,
    near 0 when they show unrelated texture.
    """
    count = lanes.shape[1]
    centers = np.arange(0, count + hop - 1, hop)
    kernel = _derivative_kernel(1.5)
    joint, power = [], []
    share = valid.astype(np.float32)
    scale = 1
    for _ in range(4):
        if lanes.shape[0] < 3 or lanes.shape[1] < 16:
            break
        edges = _filter_rows(lanes, kernel)
        at = np.minimum(centers // scale, lanes.shape[1] - 1)
        single = _running_mean((edges**2).mean(0, keepdims=True), 15)[0]
        power.append((single * np.maximum(share.mean(0), 0.05))[at])
        joint.append(_running_mean(_sheared_means(edges, offsets) ** 2, 15)[:, at])
        lanes, share = _halve(lanes), _halve(share)
        offsets = _halve(np.repeat(offsets[:, None], 2, axis=1))[:, 0] / 2
        scale *= 2
    if not joint:
        return np.zeros(count, dtype=np.float32), np.zeros(count)
    # A resolution that shows hardly any edges must not decide: its ratio is noise.
    strength = np.maximum(np.array(power), 1e-9)
    strength = np.maximum(strength, 0.2 * strength.max(0))
    ratio = np.array(joint) / strength[:, None]
    agreement = np.minimum(ratio.max(0), 1.0)
    # Viterbi: total energy minus a cost for each change of slope between neighbouring centers.
    energy = ratio.sum(0) - 0.02 * np.abs(_SLOPES)[:, None]
    cost = 3.0 * np.abs(_SLOPES[:, None] - _SLOPES[None, :])
    back = np.zeros(energy.shape, dtype=np.int64)
    score = energy[:, 0]
    for i in range(1, len(centers)):
        total = score[None, :] - cost
        back[:, i] = total.argmax(1)
        score = total.max(1) + energy[:, i]
    index = np.empty(len(centers), dtype=np.int64)
    index[-1] = int(score.argmax())
    for i in range(len(centers) - 1, 0, -1):
        index[i - 1] = back[index[i], i]
    # The true slope lies between two candidates: take the top of a parabola through three of them.
    place = np.arange(len(centers))
    middle = np.clip(index, 1, len(_SLOPES) - 2)
    low, top, high = energy[middle - 1, place], energy[middle, place], energy[middle + 1, place]
    bend = low - 2.0 * top + high
    shift = np.where(bend < -1e-6, 0.5 * (low - high) / np.minimum(bend, -1e-6), 0.0)
    best = _SLOPES[index] + np.where(index == middle, np.clip(shift, -0.5, 0.5), 0.0) * (_SLOPES[1] - _SLOPES[0])
    samples = np.arange(count)
    slope = np.interp(samples, centers, best).astype(np.float32)
    return _running_mean(slope[None], 2 * hop)[0], np.interp(samples, centers, agreement[index, place])


def align_lanes(values: np.ndarray, offsets: np.ndarray, slope: np.ndarray) -> np.ndarray:
    """Shift the lanes so that a boundary with the given slope lies at the same sample in all of them."""
    return shift_rows(values, offsets[:, None] * slope[None, :])


GROUPS = 8
# The narrowest ring allowed by the caller spans at least this many working samples.
_SAMPLES_PER_NARROWEST_RING = 4.0
_HALF_WIDTH_MM = 1.0
_MAX_HALF_WIDTH = 48  # lanes on each side of the path
_COARSE_DPI, _FINE_DPI, _COARSE_HALF_WIDTH = 200.0, 300.0, 32
_NEAR_REACH, _FAR_REACH = 48, 256


@dataclass
class Straightened:
    """Aligned, normalised view of a path at working resolution."""

    features: np.ndarray  # channels x groups x samples, float32
    slope: np.ndarray  # tangent of the ring tilt at every working sample
    agreement: np.ndarray  # 0 to 1, how well the lanes agree on that tilt
    inside: np.ndarray  # share of lanes inside the image at every sample
    factor: int  # path samples per working sample


def working_factor(dpi: float, min_ring_width_mm: float) -> int:
    """Reduction that keeps the narrowest allowed ring at about 4 samples or more."""
    return max(1, int(min_ring_width_mm * dpi / 25.4 / _SAMPLES_PER_NARROWEST_RING))


def lane_half_width(dpi: float, factor: int) -> int:
    """Lanes on each side of the path, in working samples.

    From 300 DPI on, the band covers 1 mm of wood on each side, because an
    increment core is only 4 to 5 mm wide. Coarser images usually show discs. On
    the development discs 32 lanes gave fewer errors than 8 or 16.
    """
    fine = round(_HALF_WIDTH_MM * max(dpi, _FINE_DPI) / 25.4 / factor)
    return int(round(np.interp(dpi, (_COARSE_DPI, _FINE_DPI), (_COARSE_HALF_WIDTH, min(fine, _MAX_HALF_WIDTH)))))


def straighten(gray: np.ndarray, path: SamplePath, dpi: float, min_ring_width_mm: float) -> Straightened:
    """Sample, normalise and align the lanes around a path, and average them in groups."""
    factor = working_factor(dpi, min_ring_width_mm)
    half = lane_half_width(dpi, factor)
    strip = reduce_strip(sample_strip(gray, path, half * factor + factor // 2), factor)
    return straighten_strip(strip, factor)


def straighten_strip(strip: Strip, factor: int = 1) -> Straightened:
    near, valid = normalize_lanes(strip.values, _NEAR_REACH)
    far, _ = normalize_lanes(strip.values, _FAR_REACH)
    offsets = strip.offsets / strip.spacing
    slope, agreement = estimate_slope(near, valid, offsets)
    near, far = align_lanes(near, offsets, slope), align_lanes(far, offsets, slope)
    weight = align_lanes(valid.astype(np.float32), offsets, slope)
    bounds = np.linspace(0, len(offsets), GROUPS + 1).round().astype(int)
    features = np.zeros((3, GROUPS, near.shape[1]), dtype=np.float32)
    for g, (a, b) in enumerate(zip(bounds[:-1], bounds[1:], strict=True)):
        total = np.maximum(weight[a:b].sum(0), 1e-3)
        mean = near[a:b].sum(0) / total
        features[0, g] = mean
        features[1, g] = far[a:b].sum(0) / total
        features[2, g] = np.sqrt(np.maximum((near[a:b] ** 2).sum(0) / total - mean**2, 0.0))
    return Straightened(features, slope, agreement, weight.mean(0), factor)
