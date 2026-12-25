"""A synthetic scan of a sanded timber, made from the ring widths of a dated tree.

The rings are curved and uneven. The wood has grain, noise, faint false rings, a
crack and bark. The true ring positions are known, so detection, correction and
dating can be compared with the truth.

Write a scan to a file::

    PYTHONPATH=src python -m tests.workbench_scan timber.tif --dpi 1200 --last-year 1787
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from dendro.reference.tucson_parser import parse_rwl_file

ROOT = Path(__file__).resolve().parents[1]
# Hemlock timbers of a historical house in Vermont. GRH07 has rings from 1568 to 1824.
TIMBERS = ROOT / "data" / "walpole_open_sources" / "noaa" / "vt013.rwl"
MM_PER_INCH = 25.4
INNER_RINGS_MM = (1.6, 1.4, 1.3)  # Rings next to the pith. They are not part of the series.
ANGLE_B = -0.2
OFF_CENTER = 0.22  # The rings are wider on one side of the pith.


@dataclass(frozen=True)
class SyntheticPath:
    points: list[list[int]]  # Pith side first.
    boundaries_px: np.ndarray  # True distance of each ring boundary from the first point.
    crack_px: tuple[float, float] | None  # Where the crack covers the path.


@dataclass(frozen=True)
class SyntheticScan:
    image: np.ndarray  # 16-bit, one channel or BGR.
    dpi: int
    widths_mm: np.ndarray
    path_a: SyntheticPath
    path_b: SyntheticPath
    crack_rings: list[int]  # Rings of path A that the crack touches. The oldest ring is 1.


def real_widths(last_year: int, *, first_year: int = 0, timber: str = "GRH07") -> np.ndarray:
    """Ring widths in mm of a dated timber, ending in ``last_year``."""
    series = parse_rwl_file(TIMBERS).series
    item = next(item for item in (series.values() if isinstance(series, dict) else series) if item.series_id == timber)
    widths, years = np.asarray(item.values, dtype=float), np.asarray(item.years)
    # The file states thousandths of a millimeter. Accept a parser that converts them.
    widths = widths / 1000 if np.nanmean(widths) > 20 else widths
    return widths[(years <= last_year) & (years >= first_year)]


def make_scan(
    widths_mm: np.ndarray,
    *,
    dpi: int = 1200,
    height: int = 2600,
    color: bool = True,
    crack_ring: int | None = None,
    pinched_ring: int | None = None,
    seed: int = 7,
) -> SyntheticScan:
    """Draw a timber. ``pinched_ring`` is absent on path B, and ``crack_ring`` is cracked on path A."""
    rng = np.random.default_rng(seed)
    px_per_mm = dpi / MM_PER_INCH
    widths = np.concatenate([INNER_RINGS_MM, widths_mm]) * px_per_mm
    pith_x, pith_y = round(4 * px_per_mm), round(height * 0.62)

    # Ring boundaries for each direction from the pith. Path A runs at angle 0, where every factor is 1.
    longest = widths.sum()
    reach = longest * 1.3 + 6 * px_per_mm
    angles = np.linspace(-np.pi, np.pi, min(2401, 401 + round(longest / 2)))
    uneven = rng.normal(0, (0.17, 0.09), size=(len(widths), 2))
    factors = _shape(angles) + uneven[:, :1] * np.sin(2 * angles) + uneven[:, 1:] * np.sin(3 * angles)
    if pinched_ring is not None:
        ring = len(INNER_RINGS_MM) + pinched_ring - 1
        factors[ring] *= 1 - np.exp(-(((angles - ANGLE_B) / 0.07) ** 2))
        factors[ring, np.argmin(np.abs(angles - ANGLE_B))] = 0
    edges = np.vstack([np.zeros(len(angles)), np.cumsum(widths[:, None] * np.clip(factors, 0, None), axis=0)])

    dark, bark = _polar_wood(edges, angles, reach, px_per_mm, rng)
    width = round(pith_x + longest + 7 * px_per_mm)
    image = _to_scan(dark, bark, angles, (pith_x, pith_y), (width, height), px_per_mm, color, rng)

    first = len(INNER_RINGS_MM)
    path_a = _true_path(edges[first:], angles, 0.0, (pith_x, pith_y))
    path_b = _true_path(edges[first:], angles, ANGLE_B, (pith_x, pith_y))
    cracked: list[int] = []
    if crack_ring is not None:
        inner, outer = path_a.boundaries_px[crack_ring - 1 : crack_ring + 1]
        centre = path_a.points[0][0] + inner + 0.75 * (outer - inner)
        half = max(4.0, 0.35 * px_per_mm / 2)
        _draw_crack(image, centre, pith_y, half, rng)
        span = (centre - half - path_a.points[0][0], centre + half - path_a.points[0][0])
        path_a = SyntheticPath(path_a.points, path_a.boundaries_px, span)
        limits = path_a.boundaries_px
        cracked = [ring for ring in range(1, len(limits)) if limits[ring - 1] < span[1] and limits[ring] > span[0]]
    return SyntheticScan(image, dpi, np.asarray(widths_mm), path_a, path_b, cracked)


def write_scan(path: Path, scan: SyntheticScan, *, compression: str | None = None) -> Path:
    """Write a TIFF with its resolution. ``dpi`` 0 leaves the resolution out."""
    if scan.image.ndim == 2:
        options = {"dpi": (scan.dpi, scan.dpi)} if scan.dpi else {}
        Image.fromarray(scan.image).save(path, compression=compression, **options)
        return path
    # Pillow cannot write 16-bit color, so OpenCV does.
    tags = [cv2.IMWRITE_TIFF_COMPRESSION, 5 if compression else 1]
    if scan.dpi:
        tags += [
            cv2.IMWRITE_TIFF_RESUNIT, 2,
            cv2.IMWRITE_TIFF_XDPI, scan.dpi,
            cv2.IMWRITE_TIFF_YDPI, scan.dpi,
        ]  # fmt: skip
    if not cv2.imwrite(str(path), scan.image, tags):
        raise OSError(f"could not write {path}")
    return path


def _shape(angles: np.ndarray) -> np.ndarray:
    """Width of the rings by direction, beside the direction of path A."""
    return 1 - OFF_CENTER * np.sin(angles)


def _polar_wood(
    edges: np.ndarray, angles: np.ndarray, reach: float, px_per_mm: float, rng: np.random.Generator
):
    """Darkness of the wood and a bark mask, by direction and distance from the pith.

    The distance is divided by ``_shape``. Rings then lie at almost the same distance in every
    direction, so the lookup between two directions keeps slanted ring edges smooth.
    """
    distances = np.arange(math.ceil(reach / (1 - OFF_CENTER)), dtype=np.float32)
    count = len(edges) - 1
    latewood = rng.uniform(0.62, 1.0, count)
    false_ring = np.where(rng.random(count) < 0.06, rng.uniform(0.2, 0.42, count), 0.0)
    dark = np.empty((edges.shape[1], len(distances)), dtype=np.float32)
    bark = np.zeros_like(dark)
    rough = np.convolve(rng.normal(0, 1, edges.shape[1] + 24), np.ones(25) / 25, mode="valid") * 2
    for index in range(edges.shape[1]):
        limits, radii = edges[:, index], distances * _shape(angles[index])
        ring = np.clip(np.searchsorted(limits, radii, side="right") - 1, 0, count - 1)
        span = np.maximum(limits[ring + 1] - limits[ring], 1e-3)
        share = np.clip((radii - limits[ring]) / span, 0, 1)
        dark[index] = latewood[ring] * np.clip((share - 0.42) / 0.42, 0, 1) ** 1.4
        dark[index] += false_ring[ring] * np.exp(-(((share - 0.36) / 0.07) ** 2))
        # The sapwood is a little lighter than the heartwood.
        dark[index] += 0.07 * (radii < limits[max(0, count - 24)])
        bark_width = px_per_mm * (1.9 + 0.5 * rough[index])
        bark[index] = np.where(radii < limits[-1], 0, np.where(radii < limits[-1] + bark_width, 1, 2))
    # Rays: short streaks that run outward.
    rays = rng.normal(0, 1, size=(dark.shape[0], max(2, len(distances) // 40))).astype(np.float32)
    dark += 0.035 * cv2.resize(rays, (dark.shape[1], dark.shape[0]), interpolation=cv2.INTER_LINEAR)
    return dark, bark


def _to_scan(dark, bark, angles, pith, size, px_per_mm, color, rng) -> np.ndarray:
    """Turn the polar picture into a flat scan, a band of rows at a time."""
    width, height = size
    early, late = np.array([0.50, 0.71, 0.87]), np.array([0.17, 0.30, 0.47])  # Blue, green, red.
    background, bark_color = np.array([0.90, 0.90, 0.89]), np.array([0.13, 0.17, 0.22])
    weights = np.array([0.114, 0.587, 0.299])
    channels = 3 if color else 1
    if not color:
        early, late, background, bark_color = (np.array([value @ weights]) for value in (early, late, background, bark_color))
    image = np.empty((height, width, channels), dtype=np.uint16)
    margin = 1.6 * px_per_mm
    stain = cv2.resize(
        rng.normal(0, 1, size=(max(2, height // 400), max(2, width // 400))).astype(np.float32),
        (width, height),
        interpolation=cv2.INTER_CUBIC,
    )
    scale = (len(angles) - 1) / (angles[-1] - angles[0])
    x = np.arange(width, dtype=np.float32) - pith[0]
    for top in range(0, height, 512):
        rows = np.arange(top, min(height, top + 512), dtype=np.float32)
        y = (rows - pith[1])[:, None]
        direction = np.arctan2(y, x[None, :])
        radius = (np.hypot(x[None, :], y) / _shape(direction)).astype(np.float32)
        angle = ((direction - angles[0]) * scale).astype(np.float32)
        shade = _polar_lookup(dark, radius, angle, cv2.INTER_LINEAR)
        kind = _polar_lookup(bark, radius, angle, cv2.INTER_NEAREST)
        shade = np.clip(shade + 0.05 * stain[top : top + len(rows)], 0, 1.15)[..., None]
        block = early + (late - early) * shade
        rough = rng.normal(0, 0.045, size=block.shape[:2])[..., None]
        block = np.where((kind == 1)[..., None], bark_color + rough, block)
        outside = (kind == 2) | (rows[:, None] < margin) | (rows[:, None] > height - margin) | (x[None, :] < margin - pith[0])
        block = np.where(outside[..., None], background, block)
        noise = rng.normal(0, 0.011, size=block.shape)
        image[top : top + len(rows)] = np.clip((0.04 + 0.86 * block + noise) * 65535, 0, 65535).astype(np.uint16)
    return image if color else image[..., 0]


def _polar_lookup(polar: np.ndarray, radius: np.ndarray, angle: np.ndarray, method: int) -> np.ndarray:
    """``cv2.remap`` for pictures wider than its limit of 32,767 columns."""
    if polar.shape[1] < 32_000:
        return cv2.remap(polar, radius, angle, method, borderMode=cv2.BORDER_REPLICATE)
    result = np.empty_like(radius)
    for left in range(0, polar.shape[1], 30_000):
        inside = (radius >= left) & (radius < left + 30_000)
        part = polar[:, left : left + 30_001]
        found = cv2.remap(part, radius - left, angle, method, borderMode=cv2.BORDER_REPLICATE)
        result[inside] = found[inside]
    return result


def _true_path(edges: np.ndarray, angles: np.ndarray, angle: float, pith: tuple[int, int]) -> SyntheticPath:
    """A path that starts just inside the first ring and ends at the outer edge of the last one."""
    distances = np.array([np.interp(angle, angles, row) for row in edges])
    start = max(0.0, distances[0] - 12)
    points = [
        [round(pith[0] + radius * math.cos(angle)), round(pith[1] + radius * math.sin(angle))]
        for radius in (start, distances[-1])
    ]
    length = math.dist(*points)
    positions = (distances - start) * length / (distances[-1] - start)
    return SyntheticPath(points, np.clip(positions, 0, length), None)


def _draw_crack(image: np.ndarray, x: float, y: int, half: float, rng: np.random.Generator) -> None:
    """A dark, uneven crack that crosses path A at ``x``."""
    height = image.shape[0]
    rows = np.arange(round(height * 0.3), round(height * 0.86))
    wander = np.convolve(rng.normal(0, 1, len(rows) + 60), np.ones(61) / 61, mode="valid") * half * 5
    wander += 0.12 * (rows - y)
    wander -= wander[np.argmin(np.abs(rows - y))]
    fade = np.clip(np.minimum(rows - rows[0], rows[-1] - rows) / (0.1 * height), 0, 1)
    columns = np.arange(image.shape[1])
    for row, shift, size in zip(rows, wander, fade * half):
        cover = np.clip(size - np.abs(columns - x - shift) + 0.5, 0, 1)
        touched = np.flatnonzero(cover)
        if len(touched):
            share = cover[touched].reshape(-1, *([1] * (image.ndim - 2)))
            image[row, touched] = image[row, touched] * (1 - share) + 3400 * share


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output", type=Path)
    parser.add_argument("--dpi", type=int, default=1200)
    parser.add_argument("--height", type=int, default=2600, help="height of the scan in pixels")
    parser.add_argument("--first-year", type=int, default=0)
    parser.add_argument("--last-year", type=int, default=1787)
    parser.add_argument("--crack-ring", type=int, default=88)
    parser.add_argument("--pinched-ring", type=int, default=141)
    parser.add_argument("--gray", action="store_true")
    options = parser.parse_args()
    widths = real_widths(options.last_year, first_year=options.first_year)
    scan = make_scan(
        widths,
        dpi=options.dpi,
        height=options.height,
        color=not options.gray,
        crack_ring=options.crack_ring,
        pinched_ring=options.pinched_ring,
    )
    write_scan(options.output, scan)
    height, width = scan.image.shape[:2]
    print(f"{options.output}: {width} x {height} pixels, {len(widths)} rings, last ring {options.last_year}")
    print(f"path A {scan.path_a.points}, path B {scan.path_b.points}, crack in rings {scan.crack_rings}")


if __name__ == "__main__":
    main()
