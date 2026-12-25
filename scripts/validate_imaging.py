"""Measure ring detection against published, human-drawn ring boundaries.

    python scripts/fetch_imaging_data.py DIR                                    # download the images
    python scripts/validate_imaging.py score --data DIR --split heldout --output rows.json
    python scripts/validate_imaging.py score --data DIR --split dev --networks RUN --output rows.json
    python scripts/validate_imaging.py report --rows rows.json --name heldout
    python scripts/validate_imaging.py oblique --data DIR --split heldout
    python scripts/validate_imaging.py whole --data DIR
    python scripts/validate_imaging.py counts --data DIR

``score`` samples radii on annotated discs and cores, runs a detector on each
radius and matches the detections with the annotated boundaries. ``--detector
baseline`` runs the method as released before this study, and ``classical`` the
best method without a network. The networks that ship
with Dendro were trained on the development images, so an honest score of that
split needs networks from cross-validation: ``train_imaging.py train --fold``
writes them, and ``--networks`` reads them. ``report`` writes the tables in
docs/validation/imaging-v1.

``oblique`` checks the angle correction, ``whole`` compares whole spruce cores
with dated human widths, and ``counts`` compares ring totals on whole larch and
pine cores.

``orient`` and ``split`` ran once, before any tuning. ``orient`` finds the pith
in core images from the annotation. ``split`` assigns whole trees to development
or held-out. Images stay in DIR. Only small tables are written.

See docs/imaging-validation.md for the sources, the split and the results.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import sys
import xml.etree.ElementTree as ET
from collections import defaultdict
from collections.abc import Callable, Iterator
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "docs/validation/imaging-v1"
MM_PER_INCH = 25.4

# Sources used for tuning are split by tree. Sources in EXTERNAL are held out whole.
TUNED = ("urudendro1", "urudendro2", "hardwood", "spruce")
EXTERNAL = ("urudendro4", "gleditsia", "sylvestris")
DATASETS = TUNED + EXTERNAL
# This tile core is also whole core 00014023b, which ``whole`` scores. Keep it out of tuning.
ALWAYS_HELD_OUT = {("spruce", "core_id10")}
RADII_PER_DISC = 8
CORE_OFFSETS = (0.35, 0.5, 0.65)
CORE_DPIS = (0, 1200, 600, 300)  # 0 keeps the stored resolution

# A detection counts as correct when it lies within TOLERANCE_SHARE of the
# narrower neighbouring ring, but never less than TOLERANCE_PX pixels or more
# than TOLERANCE_MM millimetres from the annotated boundary.
TOLERANCE_SHARE = 0.25
WIDE_SHARE = 0.5  # Second score: a detection belongs to the nearest ring edge, however it is placed.
TOLERANCE_PX = 3.0
TOLERANCE_MM = 1.0


# --------------------------------------------------------------------------- geometry


def arc_length(points: np.ndarray) -> np.ndarray:
    return np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(points, axis=0).T))])


def crossings(path: np.ndarray, curve: np.ndarray, closed: bool = False) -> np.ndarray:
    """Return the distances along ``path`` where it crosses ``curve``."""
    if closed:
        curve = np.vstack([curve, curve[:1]])
    a, b = path[:-1], path[1:]
    c, d = curve[:-1], curve[1:]
    start = arc_length(path)[:-1]
    found = []
    for p, q, s in zip(a, b, start, strict=True):
        r = q - p
        e = d - c
        denom = r[0] * e[:, 1] - r[1] * e[:, 0]
        ok = np.abs(denom) > 1e-12
        safe = np.where(ok, denom, 1.0)
        w = c - p
        t = (w[:, 0] * e[:, 1] - w[:, 1] * e[:, 0]) / safe
        u = (w[:, 0] * r[1] - w[:, 1] * r[0]) / safe
        hit = ok & (t >= 0) & (t < 1) & (u >= 0) & (u < 1)
        found.extend(s + t[hit] * np.hypot(*r))
    return np.sort(np.asarray(found, dtype=np.float64))


def point_at(path: np.ndarray, distance: float) -> np.ndarray:
    s = arc_length(path)
    return np.array([np.interp(distance, s, path[:, 0]), np.interp(distance, s, path[:, 1])])


def distance_to_curve(point: np.ndarray, curve: np.ndarray) -> float:
    a, b = curve[:-1], curve[1:]
    e = b - a
    length2 = np.maximum((e**2).sum(1), 1e-12)
    t = np.clip(((point - a) * e).sum(1) / length2, 0, 1)
    return float(np.sqrt(((a + t[:, None] * e - point) ** 2).sum(1)).min())


# --------------------------------------------------------------------------- cases


@dataclass
class Case:
    """One annotated image and the radii to measure on it."""

    dataset: str
    image_id: str
    tree: str
    species: str
    dpi: float
    load: Callable[[], np.ndarray]
    paths: list[np.ndarray]
    # Each entry is a list of (distance along path in px, boundary curve or None).
    truth: list[list[tuple[float, np.ndarray | None]]]
    margins: list[tuple[float, float]]  # length to ignore at the bark end and the pith end
    dpis: tuple[int, ...] = (0,)
    pith_known: bool = True
    extra: dict = field(default_factory=dict)


def _read_image(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError(f"could not read {path}")
    return image


def _labelme_polygons(path: Path) -> list[np.ndarray]:
    shapes = json.loads(path.read_text())["shapes"]
    return [np.asarray(s["points"], dtype=np.float64) for s in shapes if len(s["points"]) >= 3]


def seed_of(*parts: object) -> int:
    return int.from_bytes(hashlib.sha256("/".join(map(str, parts)).encode()).digest()[:4], "big")


def _disc_case(
    dataset: str, image_id: str, tree: str, species: str, image: Path, rings: list[np.ndarray],
    pith: tuple[float, float], dpi: float,
) -> Case | None:
    """Radii run from the outermost annotated ring to the pith at evenly spaced angles."""
    if not image.is_file():
        raise FileNotFoundError(image)
    centre = np.asarray(pith, dtype=np.float64)
    offset = seed_of(dataset, image_id) % 360
    span = max(float(np.hypot(*(r - centre).T).max()) for r in rings) * 1.5
    paths, truths, margins = [], [], []
    for k in range(RADII_PER_DISC):
        angle = math.radians(offset + 360.0 * k / RADII_PER_DISC)
        ray = np.stack([centre, centre + span * np.array([math.cos(angle), math.sin(angle)])])
        hits = []
        for ring in rings:
            r = crossings(ray, ring, closed=True)
            if len(r):
                hits.append((float(np.median(r)), ring))
        if len(hits) < 4:
            continue
        outer = max(h[0] for h in hits)
        # A person clicks whole pixels.
        path = np.rint(np.stack([point_at(ray, outer), centre]))
        length = arc_length(path)[-1]
        truth = []
        for _, ring in hits:
            s = crossings(path, ring, closed=True)
            if len(s):
                truth.append((float(np.median(s)), np.vstack([ring, ring[:1]])))
        truth.sort(key=lambda item: item[0])
        paths.append(path)
        truths.append(truth)
        # The outer edge is the path end itself. The smallest outline is the pith.
        margins.append((max(6.0, 0.01 * length), max(12.0, 0.04 * length)))
    if not paths:
        return None
    return Case(dataset, image_id, tree, species, dpi, lambda: _read_image(image), paths, truths, margins)


def _pith_table(path: Path) -> dict[str, tuple[float, float]]:
    with path.open(newline="") as handle:
        rows = list(csv.reader(handle))
    head = [h.strip().lower() for h in rows[0]]
    ix, iy = head.index("cx"), head.index("cy")
    return {r[0].strip().strip('"'): (float(r[ix]), float(r[iy])) for r in rows[1:] if len(r) > iy and r[ix]}


def urudendro1(data: Path) -> Iterator[Case]:
    piths = _pith_table(data / "uru1_zip/pith_location.csv")
    scale = {}
    with (data / "uru1_zip/pixel_millimeter.txt").open(newline="") as handle:
        for row in list(csv.reader(handle))[1:]:
            scale[row[0]] = float(row[3])
    for name in sorted(piths):
        image = data / f"uru1_images/images/{name}.png"
        if not image.is_file():
            image = image.with_suffix(".jpg")
        rings = _labelme_polygons(data / f"uru1_ann/ring_annotations/{name}.json")
        yield _disc_case(
            "urudendro1", name, name[:3], "Pinus taeda", image, rings, piths[name], MM_PER_INCH / scale[name]
        )


# The class letter of UruDendro2 and the size of UruDendro3a discs give only a nominal scale.
_CLASS_DIAMETER_MM = {"A": 375.0, "B": 425.0, "C": 475.0}


def _nominal_disc_dpi(rings: list[np.ndarray], diameter_mm: float) -> float:
    outer = max(rings, key=lambda r: cv2.contourArea(r.astype(np.float32)))
    diameter_px = 2 * math.sqrt(cv2.contourArea(outer.astype(np.float32)) / math.pi)
    return diameter_px / diameter_mm * MM_PER_INCH


def urudendro2(data: Path) -> Iterator[Case]:
    root = data / "urudendro2/UruDendro2"
    piths = _pith_table(root / "pith_location.txt")
    for name in sorted(piths):
        rings = _labelme_polygons(root / f"annotations/annual_rings/{name}.json")
        tree = re.match(r"[ABC]\d+", name).group(0)
        dpi = _nominal_disc_dpi(rings, _CLASS_DIAMETER_MM[name[0]])
        yield _disc_case(
            "urudendro2", name, tree, "Pinus taeda", root / f"images/{name}.jpg", rings, piths[name], dpi
        )


def urudendro4(data: Path) -> Iterator[Case]:
    root = data / "uru4/UruDendro4"
    piths = _pith_table(root / "pith_location.txt")
    for name in sorted(piths):
        rings = _labelme_polygons(root / f"annotations/annual_rings/{name}.json")
        tree = name.rsplit("_", 1)[0]
        dpi = _nominal_disc_dpi(rings, 300.0)
        yield _disc_case(
            "urudendro4", name, tree, "Pinus taeda", root / f"images/{name}.png", rings, piths[name], dpi
        )


def gleditsia(data: Path) -> Iterator[Case]:
    root = data / "uru3a/UruDendro3a"
    piths = _pith_table(root / "pith_location.txt")
    for name in sorted(piths):
        rings = _labelme_polygons(root / f"annotations/annual_rings/{name}.json")
        dpi = _nominal_disc_dpi(rings, 300.0)
        yield _disc_case(
            "gleditsia", name, name.split("_")[0], "Gleditsia triacanthos", root / f"images/{name}.jpg",
            rings, piths[name], dpi,
        )


HARDWOOD_SPECIES = {
    "Ash": "Fraxinus sp.",
    "Basswood": "Tilia americana",
    "Black walnut": "Juglans nigra",
    "Cherry": "Prunus serotina",
    "Hackberry": "Celtis occidentalis",
    "Hard maple": "Acer saccharum",
    "Hickory": "Carya sp.",
    "Red oak": "Quercus rubra",
    "Soft maple": "Acer saccharinum",
    "White oak": "Quercus sp. (white)",
    "Yellow poplar": "Liriodendron tulipifera",
}
RING_POROUS = {"Fraxinus sp.", "Quercus rubra", "Quercus sp. (white)", "Celtis occidentalis"}
SEMI_RING_POROUS = {"Carya sp.", "Juglans nigra"}
DIFFUSE_POROUS = {"Acer saccharum", "Acer saccharinum", "Tilia americana", "Liriodendron tulipifera", "Prunus serotina"}
HARDWOOD_DPI = 180.0  # The authors give no scale. Screw heads in the frame suggest about 7 px/mm.


def hardwood(data: Path) -> Iterator[Case]:
    """Strips 128 px wide from the pith (row 0) past the bark. Only clear ring edges are annotated."""
    root = data / "hardwood/data/train-data"
    images = [e for e in ET.parse(root / "label/annotations.xml").getroot() if e.tag == "image"]
    for element in sorted(images, key=lambda e: e.get("name")):
        _, species, *_ = element.get("name").split("/")
        name = Path(element.get("name")).stem
        image = root / f"image/{name}.jpg"
        if not image.is_file():
            continue
        lines = defaultdict(list)
        for item in element:
            points = np.array([[float(v) for v in p.split(",")] for p in item.get("points").split(";")])
            lines[item.get("label")].append(points[np.argsort(points[:, 0])])
        if len(lines["Ring"]) < 4:
            continue

        def level(points: np.ndarray, x: float) -> float:
            return float(np.interp(x, points[:, 0], points[:, 1]))

        x = 64.0
        rings = sorted(((level(p, x), p) for p in lines["Ring"]), key=lambda item: item[0])
        edge = min((level(p, x) for p in lines["Bark Edge"]), default=rings[-1][0] + 12)
        edge = min(edge, float(element.get("height")) - 1)  # some lines are drawn on the image border
        top = max(0.0, rings[0][0] - 25)
        path = np.rint(np.array([[x, edge], [x, top]]))
        truth = sorted(((path[0, 1] - y, p) for y, p in rings), key=lambda item: item[0])
        # Wood outside the annotated span has rings that nobody marked, so it is not scored.
        length = arc_length(path)[-1]
        margin = (max(8.0, truth[0][0] - TOLERANCE_PX), max(0.0, length - truth[-1][0] - TOLERANCE_PX))
        yield Case(
            "hardwood", name, name.split("-")[0], HARDWOOD_SPECIES[species], HARDWOOD_DPI,
            lambda image=image: _read_image(image), [path], [truth], [margin],
        )


# --------------------------------------------------------------------------- direction of growth in cores

# Many cores run through the pith and on into the opposite radius. A radius must run from bark to pith.
PITH_MARGIN_MM = 2.5  # Not measured on either side of the pith.
MAX_RING_SLOPE = 1.2  # Rings tilted by more than 50 degrees against the core are not measured.
FULL_ARC_RADIUS_MM = 12.5  # Arcs with this radius or less count as much as a clear brightness step.
MIN_BOUNDARIES = 4


@dataclass
class Edge:
    """An annotated boundary of a core, in pixels of the stored image."""

    x: float
    slope: float  # change of x per unit of y
    curvature: float  # second derivative of x(y), positive when the centre of the arc is at larger x


def _edge(points: np.ndarray) -> Edge | None:
    """Fit x(y) with a parabola. ``points`` are (x, y) positions along one boundary."""
    if len(points) < 6:
        return None
    y0 = points[:, 1].mean()
    c, b, a = np.polyfit(points[:, 1] - y0, points[:, 0], 2)
    return Edge(float(a), float(b), float(2 * c))


def _outline_centre(outline: np.ndarray, levels: int = 9) -> np.ndarray:
    """Middle of a closed boundary outline at several heights."""
    closed = np.vstack([outline, outline[:1]])
    a, b = closed[:-1], closed[1:]
    low, high = outline[:, 1].min(), outline[:, 1].max()
    middle = []
    for y in np.linspace(low + 0.06 * (high - low), high - 0.06 * (high - low), levels):
        hit = (a[:, 1] - y) * (b[:, 1] - y) < 0
        if hit.sum() >= 2:
            x = a[hit, 0] + (y - a[hit, 1]) / (b[hit, 1] - a[hit, 1]) * (b[hit, 0] - a[hit, 0])
            middle.append(((x.min() + x.max()) / 2, y))
    return np.array(middle).reshape(-1, 2)


def brightness_steps(gray: np.ndarray, edges: list[Edge], level: np.ndarray, px_per_mm: float) -> np.ndarray:
    """Brightness left of each boundary minus brightness right of it, divided by the median size of the step."""
    x = np.array([e.x for e in edges])
    reach = max(2, round(0.3 * px_per_mm))
    column = np.arange(gray.shape[1])
    rows = np.clip(np.rint(np.interp(column, *level)).astype(int), reach, gray.shape[0] - reach - 1)
    profile = np.mean([gray[rows + d, column] for d in range(-reach, reach + 1)], axis=0)
    gaps = np.diff(x)
    near = np.minimum(np.concatenate([[np.inf], gaps]), np.concatenate([gaps, [np.inf]]))
    step = np.zeros(len(x))
    for i, (centre, narrow) in enumerate(zip(x, near, strict=True)):
        skip, span = max(1, int(0.05 * narrow)), max(3, int(0.3 * min(narrow, 1e6)))
        before = profile[max(0, int(centre) - skip - span) : max(1, int(centre) - skip + 1)]
        after = profile[int(centre) + skip : int(centre) + skip + span + 1]
        if len(before) and len(after):
            step[i] = before.mean() - after.mean()
    return step / max(1e-9, float(np.median(np.abs(step))))


def growth_parts(edges: list[Edge], step: np.ndarray, width: int, px_per_mm: float) -> list[tuple[float, float]]:
    """Return (bark side, pith side) as x positions for each radius in a core image.

    ``edges`` are the annotated boundaries from left to right. Two signs show the
    direction at each one. Conifers have bright earlywood on the bark side of a
    boundary and dark latewood on its pith side (``step`` > 0 means that the pith
    is on the right). And near the pith the arcs bend around it. One change of
    direction is allowed. Only the annotation and the image decide, never a detector.
    """
    x = np.array([e.x for e in edges])
    arc = np.array([e.curvature for e in edges]) * px_per_mm * FULL_ARC_RADIUS_MM
    evidence = 0.5 * np.clip(step, -2, 2) + np.clip(arc, -1, 1)
    before = np.concatenate([[0.0], np.cumsum(evidence)])
    total = before[-1]
    change = 2 * before - total
    k = int(np.argmax(change))
    margin = PITH_MARGIN_MM * px_per_mm
    if change[k] - abs(total) > 4.0:
        pith = (x[k - 1] + x[k]) / 2 if 0 < k < len(x) else x[min(k, len(x) - 1)]
        parts = [(0.0, pith - margin), (float(width - 1), pith + margin)]
    else:
        parts = [(0.0, float(width - 1)) if total >= 0 else (float(width - 1), 0.0)]
    tilt = np.abs([e.slope for e in edges])
    kept = []
    for bark, inner in parts:
        inside = np.flatnonzero((x >= min(bark, inner)) & (x <= max(bark, inner)))
        inside = inside if bark < inner else inside[::-1]
        smooth = np.array([np.median(tilt[inside[max(0, i - 2) : i + 3]]) for i in range(len(inside))])
        steep = np.flatnonzero(smooth > MAX_RING_SLOPE)
        if len(steep):
            inside, inner = inside[: steep[0]], x[inside[steep[0]]]
        if len(inside) >= MIN_BOUNDARIES:
            kept.append((float(bark), float(inner)))
    return kept


def _cut(path: np.ndarray, truth: list[float], bark: float, inner: float) -> tuple[np.ndarray, list[tuple[float, None]]]:
    """Part of a left-to-right path between two x positions, directed from ``bark`` to ``inner``."""
    low, high = sorted((bark, inner))
    s = arc_length(path)
    a, b = np.interp([low, high], path[:, 0], s)
    middle = path[(path[:, 0] > low) & (path[:, 0] < high)]
    piece = np.rint(np.vstack([point_at(path, a), middle, point_at(path, b)]))
    marks = [t - a for t in truth if a <= t <= b]
    if bark > inner:
        piece, marks = piece[::-1], [(b - a) - t for t in reversed(marks)]
    return piece, [(t, None) for t in marks]


def load_parts() -> dict[tuple[str, str], list[tuple[float, float]]]:
    parts = defaultdict(list)
    with (STUDY / "core-radii.csv").open(newline="") as handle:
        for row in csv.DictReader(handle):
            parts[row["dataset"], row["image"]].append((float(row["bark_x"]), float(row["pith_x"])))
    return parts


# --------------------------------------------------------------------------- spruce core tiles

TILE_REDUCTION = 4
TILE_PIXEL_MM = 1.9654e-3


def _tile_runs(tiles: list[dict]) -> list[list[dict]]:
    """Group the tiles of one core into runs without gaps."""
    runs: list[list[dict]] = []
    end = None
    for tile in sorted(tiles, key=lambda t: t["off"]):
        if end is None or tile["off"] > end + 4:
            runs.append([])
        runs[-1].append(tile)
        end = max(end or 0, tile["off"] + tile["w"])
    return runs


def _padding(tile: dict) -> int:
    """Black columns, in stored pixels, that the data set adds on the right of the last tile of a core."""
    filled = np.flatnonzero(_read_image(tile["image"])[:, :, :3].max(axis=(0, 2)) > 8)
    return int(tile["w"] / TILE_REDUCTION - 1 - filled[-1]) if len(filled) else 0


def _stitch(run: list[dict], length: int) -> np.ndarray:
    """Join the tiles of a run. Rounding can leave one empty column between two tiles; fill it from both sides."""
    height = max(t["h"] for t in run) // TILE_REDUCTION + 1
    canvas = np.zeros((height, length // TILE_REDUCTION + 1, 3), np.uint8)
    covered = np.zeros(canvas.shape[1], dtype=bool)
    for tile in run:
        piece = _read_image(tile["image"])
        x = round((tile["off"] - run[0]["off"]) / TILE_REDUCTION)
        piece = piece[:height, : canvas.shape[1] - x, :3]
        canvas[: piece.shape[0], x : x + piece.shape[1]] = piece
        covered[x : x + piece.shape[1]] = True
    for x in np.flatnonzero(~covered):
        left, right = canvas[:, max(0, x - 1)], canvas[:, min(canvas.shape[1] - 1, x + 1)]
        canvas[:, x] = left if x == canvas.shape[1] - 1 else (left.astype(np.uint16) + right) // 2
    return canvas


def _merge_intervals(intervals: list[tuple[float, float, int]]) -> list[tuple[float, float]]:
    """Join the pieces of one boundary that neighbouring tiles share."""
    merged: list[list] = []
    for lo, hi, tile in sorted(intervals):
        for other in reversed(merged):
            overlap = min(hi, other[1]) - max(lo, other[0])
            if tile not in other[2] and overlap > -4 and overlap >= 0.5 * min(hi - lo, other[1] - other[0]) - 4:
                other[0], other[1] = min(lo, other[0]), max(hi, other[1])
                other[2].add(tile)
                break
        else:
            merged.append([lo, hi, {tile}])
    return sorted((lo, hi) for lo, hi, _ in merged)


def spruce(
    data: Path, min_length_mm: float = 12.0, orient: bool = False, parts: dict | None = None
) -> Iterator[Case]:
    """Sanded or cut *Picea abies* cores, rebuilt from adjacent microscope tiles.

    ``parts`` gives the direction of growth in each run. By default it comes from ``core-radii.csv``.
    """
    known = parts if parts is not None else {} if orient else load_parts()
    small = data / "polacek_small"
    annotations = {}
    for part in ("train", "val"):
        source = data / f"polacek_tiles/TrainValDatasets/{part}/via_region_data_transformed.json"
        annotations[part] = json.loads(source.read_text())
    cores = defaultdict(list)
    for part, table in annotations.items():
        for key, value in table.items():
            match = re.match(r"^(\d+)_(.+)\.tif$", value["filename"])
            if not match:
                continue
            core = re.sub(r"[^A-Za-z0-9_.-]", "_", match.group(2))
            offset = int(match.group(1))
            image = small / core / f"{offset:07d}.png"
            if image.is_file():
                width, height = (int(v) for v in value["size"].split("x"))
                cores[core].append(dict(off=offset, w=width, h=height, image=image, regions=value["regions"]))
    for core in sorted(cores):
        short = re.search(r"(core_id\d+|\d{4,}[ab])", core).group(1)
        tree = {"80027b": "8027"}.get(short, short.rstrip("ab"))  # 80027b is written 8027 elsewhere
        for number, run in enumerate(_tile_runs(cores[core])):
            origin = run[0]["off"]
            length = max(t["off"] + t["w"] for t in run) - origin
            padding = _padding(run[-1])
            length -= padding * TILE_REDUCTION if padding > 3 else 0
            if length * TILE_PIXEL_MM < min_length_mm:
                continue
            polygons = []
            for index, tile in enumerate(run):
                regions = tile["regions"]
                for region in regions if isinstance(regions, list) else regions.values():
                    if region["region_attributes"].get("type") != "RingBndy":
                        continue
                    shape = region["shape_attributes"]
                    points = np.column_stack([shape["all_points_x"], shape["all_points_y"]]).astype(np.float64)
                    points[:, 0] += tile["off"] - origin
                    polygons.append((points, index))
            if len(polygons) < 6:
                continue
            tops = np.array([[p[:, 0].mean(), p[:, 1].min(), p[:, 1].max()] for p, _ in polygons])
            name = f"{short}.{number}"
            spans = known.get(("spruce", name), [])
            whole, paths, truths, margins = [], [], [], []
            for share in CORE_OFFSETS:
                xs = np.linspace(0, length - 1, max(2, round(length / 6000) + 1))
                ys = []
                for x in xs:
                    near = np.argsort(np.abs(tops[:, 0] - x))[:9]
                    low, high = np.median(tops[near, 1]), np.median(tops[near, 2])
                    ys.append(low + share * (high - low))
                path = np.column_stack([xs, ys])
                intervals = []
                for points, index in polygons:
                    s = crossings(path, points, closed=True)
                    if len(s) >= 2:
                        intervals.append((s[0], s[-1], index))
                    elif len(s) == 1:  # The outline is cut by the end of the path.
                        inside = s[0] < arc_length(path)[-1] / 2
                        intervals.append((0.0, s[0], index) if inside else (s[0], arc_length(path)[-1], index))
                truth = [(lo + hi) / 2 / TILE_REDUCTION for lo, hi in _merge_intervals(intervals)]
                path = path / TILE_REDUCTION
                whole.append(path)
                for bark, inner in spans:
                    piece, marks = _cut(path, truth, bark, inner)
                    if len(marks) >= MIN_BOUNDARIES:
                        paths.append(piece)
                        truths.append(marks)
                        margins.append((12.0, 12.0))
            extra = {}
            if orient:
                centres = [_outline_centre(p) for p, _ in polygons if np.ptp(p[:, 1]) > 0.2 * max(t["h"] for t in run)]
                extra = {"edges": [e for c in centres if (e := _edge(c / TILE_REDUCTION))], "level": whole[1].T}

            if paths or orient:
                yield Case(
                    "spruce", name, tree, "Picea abies", MM_PER_INCH / (TILE_PIXEL_MM * TILE_REDUCTION),
                    lambda run=run, length=length: _stitch(run, length), paths, truths, margins, CORE_DPIS, extra=extra,
                )


SYLVESTRIS_DPI = 5000.0  # Nominal: the images are resized so that a 5.15 mm core is about 1,000 px high.


def sylvestris(data: Path, orient: bool = False) -> Iterator[Case]:
    """*Pinus sylvestris* cores from a debris-flow site, with drawn boundary masks."""
    known = {} if orient else load_parts()
    root = data / "disturbed/dataset/primary_dataset/1024pxData/dataset_not_normalized"
    for image in sorted(root.glob("*/images/*.png")):
        mask_path = image.parents[1] / "masks" / f"{image.stem}_mask.png"
        mask = _read_image(mask_path) > 0
        mask = mask.any(axis=2) if mask.ndim == 3 else mask
        columns = np.flatnonzero(mask.any(0))
        step = 1500
        xs = np.arange(columns[0], columns[-1] + 1, step, dtype=np.float64)
        xs[-1] = columns[-1]
        ys = []
        for x in xs:
            band = mask[:, max(0, int(x) - step) : int(x) + step]
            count, _, stats, _ = cv2.connectedComponentsWithStats(band.astype(np.uint8))
            tall = stats[1:][stats[1:, cv2.CC_STAT_HEIGHT] > 0.4 * mask.shape[0]] if count > 1 else stats[1:]
            use = tall if len(tall) else stats[1:]
            low = np.median(use[:, cv2.CC_STAT_TOP]) if len(use) else 0
            high = low + np.median(use[:, cv2.CC_STAT_HEIGHT]) if len(use) else mask.shape[0]
            ys.append((low, high))
        ys = np.array(ys)
        spans = known.get(("sylvestris", image.stem), [])
        whole, paths, truths, margins = [], [], [], []
        for share in CORE_OFFSETS:
            path = np.rint(np.column_stack([xs, ys[:, 0] + share * (ys[:, 1] - ys[:, 0])]))
            grid = arc_length(path)
            s = np.arange(0, grid[-1], 0.5)
            px = np.rint(np.interp(s, grid, path[:, 0])).astype(int)
            py = np.rint(np.interp(s, grid, path[:, 1])).astype(int)
            on = np.concatenate([[False], mask[py, px], [False]])
            starts, stops = np.flatnonzero(np.diff(on.astype(int)) == 1), np.flatnonzero(np.diff(on.astype(int)) == -1)
            truth = [float(s[a] + s[b - 1]) / 2 for a, b in zip(starts, stops, strict=True)]
            whole.append(path)
            for bark, inner in spans:
                # The image may extend past the annotated wood.
                bark, inner = np.clip([bark, inner], xs[0], xs[-1])
                piece, marks = _cut(path, truth, bark, inner)
                if len(marks) >= MIN_BOUNDARIES:
                    paths.append(piece)
                    truths.append(marks)
                    margins.append((20.0, 20.0))
        parts = image.stem.split("_")
        extra = {}
        if orient:
            extra = {"edges": _mask_edges(mask, whole[1]), "level": whole[1].T}
        if paths or orient:
            yield Case(
                "sylvestris", image.stem, "_".join(parts[:2]), "Pinus sylvestris", SYLVESTRIS_DPI,
                lambda image=image: _read_image(image), paths, truths, margins, CORE_DPIS, extra=extra,
            )


def _mask_edges(mask: np.ndarray, path: np.ndarray) -> list[Edge]:
    """Follow each drawn line away from the path. Lines can touch, so walk row by row from the crossing."""
    x = np.arange(mask.shape[1])
    level = np.clip(np.rint(np.interp(x, path[:, 0], path[:, 1])).astype(int), 0, mask.shape[0] - 1)
    on = np.concatenate([[False], mask[level, x], [False]]).astype(int)
    edges = []
    for a, b in zip(np.flatnonzero(np.diff(on) == 1), np.flatnonzero(np.diff(on) == -1), strict=True):
        points = []
        for direction in (-1, 1):
            low, high, y = a, b, int(level[(a + b) // 2])
            for _ in range(250):
                y += direction
                if not 0 <= y < mask.shape[0]:
                    break
                run = np.flatnonzero(mask[y, max(0, low - 3) : high + 3]) + max(0, low - 3)
                if len(run) == 0 or np.ptp(run) > 3 * (b - a) + 20:
                    break
                low, high = int(run[0]), int(run[-1]) + 1
                points.append(((low + high - 1) / 2, y))
        if len(points) > 150 and (edge := _edge(np.array(points, dtype=np.float64))):
            edges.append(edge)
    return edges


LOADERS: dict[str, Callable[[Path], Iterator[Case]]] = {
    "urudendro1": urudendro1,
    "urudendro2": urudendro2,
    "urudendro4": urudendro4,
    "gleditsia": gleditsia,
    "hardwood": hardwood,
    "spruce": spruce,
    "sylvestris": sylvestris,
}


def assign_split(trees: dict[tuple[str, str], str]) -> dict[tuple[str, str], str]:
    """Split trees within each source and species: half for development, half held out.

    Trees are ordered by a hash of their name, so nothing about an image or a
    result can influence its side. External sources are held out whole.
    """
    groups = defaultdict(list)
    for (dataset, tree), species in trees.items():
        groups[(dataset, species)].append(tree)
    split = {}
    for (dataset, _), names in groups.items():
        names = sorted(set(names), key=lambda name: hashlib.sha256(f"{dataset}/{name}".encode()).hexdigest())
        for rank, name in enumerate(names):
            if dataset in EXTERNAL:
                split[dataset, name] = "external"
            elif (dataset, name) in ALWAYS_HELD_OUT:
                split[dataset, name] = "heldout"
            else:
                split[dataset, name] = "dev" if rank < (len(names) + 1) // 2 else "heldout"
    return split


def load_split() -> dict[tuple[str, str], str]:
    with (STUDY / "split.csv").open(newline="") as handle:
        return {(row["dataset"], row["tree"]): row["split"] for row in csv.DictReader(handle)}


FOLDS = 4


def training_folds() -> dict[tuple[str, str], int]:
    """Deal the development trees of each source and species out to ``FOLDS`` groups, for cross-validation."""
    groups = defaultdict(list)
    with (STUDY / "split.csv").open(newline="") as handle:
        for row in csv.DictReader(handle):
            if row["split"] == "dev":
                groups[row["dataset"], row["species"]].append(row["tree"])
    folds = {}
    for (dataset, species), names in groups.items():
        # Species with few trees start at different folds, so that the folds get about the same size.
        start = int(hashlib.sha256(species.encode()).hexdigest(), 16)
        names.sort(key=lambda name: hashlib.sha256(f"fold/{dataset}/{name}".encode()).hexdigest())
        folds.update({(dataset, name): (rank + start) % FOLDS for rank, name in enumerate(names)})
    return folds


def load_networks(files: list[Path]):
    """Networks written by ``train_imaging.py train``, rounded as in the package."""
    from dendro.imaging.ring_network import pack_model, unpack_model

    if not files:
        raise FileNotFoundError("no networks for this fold")
    networks = []
    for path in files:
        with np.load(path) as stored:
            networks.append({name: stored[name] for name in stored.files})
    return unpack_model(pack_model(networks))


# --------------------------------------------------------------------------- detectors


def _released_profile(gray: np.ndarray, path: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Path sampling as released at aa02da4: means of 5 x 5 pixels around coordinates cut to whole numbers."""
    distance = arc_length(path)
    count = max(2, int(np.ceil(distance[-1])) + 1)
    share = np.linspace(0, 1, count)
    x, y = (np.trunc(np.interp(share, distance / distance[-1], path[:, k])).astype(np.intp) for k in (0, 1))
    offsets = np.arange(-2, 3)
    columns, rows = (x[:, None] + offsets)[:, None, :], (y[:, None] + offsets)[:, :, None]
    height, width = gray.shape
    valid = (columns >= 0) & (columns < width) & (rows >= 0) & (rows < height)
    values = gray[np.clip(rows, 0, height - 1), np.clip(columns, 0, width - 1)]
    profile = np.where(valid, values, 0).sum(axis=(1, 2), dtype=np.float64) / valid.sum(axis=(1, 2))
    return profile, np.linspace(0.0, distance[-1], count)


def baseline_detector(gray: np.ndarray, path: np.ndarray, dpi: float, **options) -> dict:
    """The detector as released at aa02da4: one threshold relative to the largest gradient.

    This copy does not use the package, so later corrections there cannot move the baseline.
    """
    from scipy.signal import find_peaks

    profile, positions = _released_profile(gray, path)
    size = max(3, min(11, len(profile) // 100))
    size += size % 2 == 0
    padded = np.pad(profile, (size // 2, size - 1 - size // 2), mode="edge")
    slope = np.gradient(np.convolve(padded, np.ones(size) / size, mode="valid"))
    rising, falling = np.maximum(slope, 0.0), np.maximum(-slope, 0.0)

    def steepness(s: np.ndarray) -> float:
        return float((s * s).sum() / s.sum()) if s.sum() > 0 else 0.0

    gradient = falling if steepness(falling) > steepness(rising) else rising
    spacing = float(positions[1]) * MM_PER_INCH / dpi
    cutoff = (1.0 - options.get("sensitivity", 0.5)) * 0.5 + 0.05
    if gradient.max() <= 0:
        return {"positions": np.array([])}
    peaks, _ = find_peaks(
        gradient / gradient.max(), height=cutoff, prominence=cutoff * 0.4,
        distance=max(2, max(2, round(options.get("min_ring_width_mm", 0.1) / spacing))),
    )
    return {"positions": positions[peaks]}


def current_detector(gray: np.ndarray, path: np.ndarray, dpi: float, **options) -> dict:
    from dendro.imaging.ring_detector import detect_rings_in_array

    result = detect_rings_in_array(gray, [tuple(p) for p in path], dpi=dpi, **options)
    return {
        "positions": np.array([b.position for b in result.boundaries]) * arc_length(path)[-1],
        "confidence": np.array([b.confidence for b in result.boundaries]),
        "missed": np.array([i.missed_probability for i in result.intervals]),  # path ends included
        "expected_missed": np.array([i.expected_missed for i in result.intervals]),
        "length": arc_length(path)[-1],
        "corrected_mm": np.asarray(result.ring_widths_perpendicular),
        "direction": result.direction_agrees,
    }


# The best method without a network. It uses the same aligned lanes. A random search on all
# development images (3 x 500 draws, then 220 small changes for each start) found these settings.
CLASSICAL_SCALES = (1.0, 2.0, 4.0, 8.0)
CLASSICAL = {
    "weights": (0.572, 0.152, 0.002, 0.003, 0.010, 0.060, 0.151, 0.050),  # each scale, near and far normalisation
    "reach": 1729,  # samples on each side that set the usual strength of a boundary
    "quantile": 0.995,
    "cut": 0.381,  # accepted strength as a share of the usual one
    "apart": 7,
    "beta": 0.497,  # weight of the prior that neighbouring rings have similar widths
    "cap": 2.774,
}


def brightness_edges(features: np.ndarray) -> np.ndarray:
    """Change from bright to dark at each scale: the mean of the middle four of the eight lane groups."""
    edges = []
    for channel in features[:2]:
        for scale in CLASSICAL_SCALES:
            reach = max(2, math.ceil(3 * scale))
            x = np.arange(-reach, reach + 1.0)
            kernel = -x * np.exp(-0.5 * (x / scale) ** 2)
            kernel = (kernel / np.abs(kernel).sum()).astype(np.float32)[None]
            found = cv2.filter2D(channel, cv2.CV_32F, kernel, borderType=cv2.BORDER_REPLICATE)
            edges.append(np.sort(found, axis=0)[2:6].mean(0))
    return np.stack(edges)


def classical_boundaries(edges: np.ndarray, settings: dict) -> np.ndarray:
    """Pick the best sequence of edges. The second pass prefers rings as wide as their neighbours."""
    from scipy.signal import find_peaks

    strength = np.maximum(np.tensordot(np.asarray(settings["weights"], dtype=np.float32), edges, 1), 0.0)
    count, reach, apart = len(strength), int(settings["reach"]), int(settings["apart"])
    hop = max(1, reach // 4)
    centres = np.minimum(np.arange(0, count + hop - 1, hop), count - 1)
    usual = [np.quantile(strength[max(0, c - reach) : c + reach + 1], settings["quantile"]) for c in centres]
    usual = np.interp(np.arange(count), centres, usual)
    relative = strength / np.maximum(usual, 0.3 * np.median(usual) + 1e-6)
    peaks, _ = find_peaks(np.concatenate([[-1.0], relative, [-1.0]]), distance=apart)
    peaks = peaks[relative[peaks - 1] > 0.25 * settings["cut"]] - 1
    if not len(peaks):
        return peaks
    gain = np.log(relative[peaks] / settings["cut"])
    chosen, width = peaks, None
    for _ in range(2):
        score, back = gain.copy(), np.full(len(peaks), -1)
        for j in range(1, len(peaks)):
            before = slice(max(0, j - 40), j)
            distance = (peaks[j] - peaks[before]).astype(float)
            cost, start = 0.0, 0.0
            if width is not None:
                cost = settings["beta"] * np.minimum(np.log(distance / width[peaks[j]]) ** 2, settings["cap"])
                start = settings["beta"] * settings["cap"]
            total = np.where(distance >= apart, score[before] - cost + gain[j], -np.inf)
            best = int(np.argmax(total))
            if total[best] > gain[j] - start:
                score[j], back[j] = total[best], before.start + best
        j, kept = int(np.argmax(score)), []
        while j >= 0:
            kept.append(j)
            j = back[j]
        chosen = peaks[kept[::-1]]
        if len(chosen) < 4:
            break
        gaps = np.diff(chosen)
        local = [np.median(gaps[max(0, i - 4) : i + 5]) for i in range(len(gaps))]
        width = np.interp(np.arange(count), (chosen[1:] + chosen[:-1]) / 2, local)
    return chosen


def classical_detector(gray: np.ndarray, path: np.ndarray, dpi: float, **options) -> dict:
    from dendro.imaging.path_sampler import SamplePath
    from dendro.imaging.strip import straighten

    strip = straighten(gray, SamplePath.from_points([tuple(p) for p in path]), dpi, 0.1)
    samples = classical_boundaries(brightness_edges(strip.features), CLASSICAL)
    length = arc_length(path)[-1]
    spacing = length / max(1, math.ceil(length))
    return {"positions": np.clip((strip.factor * samples + (strip.factor - 1) / 2) * spacing, 0, length)}


DETECTORS = {"baseline": baseline_detector, "classical": classical_detector, "current": current_detector}


# --------------------------------------------------------------------------- scoring


def tolerance_px(truth: np.ndarray, dpi: float, share: float = TOLERANCE_SHARE) -> np.ndarray:
    """Matching tolerance for each annotated boundary, in pixels of the scored image."""
    if len(truth) < 2:
        return np.full(len(truth), TOLERANCE_PX)
    gaps = np.diff(truth)
    narrower = np.minimum(np.concatenate([[np.inf], gaps]), np.concatenate([gaps, [np.inf]]))
    limit = TOLERANCE_MM * dpi / MM_PER_INCH * share / TOLERANCE_SHARE
    return np.maximum(TOLERANCE_PX, np.minimum(share * narrower, limit))


def match_boundaries(truth: np.ndarray, found: np.ndarray, tolerance: np.ndarray) -> list[tuple[int, int]]:
    """Pair annotated and detected boundaries one to one: most pairs first, then least distance."""
    if len(truth) == 0 or len(found) == 0:
        return []
    distance = np.abs(truth[:, None] - found[None, :])
    allowed = distance <= tolerance[:, None]
    cost = np.where(allowed, distance / tolerance[:, None] - 1e3, 0.0)
    rows, columns = linear_sum_assignment(cost)
    return [(int(r), int(c)) for r, c in zip(rows, columns, strict=True) if allowed[r, c]]


def score_radius(truth: np.ndarray, detection: dict, window: tuple[float, float], dpi: float) -> dict:
    """Compare one radius. Positions outside ``window`` are neither required nor counted."""
    found = np.asarray(detection["positions"], dtype=np.float64)
    pairs = match_boundaries(truth, found, tolerance_px(truth, dpi))
    to_found = dict(pairs)
    to_truth = {c: r for r, c in pairs}
    inside_truth = (truth >= window[0]) & (truth <= window[1])
    inside_found = (found >= window[0]) & (found <= window[1])
    missed = [i for i in range(len(truth)) if inside_truth[i] and i not in to_found]
    false = [j for j in range(len(found)) if inside_found[j] and j not in to_truth]
    hits = [(i, j) for i, j in pairs if inside_truth[i]]
    px_to_mm = MM_PER_INCH / dpi
    widths = []
    for (i, j), (i2, j2) in zip(hits, hits[1:], strict=False):
        if i2 == i + 1 and j2 == j + 1:
            widths.append((float(truth[i2] - truth[i]), float(found[j2] - found[j])))
    widths = np.asarray(widths, dtype=np.float64).reshape(-1, 2)
    offsets = np.array([found[j] - truth[i] for i, j in hits])
    wide = match_boundaries(truth, found, tolerance_px(truth, dpi, WIDE_SHARE))
    wide_truth, wide_found = {i for i, _ in wide}, {j for _, j in wide}
    row = {
        "wide_missed": sum(1 for i in np.flatnonzero(inside_truth) if i not in wide_truth),
        "wide_false": sum(1 for j in np.flatnonzero(inside_found) if j not in wide_found),
        "annotated": int(inside_truth.sum()),
        "detected": int(len(hits) + len(false)),
        "correct": len(hits),
        "missed": len(missed),
        "false": len(false),
        "width_pairs": len(widths),
        "width_abs_mm": float(np.abs(np.diff(widths, axis=1)).sum() * px_to_mm) if len(widths) else 0.0,
        "width_rel": np.abs(np.diff(widths, axis=1)).ravel() / np.maximum(widths[:, 0], 1e-9) if len(widths) else [],
        "offset_px": offsets,
    }
    if "confidence" in detection:
        row["boundary_scores"] = [
            (float(detection["confidence"][j]), int(j in to_truth)) for j in range(len(found)) if inside_found[j]
        ]
        # Pieces between detected boundaries: (stated probability of a missed ring, missed rings).
        # The pieces at the ends of the scored stretch are only partly scored, so they are kept apart.
        edges = np.concatenate([[-np.inf], found, [np.inf]])
        places = truth[missed]
        row["interval_scores"], row["end_scores"] = [], []
        for j, (start, stop) in enumerate(zip(edges[:-1], edges[1:], strict=True)):
            if stop <= window[0] or start >= window[1]:
                continue
            whole = start >= window[0] and stop <= window[1]
            hidden = int(((places > start) & (places < stop)).sum())
            row["interval_scores" if whole else "end_scores"].append((float(detection["missed"][j]), hidden))
        # Expected number of errors. A piece that is only partly scored counts with that share.
        edges = np.concatenate([[0.0], found, [detection["length"]]])
        inside = np.minimum(edges[1:], window[1]) - np.maximum(edges[:-1], window[0])
        share = np.clip(inside, 0.0, None) / np.maximum(np.diff(edges), 1e-9)
        row["stated_errors"] = float(
            sum(1.0 - p for p, _ in row["boundary_scores"]) + np.sum(share * detection["expected_missed"])
        )
    return row


@dataclass
class Job:
    """One share of the images of a source, for one worker process."""

    dataset: str
    side: str
    part: int
    parts: int
    data: Path
    detector: str
    options: dict
    limit: int | None = None
    dpis: tuple[int, ...] | None = None
    networks: Path | None = None  # networks from cross-validation: each tree gets those that did not see it


def _share(job: Job) -> Iterator[tuple[Case, dict]]:
    """Yield the images of a job with the detector options for each. Each worker reads the annotations once."""
    cv2.setNumThreads(1)
    split, folds, models = load_split(), training_folds(), {}
    chosen = (c for c in LOADERS[job.dataset](job.data) if c is not None and split.get((job.dataset, c.tree)) == job.side)
    for number, case in enumerate(chosen):
        if job.limit is not None and number >= job.limit:
            break
        if number % job.parts != job.part:
            continue
        options = dict(job.options)
        if job.networks:
            fold = folds[job.dataset, case.tree]
            if fold not in models:
                models[fold] = load_networks(sorted(job.networks.glob(f"fold{fold}-*.npz")))
            options["model"] = models[fold]
        yield case, options


def _score_part(job: Job) -> list[dict]:
    return [row for case, options in _share(job) for row in score_case(case, job.detector, options, job.dpis)]


def to_gray(image: np.ndarray) -> np.ndarray:
    from dendro.imaging.ring_detector import to_grayscale

    return to_grayscale(image)


def resized(gray: np.ndarray, factor: float) -> np.ndarray:
    if factor == 1.0:
        return gray
    size = (max(1, round(gray.shape[1] * factor)), max(1, round(gray.shape[0] * factor)))
    return cv2.resize(gray, size, interpolation=cv2.INTER_AREA)


@dataclass
class Radius:
    """One radius of a case at one resolution, ready for a detector."""

    number: int
    image: np.ndarray
    path: np.ndarray
    dpi: float
    truth: np.ndarray
    window: tuple[float, float]


def radii(case: Case, gray: np.ndarray, dpi: int) -> Iterator[Radius]:
    """Resize a case to ``dpi`` (0 keeps the stored resolution) and carry paths and boundaries along."""
    factor = dpi / case.dpi if dpi else 1.0
    scaled = resized(gray, factor)
    limit = np.array([scaled.shape[1] - 1, scaled.shape[0] - 1], dtype=np.float64)
    for number, (path, truth, margin) in enumerate(zip(case.paths, case.truth, case.margins, strict=True)):
        # Resizing keeps the image frame fixed, so pixel centres move by half a pixel.
        # Rounding can put an end of the path one pixel outside the image.
        here = np.clip(np.rint((path + 0.5) * factor - 0.5) if factor != 1.0 else path, 0, limit)
        length = arc_length(here)[-1]
        if length < 20:
            continue
        stretch = length / arc_length(path)[-1]
        window = (max(margin[0] * stretch, 4.0), length - max(margin[1] * stretch, 4.0))
        yield Radius(number, scaled, here, case.dpi * factor, np.array([t[0] for t in truth]) * stretch, window)


def score_case(case: Case, detector: str, options: dict, dpis: tuple[int, ...] | None = None) -> list[dict]:
    gray = to_gray(case.load())
    rows = []
    for dpi in dpis or case.dpis:
        if dpi and dpi >= case.dpi:
            continue
        for radius in radii(case, gray, dpi):
            detection = DETECTORS[detector](radius.image, radius.path, radius.dpi, **options)
            row = score_radius(radius.truth, detection, radius.window, radius.dpi)
            row.update(
                dataset=case.dataset, image=case.image_id, tree=case.tree, species=case.species, radius=radius.number,
                dpi=int(dpi) if dpi else 0, actual_dpi=round(radius.dpi, 1),
                length_mm=arc_length(radius.path)[-1] * MM_PER_INCH / radius.dpi,
                mean_ring_px=float(np.diff(radius.truth).mean()) if len(radius.truth) > 1 else float("nan"),
            )
            if "direction" in detection and case.pith_known:
                row["direction"] = detection["direction"]
            rows.append(row)
    return rows


def summarize(rows: list[dict]) -> dict:
    """Totals over radii. Rates of whole radii matter most, because one error shifts every later year."""
    if not rows:
        return {}
    total = {k: sum(r[k] for r in rows) for k in ("annotated", "detected", "correct", "missed", "false", "width_pairs")}
    errors = np.array([r["missed"] + r["false"] for r in rows])
    wide = np.array([r["wide_missed"] + r["wide_false"] for r in rows])
    net = np.array([r["detected"] - r["annotated"] for r in rows])
    relative = np.concatenate([np.asarray(r["width_rel"], dtype=np.float64) for r in rows])
    offsets = np.concatenate([np.asarray(r["offset_px"], dtype=np.float64) for r in rows])
    return {
        "radii": len(rows),
        "images": len({(r["dataset"], r["image"]) for r in rows}),
        "trees": len({(r["dataset"], r["tree"]) for r in rows}),
        **total,
        "recall": total["correct"] / max(1, total["annotated"]),
        "precision": total["correct"] / max(1, total["correct"] + total["false"]),
        "errors_per_100": 100 * (total["missed"] + total["false"]) / max(1, total["annotated"]),
        "net_count_error": float(net.mean()),
        "abs_net_count_error": float(np.abs(net).mean()),
        "zero_errors": float((errors == 0).mean()),
        "at_most_one": float((errors <= 1).mean()),
        "wide_errors_per_100": 100 * float(wide.sum()) / max(1, total["annotated"]),
        "wide_zero_errors": float((wide == 0).mean()),
        "wide_at_most_one": float((wide <= 1).mean()),
        "width_error_mm": sum(r["width_abs_mm"] for r in rows) / max(1, total["width_pairs"]),
        "width_error_median_rel": float(np.median(relative)) if len(relative) else float("nan"),
        "offset_median_px": float(np.median(np.abs(offsets))) if len(offsets) else float("nan"),
    }


HEADLINE = (
    "radii", "annotated", "recall", "precision", "errors_per_100", "wide_errors_per_100", "abs_net_count_error",
    "zero_errors", "at_most_one", "wide_zero_errors", "wide_at_most_one", "width_error_median_rel",
)
PER_IMAGE = (
    "radii", "annotated", "missed", "false", "recall", "precision", "errors_per_100", "net_count_error",
    "abs_net_count_error", "zero_errors", "at_most_one", "width_error_median_rel", "wide_errors_per_100",
)
SHORT = ("radii", "annotated", "recall", "precision", "err/100", "err/100 w", "|net|", "zero", "<=1", "zero w", "<=1 w", "width err")


def print_table(title: str, groups: dict[str, list[dict]]) -> None:
    print(f"\n{title}\n{'group':30s}" + "".join(f"{h:>10s}" for h in SHORT))
    for name, rows in groups.items():
        s = summarize(rows)
        print(f"{name[:30]:30s}" + "".join(
            f"{s[h]:10.3f}" if isinstance(s[h], float) else f"{s[h]:10d}" for h in HEADLINE
        ))


# --------------------------------------------------------------------------- widths on oblique paths

OBLIQUE_DEGREES = (-25.0, 25.0)
MAX_OBLIQUITY_DEGREES = 45.0


def oblique_paths(case: Case) -> Iterator[tuple[float, np.ndarray, list[tuple[float, np.ndarray]]]]:
    """Turn each radius of a disc about its bark end. The angle with the rings then grows from 25 to 45 degrees."""
    for path, truth in zip(case.paths, case.truth, strict=True):
        start, centre = path[0], path[-1]
        length = float(np.hypot(*(centre - start)))
        for degrees in OBLIQUE_DEGREES:
            angle, limit = math.radians(degrees), math.radians(MAX_OBLIQUITY_DEGREES)
            inward = (centre - start) / length
            turned = np.array([
                inward[0] * math.cos(angle) - inward[1] * math.sin(angle),
                inward[0] * math.sin(angle) + inward[1] * math.cos(angle),
            ])
            reach = length * (math.cos(angle) - abs(math.sin(angle)) / math.tan(limit))
            oblique = np.rint(np.stack([start, start + reach * turned]))
            marks = []
            for _, ring in truth:
                hits = crossings(oblique, ring)
                if len(hits):
                    marks.append((float(np.median(hits)), ring))
            marks.sort(key=lambda item: item[0])
            if len(marks) >= MIN_BOUNDARIES:
                yield degrees, oblique, marks


def _oblique_part(job: Job) -> list[dict]:
    """Compare raw and corrected widths with the shortest distance between the annotated rings."""
    rows = []
    for case, options in _share(job):
        gray = to_gray(case.load())
        for degrees, path, marks in oblique_paths(case):
            truth = np.array([m[0] for m in marks])
            length = arc_length(path)[-1]
            window = (max(6.0, 0.01 * length), length - 4.0)
            detection = DETECTORS[job.detector](gray, path, case.dpi, **options)
            row = score_radius(truth, detection, window, case.dpi)
            found = np.asarray(detection["positions"], dtype=np.float64)
            pairs = [p for p in match_boundaries(truth, found, tolerance_px(truth, case.dpi)) if truth[p[0]] >= window[0]]
            widths = []
            for (i, j), (i2, j2) in zip(pairs, pairs[1:], strict=False):
                if i2 == i + 1 and j2 == j + 1:
                    a, b = point_at(path, truth[i]), point_at(path, truth[i2])
                    across = (distance_to_curve(a, marks[i2][1]) + distance_to_curve(b, marks[i][1])) / 2
                    corrected = float(detection["corrected_mm"][j]) * case.dpi / MM_PER_INCH if "corrected_mm" in detection else None
                    widths.append((across, float(found[j2] - found[j]), corrected))
            row.update(
                dataset=case.dataset, image=case.image_id, tree=case.tree, species=case.species, radius=len(rows),
                dpi=0, degrees=degrees, across=widths,
            )
            rows.append(row)
    return rows


def oblique_summary(rows: list[dict]) -> dict:
    """Median ratio to the true width, and median error, before and after the angle correction."""
    out = {}
    groups = defaultdict(list)
    for row in rows:
        groups[row["dataset"]].append(row)
    for name, part in sorted(groups.items()):
        table = np.array([w for r in part for w in r["across"] if w[2] is not None], dtype=np.float64).reshape(-1, 3)
        true, raw, corrected = table.T
        entry = {k: round(v, 4) if isinstance(v, float) else v for k, v in summarize(part).items() if k in HEADLINE}
        if len(true):
            entry |= {
                "widths": len(true),
                "raw_ratio": round(float(np.median(raw / true)), 4),
                "corrected_ratio": round(float(np.median(corrected / true)), 4),
                "raw_total_ratio": round(float(raw.sum() / true.sum()), 4),
                "corrected_total_ratio": round(float(corrected.sum() / true.sum()), 4),
                "raw_error": round(float(np.median(np.abs(raw / true - 1))), 4),
                "corrected_error": round(float(np.median(np.abs(corrected / true - 1))), 4),
            }
        out[name] = entry
    return out


# --------------------------------------------------------------------------- whole cores with dated widths

WHOLE_DPI = MM_PER_INCH / (TILE_PIXEL_MM * TILE_REDUCTION)
SPLIT_COST = 5.0  # one missed or false boundary weighs as much as a width that differs by 46 %
WIDTH_SPREAD = 0.12  # expected difference between two measurements of a ring, as a share
WIDTH_COST_LIMIT = 6.0


def dated_widths(data: Path) -> dict[str, np.ndarray]:
    """Human ring widths in mm for each whole spruce core, youngest ring first."""
    series = defaultdict(dict)
    table = data / "polacek_eval/EvaluationRealWorldData/HumanVsCNNMeasurements.csv"
    for line in table.read_text().splitlines()[1:]:
        core, _, _, _, year, human, _ = (v.strip().strip('"') for v in line.split(","))
        series[core][int(year)] = float(human)
    return {core: np.array([w for _, w in sorted(values.items(), reverse=True)]) for core, values in series.items()}


def align_widths(human: np.ndarray, found: np.ndarray, most: int = 3) -> dict:
    """Align two width series from the bark inwards and count the boundaries that differ.

    One human ring may correspond to several detected ones (false boundaries) and
    the reverse (missed boundaries). Detected rings after the last human ring are
    ignored, because the image continues past the measured wood. ``outside`` is
    the part of ``false`` that lies in the bark or at the outer edge of the
    outermost measured ring. A mark at that edge is right, but it still counts as false.
    """
    a, b = np.concatenate([[0.0], np.cumsum(human)]), np.concatenate([[0.0], np.cumsum(found)])
    n, m = len(human), len(found)
    best = np.full((n + 1, m + 1), np.inf)
    back = np.zeros((n + 1, m + 1, 2), dtype=np.int64)
    best[0] = SPLIT_COST * np.arange(m + 1)  # boundaries before the outermost measured ring
    steps = [(1, 1)] + [(k, 1) for k in range(2, most + 2)] + [(1, k) for k in range(2, most + 2)]
    for i in range(1, n + 1):
        for di, dj in steps:
            if di > i or dj > m:
                continue
            ratio = np.log(np.maximum(b[dj:] - b[:-dj], 1e-6) / max(a[i] - a[i - di], 1e-6))
            cost = np.minimum(0.5 * (ratio / WIDTH_SPREAD) ** 2, WIDTH_COST_LIMIT) + SPLIT_COST * (di + dj - 2)
            total = best[i - di, : m + 1 - dj] + cost
            better = total < best[i, dj:]
            best[i, dj:][better] = total[better]
            back[i, dj:][better] = (di, dj)
    rest = best[:, m] + SPLIT_COST * (n - np.arange(n + 1))  # the detections end before the human series
    i, j = n, int(np.argmin(best[n]))
    if rest.min() < best[n, j]:
        i, j = int(np.argmin(rest)), m
    missed, false, pairs = n - i, 0, []
    while i > 0:
        di, dj = back[i, j]
        missed, false = missed + di - 1, false + dj - 1
        if di == dj == 1:
            pairs.append((i - 1, j - 1))
        i, j = i - di, j - dj
    return {"missed": int(missed), "false": int(false + j), "outside": int(j), "pairs": pairs[::-1]}


def wood_line(gray: np.ndarray, share: float) -> np.ndarray:
    """Straight path from the left end of the wood to its right end. The holder around a core is dark."""
    level = gray.mean(0)
    wood = np.flatnonzero(level > 0.5 * np.median(level))
    y = round(share * (gray.shape[0] - 1))
    return np.array([[wood[0], y], [wood[-1], y]], dtype=np.float64)


def _whole_part(job: tuple) -> list[dict]:
    core, data, detector, options, dpi, human = job
    cv2.setNumThreads(1)
    gray = to_gray(_read_image(data / "polacek_whole" / f"{core}.png"))
    factor = dpi / WHOLE_DPI if dpi else 1.0
    gray, dpi = resized(gray, factor), WHOLE_DPI * factor
    rows = []
    for share in CORE_OFFSETS:
        path = wood_line(gray, share)
        detection = DETECTORS[detector](gray, path, dpi, **options)
        edges = np.concatenate([[0.0], np.asarray(detection["positions"], dtype=np.float64)])
        found = np.diff(edges) * MM_PER_INCH / dpi
        aligned = align_widths(human, found)
        pairs = np.array(aligned["pairs"], dtype=np.int64).reshape(-1, 2)
        x, y = np.log(human[pairs[:, 0]]), np.log(np.maximum(found[pairs[:, 1]], 1e-6))
        rows.append({
            "core": core, "line": share, "dpi": round(dpi), "rings": len(human), "missed": aligned["missed"],
            "false": aligned["false"], "outside": aligned["outside"], "paired": len(pairs),
            "correlation": round(float(np.corrcoef(x, y)[0, 1]), 4) if len(pairs) > 5 else None,
            "width_error": round(float(np.median(np.abs(np.expm1(y - x)))), 4) if len(pairs) else None,
        })
    return rows


# Whole cores with a dated number of rings but without widths: species, rings according to
# NonSpruceCnn.xlsx, and the x position of the pith, read from the image by eye. The source does
# not say where each series ends near the pith, so a difference of a few rings means little.
COUNTED_CORES = {
    "00034004a": ("Larix decidua", 82, 28500),
    "00034004b": ("Larix decidua", 77, 16200),
    "00034012a": ("Larix decidua", 84, 16030),
    "00034012b": ("Larix decidua", 86, 17500),
    "00034050a": ("Larix decidua", 86, 12900),
    "00034060a": ("Larix decidua", 80, 19000),
    "00034060b": ("Larix decidua", 89, 18050),
    "00034064a": ("Larix decidua", 93, 23000),
    "00034064b": ("Larix decidua", 93, 21650),
    "00037029b": ("Larix decidua", 208, 32000),
    "00070040a": ("Pinus sylvestris", 95, 29400),
}

# Beside the pith these cores run along the rings, and wood rays cross the path instead. The x position
# where this starts was read from the marks of the new detector, after the score.
RAYS_FROM = {"00034004a": 25400, "00034004b": 13700, "00037029b": 28400, "00070040a": 26600}


def _counts_part(job: tuple) -> dict:
    core, data, detector, options = job
    cv2.setNumThreads(1)
    species, rings, pith = COUNTED_CORES[core]
    gray = to_gray(_read_image(data / "polacek_other" / f"{core}.png"))
    row = {"core": core, "species": species, "dated_rings": rings}
    for share in CORE_OFFSETS:
        path = wood_line(gray, share)
        path[1, 0] = pith
        detection = DETECTORS[detector](gray, path, WHOLE_DPI, **options)
        marks = path[0, 0] + np.asarray(detection["positions"], dtype=np.float64)
        row[f"found_at_{share}"] = len(marks)
        row[f"before_rays_at_{share}"] = int((marks < RAYS_FROM.get(core, pith)).sum())
        if "confidence" in detection:
            stated = np.sum(1.0 - detection["confidence"]) + np.sum(detection["expected_missed"])
            row[f"stated_errors_at_{share}"] = round(float(stated), 1)
    return row


# --------------------------------------------------------------------------- report

CONFIDENCE_BINS = (0.0, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98, 1.0)
MISSED_BINS = (0.0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0)
REVIEW_RISKS = (0.5, 0.3, 0.2, 0.1, 0.05, 0.02)
STATED_SHARES = (0.0, 0.05, 0.1, 0.2, 0.4, 0.7)  # expected errors per detected boundary
STATED_COUNTS = (0.0, 1.0, 2.0, 4.0, 8.0, 16.0)  # expected errors on the whole path
RATES = ("recall", "precision", "errors_per_100", "wide_errors_per_100", "zero_errors", "at_most_one")


def tree_intervals(rows: list[dict], draws: int = 2000) -> dict[str, list[float]]:
    """95 % intervals of the main rates. Whole trees are drawn, because the radii of one tree are alike."""
    trees = defaultdict(list)
    for row in rows:
        trees[row["dataset"], row["tree"]].append(row)
    if len(trees) < 5:
        return {}
    table = []
    for part in trees.values():
        errors = np.array([r["missed"] + r["false"] for r in part])
        wide = sum(r["wide_missed"] + r["wide_false"] for r in part)
        sums = [sum(r[k] for r in part) for k in ("annotated", "correct", "false")]
        table.append([*sums, errors.sum(), wide, len(part), (errors == 0).sum(), (errors <= 1).sum()])
    drawn = np.random.default_rng(0).integers(0, len(table), (draws, len(table)))
    annotated, correct, false, errors, wide, count, zero, one = np.array(table, dtype=float)[drawn].sum(1).T
    values = (
        correct / annotated, correct / np.maximum(correct + false, 1), 100 * errors / annotated,
        100 * wide / annotated, zero / count, one / count,
    )
    return {k: [round(float(q), 4) for q in np.percentile(v, (2.5, 97.5))] for k, v in zip(RATES, values, strict=True)}


def reliability(pairs: list[tuple[float, float]], bins: tuple[float, ...]) -> dict:
    """Compare stated probabilities with what was found, overall and in bins."""
    stated, real = np.array(pairs, dtype=np.float64).reshape(-1, 2).T
    real = np.minimum(real, 1.0)
    if not len(stated):
        return {"count": 0}
    which = np.clip(np.searchsorted(bins, stated, side="right") - 1, 0, len(bins) - 2)
    table = []
    for k in range(len(bins) - 1):
        inside = which == k
        if inside.any():
            table.append({
                "from": bins[k], "to": bins[k + 1], "count": int(inside.sum()),
                "stated": round(float(stated[inside].mean()), 4), "found": round(float(real[inside].mean()), 4),
            })
    positive, negative = stated[real == 1], stated[real == 0]
    ranks = np.searchsorted(np.sort(negative), positive, "left") + np.searchsorted(np.sort(negative), positive, "right")
    return {
        "count": len(stated),
        "stated": round(float(stated.mean()), 4),
        "found": round(float(real.mean()), 4),
        "calibration_error": round(sum(b["count"] * abs(b["stated"] - b["found"]) for b in table) / len(stated), 4),
        # Probability that a real case is rated above another one: 0.5 is chance, 1 is perfect.
        "ranking": round(float(ranks.mean() / 2 / len(negative)), 4) if len(positive) and len(negative) else None,
        "bins": table,
    }


def review_effect(rows: list[dict]) -> list[dict]:
    """What is left if a person corrects every place whose stated risk reaches a limit."""
    table = []
    annotated = sum(r["annotated"] for r in rows)
    errors = sum(r["missed"] + r["false"] for r in rows)
    for risk in REVIEW_RISKS:
        places, left = 0, []
        for row in rows:
            gaps = row["interval_scores"] + row["end_scores"]
            places += sum(1 - p >= risk for p, _ in row["boundary_scores"]) + sum(p >= risk for p, _ in gaps)
            left.append(
                sum(1 for p, real in row["boundary_scores"] if not real and 1 - p < risk)
                + sum(hidden for p, hidden in gaps if p < risk)
            )
        left = np.array(left)
        table.append({
            "risk": risk,
            "places_per_100_rings": round(100 * places / max(1, annotated), 2),
            "errors_found": round(1 - float(left.sum()) / max(1, errors), 4),
            "errors_per_100_left": round(100 * float(left.sum()) / max(1, annotated), 2),
            "zero_errors_after": round(float((left == 0).mean()), 4),
            "at_most_one_after": round(float((left <= 1).mean()), 4),
        })
    return table


def expected_errors(rows: list[dict]) -> dict:
    """Compare the number of errors that the detector expects on each radius with the number that it made."""
    from scipy.stats import spearmanr

    stated = np.array([r["stated_errors"] for r in rows])
    real = np.array([r["missed"] + r["false"] for r in rows])
    annotated = max(1, sum(r["annotated"] for r in rows))
    varied = len(rows) > 2 and np.ptp(stated) > 0 and np.ptp(real) > 0
    return {
        "stated_per_100": round(100 * float(stated.sum()) / annotated, 2),
        "found_per_100": round(100 * float(real.sum()) / annotated, 2),
        "rank_correlation": round(float(spearmanr(stated, real).statistic), 3) if varied else None,
    }


def radii_by_stated_errors(rows: list[dict], limits: tuple[float, ...], per_boundary: bool) -> list[dict]:
    """Group radii by the number of errors that the detector expects, and count the real errors."""
    stated = [r["stated_errors"] / (max(1, r["detected"]) if per_boundary else 1) for r in rows]
    table = []
    for low, high in zip(limits, (*limits[1:], math.inf), strict=True):
        part = [r for r, s in zip(rows, stated, strict=True) if low <= s < high]
        if part:
            errors = np.array([r["missed"] + r["false"] for r in part])
            annotated = max(1, sum(r["annotated"] for r in part))
            table.append({
                "from": low, "to": high if math.isfinite(high) else None, "radii": len(part),
                "stated_per_100": round(100 * sum(r["stated_errors"] for r in part) / annotated, 2),
                "found_per_100": round(100 * float(errors.sum()) / annotated, 2),
                "zero_errors": round(float((errors == 0).mean()), 4),
                "at_most_one": round(float((errors <= 1).mean()), 4),
            })
    return table


def _wood(species: str) -> str:
    for name, group in (
        ("ring-porous", RING_POROUS | {"Gleditsia triacanthos"}), ("semi-ring-porous", SEMI_RING_POROUS),
        ("diffuse-porous", DIFFUSE_POROUS),
    ):
        if species in group:
            return name
    return "conifer"


def report(rows: list[dict], name: str) -> dict:
    """Write one line per image and a summary with intervals, calibration and review tables."""
    for row in rows:
        row["group"] = f"{row['dataset']} @{row['dpi'] or 'stored'}"
    keys = {
        "all": lambda r: "all sources @stored" if not r["dpi"] else None,
        "source": lambda r: r["group"],
        "wood": lambda r: _wood(r["species"]) if not r["dpi"] else None,
        "species": lambda r: r["species"] if r["dataset"] == "hardwood" else None,
    }
    summary: dict = {}
    for label, key in keys.items():
        groups = defaultdict(list)
        for row in rows:
            if key(row):
                groups[key(row)].append(row)
        print_table(f"{name} by {label}", dict(sorted(groups.items())))
        summary[label] = {}
        for group, part in sorted(groups.items()):
            entry = {k: round(v, 4) if isinstance(v, float) else v for k, v in summarize(part).items()}
            entry["interval_95"] = tree_intervals(part)
            if label != "species" and "boundary_scores" in part[0]:
                entry["boundary_confidence"] = reliability([p for r in part for p in r["boundary_scores"]], CONFIDENCE_BINS)
                entry["missed_probability"] = reliability([p for r in part for p in r["interval_scores"]], MISSED_BINS)
                entry["expected_errors"] = expected_errors(part)
                entry["review"] = review_effect(part)
                entry["by_stated_errors"] = radii_by_stated_errors(part, STATED_SHARES, per_boundary=True)
                entry["by_expected_count"] = radii_by_stated_errors(part, STATED_COUNTS, per_boundary=False)
            summary[label][group] = entry
    images = defaultdict(list)
    for row in rows:
        images[row["dataset"], row["image"], row["tree"], row["species"], row["dpi"]].append(row)
    with (STUDY / f"{name}-images.csv").open("w", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["dataset", "image", "tree", "species", "dpi", *PER_IMAGE])
        for key, part in sorted(images.items()):
            values = summarize(part)
            writer.writerow([*key[:4], key[4] or "stored", *(round(values[c], 4) for c in PER_IMAGE)])
    (STUDY / f"{name}.json").write_text(json.dumps(summary, indent=1) + "\n")
    return summary


def write_table(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    make = commands.add_parser("split", help="Write the development and held-out assignment")
    make.add_argument("--data", type=Path, required=True)
    orient = commands.add_parser("orient", help="Find the pith and the direction of growth in core images")
    orient.add_argument("--data", type=Path, required=True)
    score = commands.add_parser("score", help="Score a detector on annotated radii")
    score.add_argument("--data", type=Path, required=True)
    score.add_argument("--split", choices=("dev", "heldout", "external"), required=True)
    score.add_argument("--detector", choices=sorted(DETECTORS), default="current")
    score.add_argument("--datasets", default=",".join(DATASETS))
    score.add_argument("--sensitivity", type=float, default=0.5)
    score.add_argument("--dpis", default=None, help="Comma-separated DPI values for cores; 0 is the stored resolution")
    score.add_argument("--workers", type=int, default=4)
    score.add_argument("--limit", type=int, default=None, help="Score only this many images per source")
    score.add_argument("--output", type=Path, default=None)
    tilted = commands.add_parser("oblique", help="Check width correction on paths that cross the rings at 25 to 45 degrees")
    tilted.add_argument("--split", choices=("dev", "heldout", "external"), required=True)
    for command in (score, tilted):
        command.add_argument(
            "--networks", type=Path, default=None,
            help="Folder with networks from train_imaging.py train --fold: each development tree is scored "
            "with the networks that did not see it",
        )
    dated = commands.add_parser("whole", help="Count rings on whole spruce cores with dated human widths")
    dated.add_argument("--dpis", default="0,1200", help="Comma-separated DPI values; 0 is the stored resolution")
    counted = commands.add_parser("counts", help="Compare ring totals on whole larch and pine cores")
    for command in (tilted, dated, counted):
        command.add_argument("--data", type=Path, required=True)
        command.add_argument("--detector", choices=sorted(DETECTORS), default="current")
        command.add_argument("--sensitivity", type=float, default=0.5)
        command.add_argument("--workers", type=int, default=4)
        command.add_argument("--output", type=Path, default=None)
    tables = commands.add_parser("report", help="Write the tables for a scored split")
    tables.add_argument("--rows", type=Path, nargs="+", required=True, help="Files written by score --output")
    tables.add_argument("--name", required=True, help="Name of the result files in docs/validation/imaging-v1")
    args = parser.parse_args(argv)

    if args.command == "report":
        report([row for path in args.rows for row in json.loads(path.read_text())], args.name)
        return 0
    if args.command == "orient":
        with (STUDY / "core-radii.csv").open("w", newline="") as handle:
            writer = csv.writer(handle, lineterminator="\n")
            writer.writerow(["dataset", "image", "bark_x", "pith_x"])
            for dataset in ("spruce", "sylvestris"):
                for case in LOADERS[dataset](args.data, orient=True):
                    edges = sorted(case.extra["edges"], key=lambda e: e.x)
                    gray, scale = to_gray(case.load()), case.dpi / MM_PER_INCH
                    step = brightness_steps(gray, edges, case.extra["level"], scale)
                    for bark, inner in growth_parts(edges, step, gray.shape[1], scale):
                        writer.writerow([dataset, case.image_id, round(bark), round(inner)])
        return 0
    if args.command == "split":
        trees = {}
        for dataset in DATASETS:
            for case in LOADERS[dataset](args.data):
                if case is not None:
                    trees[dataset, case.tree] = case.species
        split = assign_split(trees)
        STUDY.mkdir(parents=True, exist_ok=True)
        with (STUDY / "split.csv").open("w", newline="") as handle:
            writer = csv.writer(handle, lineterminator="\n")
            writer.writerow(["dataset", "tree", "species", "split"])
            for (dataset, tree), side in sorted(split.items()):
                writer.writerow([dataset, tree, trees[dataset, tree], side])
        return 0

    if getattr(args, "networks", None) and args.split != "dev":
        parser.error("--networks is for the development split")
    options = {"sensitivity": args.sensitivity}
    parts = max(1, min(4, args.workers))
    if args.command == "oblique":
        discs = ("urudendro1", "urudendro2") if args.split != "external" else ("urudendro4", "gleditsia")
        jobs = [
            Job(dataset, args.split, part, parts, args.data, args.detector, options, networks=args.networks)
            for dataset in discs for part in range(parts)
        ]
        with ProcessPoolExecutor(max_workers=parts) as pool:
            summary = oblique_summary([row for part in pool.map(_oblique_part, jobs) for row in part])
        text = json.dumps(summary, indent=1)
        print(text)
        if args.output:
            args.output.write_text(text + "\n")
        return 0
    if args.command == "counts":
        jobs = [(core, args.data, args.detector, options) for core in COUNTED_CORES]
        with ProcessPoolExecutor(max_workers=parts) as pool:
            rows = list(pool.map(_counts_part, jobs))
        for row in rows:
            print("  ".join(f"{k} {v}" for k, v in row.items()))
        if args.output:
            write_table(args.output, rows)
        return 0
    dpis = tuple(int(v) for v in args.dpis.split(",")) if args.dpis else None
    if args.command == "whole":
        jobs = [
            (core, args.data, args.detector, options, dpi, widths)
            for core, widths in sorted(dated_widths(args.data).items()) for dpi in dpis
        ]
        with ProcessPoolExecutor(max_workers=parts) as pool:
            rows = [row for part in pool.map(_whole_part, jobs) for row in part]
        for dpi in sorted({r["dpi"] for r in rows}):
            part = [r for r in rows if r["dpi"] == dpi]
            errors = np.array([r["missed"] + r["false"] for r in part])
            rings = sum(r["rings"] for r in part)
            print(
                f"{args.detector} at {dpi} DPI: {len({r['core'] for r in part})} cores, {len(part)} lines, {rings} rings, "
                f"{100 * errors.sum() / rings:.1f} errors per 100 rings, {np.mean(errors == 0):.2f} of the lines without error"
            )
        if args.output:
            write_table(args.output, rows)
        return 0
    jobs = [
        Job(dataset, args.split, part, parts, args.data, args.detector, options, args.limit, dpis, args.networks)
        for dataset in args.datasets.split(",") if args.split == "external" or dataset in TUNED
        for part in range(parts)
    ]
    with ProcessPoolExecutor(max_workers=parts) as pool:
        rows = [row for part in pool.map(_score_part, jobs) for row in part]
    groups = defaultdict(list)
    for row in rows:
        groups[f"{row['dataset']} @{row['dpi'] or 'stored'}"].append(row)
    print_table(f"{args.detector} on {args.split}", groups)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(rows, default=lambda v: np.asarray(v).tolist()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
