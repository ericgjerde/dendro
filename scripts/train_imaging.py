"""Train the ring boundary networks that ship with Dendro.

    python scripts/train_imaging.py strips --data DIR --out STRIPS
    python scripts/train_imaging.py train --strips STRIPS --out FOLDS --seed 0 --fold 0   # and folds 1 to 3
    python scripts/train_imaging.py train --strips STRIPS --out RUN --seed 0
    python scripts/train_imaging.py train --strips STRIPS --out RUN --seed 1
    python scripts/train_imaging.py train --strips STRIPS --out RUN --seed 2 --steps 12000
    python scripts/train_imaging.py export RUN/all-seed*.npz

``strips`` cuts straightened strips from the development trees at random places, angles
and resolutions. Two thirds of them get cracks, pen marks, blots, noise and uneven light.
It also draws synthetic strips. ``train`` fits one network. With ``--fold K`` it leaves out
a quarter of the trees, and ``validate_imaging.py score --networks FOLDS`` then scores each
development tree with networks that did not see it. ``export`` writes
``src/dendro/imaging/ring_weights.py``. The networks in the package are the three above.

``train`` needs PyTorch. Dendro runs the networks with NumPy, so PyTorch is not one of its
dependencies. Training on a GPU is not exactly repeatable: a new run gives slightly
different weights.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

if __package__:
    from . import validate_imaging as study
else:
    import validate_imaging as study

from dendro.imaging import strip as lanes
from dendro.imaging.path_sampler import SamplePath
from dendro.imaging.ring_network import pack_model

WEIGHTS = study.ROOT / "src/dendro/imaging/ring_weights.py"

# Strips per image, and the range of image scales. A scale of 1 is the stored resolution.
STRIPS_PER_IMAGE = {"urudendro1": 144, "urudendro2": 144, "hardwood": 36, "spruce": 144}
SCALES = {"urudendro1": (0.45, 2.2), "urudendro2": (0.3, 1.6), "hardwood": (0.5, 2.5), "spruce": (0.075, 1.0)}
SYNTHETIC_STRIPS = 1500
# Share of each source in a training batch.
SHARES = {"spruce": 0.34, "hardwood": 0.33, "urudendro1": 0.15, "urudendro2": 0.13, "synthetic": 0.05}
# On the right of the pith a broken piece of this core lies the wrong way round.
TURNED_PIECE = "8002b.5"


# --------------------------------------------------------------------------- strips from annotated wood


def _soft_edge(distance: np.ndarray) -> np.ndarray:
    """1 inside a mark (negative distance from its edge), 0 outside, with a smooth change."""
    return 1 / (1 + np.exp(np.clip(distance, -50, 50)))


def degrade(values: np.ndarray, rng: np.random.Generator, strength: float = 1.0) -> np.ndarray:
    """Change light, contrast and noise of a raw strip, and add cracks, pen marks, scratches and blots."""
    inside = np.isfinite(values)
    v = np.where(inside, values, np.nanmedian(values)).astype(np.float32)
    low, high = np.percentile(v[inside], (1, 99))
    v = np.clip((v - low) / max(high - low, 1e-3), -0.3, 1.5)
    height, count = v.shape
    yy, x = np.mgrid[0:height, 0:count].astype(np.float32)
    y = yy - height / 2
    marks = 0.35 * strength * (1 + count / 3000)

    if rng.random() < 0.5:
        v = np.sign(v) * np.abs(v) ** np.exp(rng.normal(0, 0.35))
    if rng.random() < 0.5:
        wave = np.sin(x / rng.uniform(80, 1500) + rng.uniform(0, 2 * np.pi))
        v = v * (1 + 0.35 * rng.random() * wave) + 0.3 * rng.normal() * y / height
    if rng.random() < 0.35:
        v = cv2.GaussianBlur(v, (0, 0), rng.uniform(0.4, 1.6))
    contrast = float(np.std(v))
    if rng.random() < 0.55:
        noise = rng.normal(0, 1, v.shape).astype(np.float32)
        grain = rng.choice([0, 0.7, 1.5])
        if grain:
            noise = cv2.GaussianBlur(noise, (0, 0), grain)
            noise /= noise.std()
        v = v + noise * contrast * rng.uniform(0.05, 0.6)

    def band(slope: float, wobble: float, width: float, softness: float) -> np.ndarray:
        middle = rng.uniform(0, count) + slope * y
        middle = middle + wobble * np.sin(y[:, :1] / rng.uniform(5, 30) + rng.uniform(0, 6))
        return _soft_edge((np.abs(x - middle) - width / 2) / softness)

    for _ in range(rng.poisson(marks)):  # cracks, dark or filled
        mask = band(rng.normal(0, 0.8), rng.uniform(0, 4), np.exp(rng.uniform(0, 3)), rng.uniform(0.3, 1.2))
        v = v * (1 - mask) + mask * (rng.uniform(-0.4, 0.1) if rng.random() < 0.75 else rng.uniform(1.0, 1.4))
    for _ in range(rng.poisson(marks)):  # pencil or pen lines at any angle, partly across
        mask = band(rng.normal(0, 6), 0.0, rng.uniform(1, 5), 0.5)
        start, stop = np.sort(rng.uniform(-0.7, 0.7, 2)) * height
        mask = mask * ((y > start) & (y < stop))
        v = v * (1 - mask) + mask * rng.uniform(-0.4, 0.3)
    for _ in range(rng.poisson(marks)):  # scratches and rays along the path
        level = rng.uniform(-height / 2, height / 2) + rng.normal(0, 0.08) * (x - rng.uniform(0, count))
        v = v + rng.normal(0, 0.5) * _soft_edge((np.abs(y - level) - rng.uniform(0.5, 3)) / 0.5)
    for _ in range(rng.poisson(0.85 * marks)):  # blots of glue, resin or dirt
        across = (y - rng.uniform(-height / 2, height / 2)) / np.exp(rng.uniform(1, 3))
        along = (x - rng.uniform(0, count)) / np.exp(rng.uniform(1, 3.6))
        mask = _soft_edge((np.hypot(across, along) - 1) / 0.15)
        v = v * (1 - mask) + mask * rng.uniform(-0.3, 1.3)
    if rng.random() < 0.3:
        v = np.round(v * rng.uniform(12, 80)) / 40
    v = v * np.exp(rng.normal(0, 0.5)) * 100 + rng.normal(0, 30)
    return np.where(inside, v, np.nan).astype(np.float32)


def disc_path(rings: list[np.ndarray], centre: np.ndarray, rng: np.random.Generator) -> np.ndarray | None:
    """Random path from the bark towards the pith, often oblique and sometimes with a bend."""
    angle = rng.uniform(0, 2 * np.pi)
    ray = np.stack([centre, centre + 6000 * np.array([np.cos(angle), np.sin(angle)])])
    outer = max((np.max(study.crossings(ray, ring, closed=True), initial=0) for ring in rings), default=0)
    if outer < 40:
        return None
    start = study.point_at(ray, outer * (1 + (rng.uniform(-0.02, 0.06) if rng.random() < 0.6 else 0)))
    inward = centre - start
    if rng.random() < 0.55:
        turn = np.radians(np.clip(rng.normal(0, 18), -45, 45))
        c, s = np.cos(turn), np.sin(turn)
        turned = np.array([c * inward[0] - s * inward[1], s * inward[0] + c * inward[1]])
        end = start + turned * c * rng.uniform(0.8, 0.96)
    else:
        end = start + inward * rng.uniform(0.9, 1.0)
    if rng.random() < 0.25:
        way = end - start
        middle = start + way * rng.uniform(0.25, 0.75) + np.array([-way[1], way[0]]) * rng.normal(0, 0.03)
        return np.array([start, middle, end])
    return np.array([start, end])


def random_path(case: study.Case, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray] | None:
    """Return a path in the stored image and the places where it crosses annotated boundaries."""
    if case.dataset.startswith("urudendro"):
        rings = {(len(c), *c[0], float(c.sum())): c for truth in case.truth for _, c in truth}.values()
        path = disc_path(list(rings), case.paths[0][-1], rng)
        if path is None:
            return None
        places = [p for ring in rings for p in study.crossings(path, ring, closed=True)]
    elif case.dataset == "hardwood":
        top, bottom = rng.uniform(14, 114, 2) if rng.random() < 0.5 else [rng.uniform(14, 114)] * 2
        base = case.paths[0]
        extra = rng.uniform(-6, 14) if rng.random() < 0.5 else 0
        path = np.array([[top, base[0, 1] + extra], [bottom, base[1, 1]]])
        places = [p for _, curve in case.truth[0] for p in study.crossings(path, curve)]
    else:
        number = int(rng.integers(len(case.paths)))
        path = case.paths[number].astype(np.float64)
        if case.image_id == TURNED_PIECE and path[0, 0] > path[-1, 0]:
            return None
        places = [t for t, _ in case.truth[number]]
    return path, np.sort(np.array(places, dtype=np.float64))


def cut_strip(case: study.Case, gray: np.ndarray, clean: bool, rng: np.random.Generator) -> dict | None:
    """Cut one strip at a random scale and find its boundaries in working samples."""
    scale = float(np.exp(rng.uniform(*np.log(SCALES[case.dataset]))))
    found = random_path(case, rng)
    if found is None or len(found[1]) < 3:
        return None
    path, places = found
    path = np.clip(path, 0, np.array(gray.shape[::-1]) - 1.0)
    method = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    image = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=method)
    here = np.clip((path + 0.5) * scale - 0.5, 0, np.array(image.shape[::-1]) - 1.0)
    length = study.arc_length(here)[-1]
    if length < 60:
        return None
    # People state a wrong resolution now and then, so the lanes do not always cover the planned width.
    stated_dpi = case.dpi * scale * np.exp(rng.normal(0, 0.15))
    factor = lanes.working_factor(stated_dpi, 0.1)
    half = lanes.lane_half_width(stated_dpi, factor)
    dense = lanes.sample_strip(image, SamplePath.from_points(here), half * factor + factor // 2)
    if not clean:
        dense.values = degrade(dense.values, rng)
    straight = lanes.straighten_strip(lanes.reduce_strip(dense, factor), factor)
    stretch = length / study.arc_length(path)[-1]
    truth = (places * stretch / dense.spacing - (factor - 1) / 2) / factor
    count = straight.features.shape[2]
    start, stop = 0.0, float(count)
    if case.dataset == "spruce":
        start, stop = 12 * scale / factor, count - 12 * scale / factor
    elif case.dataset == "hardwood":  # Only the clear rings are marked, and none outside the marked span.
        start, stop = truth[0] - 4, truth[-1] + 4
    elif np.hypot(*(path[-1] - case.paths[0][-1])) < 0.1 * np.hypot(*(path[0] - case.paths[0][-1])):
        stop = count - max(6.0, 0.03 * count)  # The smallest outline is the pith.
    return {"x": straight.features, "truth": np.unique(truth), "window": (start, stop)}


def training_cases(dataset: str, data: Path) -> list[study.Case]:
    """Development images. Core runs from 4 mm of wood count here; ``score`` asks for 12 mm."""
    split = study.load_split()
    if dataset != "spruce":
        cases = [case for case in study.LOADERS[dataset](data) if case is not None]
    else:
        parts = {}
        for case in study.spruce(data, min_length_mm=4.0, orient=True):
            edges = sorted(case.extra["edges"], key=lambda e: e.x)
            if split.get((dataset, case.tree)) == "dev" and len(edges) >= study.MIN_BOUNDARIES:
                gray, scale = study.to_gray(case.load()), case.dpi / study.MM_PER_INCH
                step = study.brightness_steps(gray, edges, case.extra["level"], scale)
                parts[dataset, case.image_id] = study.growth_parts(edges, step, gray.shape[1], scale)
        cases = list(study.spruce(data, min_length_mm=4.0, parts=parts))
    return [case for case in cases if split.get((dataset, case.tree)) == "dev"]


# --------------------------------------------------------------------------- synthetic strips


def synthetic_strip(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Draw simple rings, or wood without rings. Return lanes x samples and the boundaries, bark first."""
    count = int(np.exp(rng.uniform(np.log(260), np.log(3000))))
    half = int(rng.integers(12, 49))
    y = np.arange(-half, half + 1.0)
    kind = rng.choice(["conifer", "sawtooth", "band", "line", "porous", "none"], p=[0.34, 0.2, 0.12, 0.1, 0.14, 0.1])
    if kind == "none":
        v = np.full((len(y), count), 0.6)
        if rng.random() < 0.6:
            v = v + 0.3 * np.sin(np.arange(count) / rng.uniform(100, 900) + rng.uniform(0, 6))
        if rng.random() < 0.5:
            texture = cv2.GaussianBlur(rng.normal(0, 1, v.shape).astype(np.float32), (0, 0), rng.uniform(0.8, 6))
            v = v + texture / texture.std() * rng.uniform(0.02, 0.3)
        return (v * 100).astype(np.float32), np.array([])

    plain = rng.random() < 0.35  # even rings without texture
    slope = 0.0 if plain and rng.random() < 0.6 else np.clip(rng.normal(0, 0.35), -1.1, 1.1)
    bend = 0.0 if plain else rng.normal(0, 0.004)
    along = np.arange(count)[None] - (slope * y + bend * y**2 / 2)[:, None]

    mean, spread, memory = np.exp(rng.uniform(np.log(5), np.log(140))), rng.uniform(0, 0.45), rng.uniform(0, 0.8)
    trend = rng.normal(0, 0.5) if rng.random() < 0.5 else 0.0
    widths, state = [], 0.0
    while sum(widths) < count + 3 * mean and len(widths) < 2000:
        state = memory * state + np.sqrt(1 - memory**2) * rng.normal(0, spread)
        widths.append(max(4.0, mean * np.exp(state + trend * sum(widths) / count)))
    width = np.array(widths)
    edges = np.concatenate([[0.0], np.cumsum(width)]) - rng.uniform(0, width[0])
    ring = np.clip(np.searchsorted(edges, along, side="right") - 1, 0, len(width) - 1)
    share = np.clip((along - edges[ring]) / width[ring], 0, 1)  # 0 at the bark side of a ring

    size = len(width)
    strength = (np.ones(size) if plain else np.clip(np.exp(rng.normal(-0.2, 0.5, size)), 0.08, 1.4))[ring]
    late = rng.uniform(0.06, 0.5)
    late = (np.full(size, late) if plain else np.clip(late * np.exp(rng.normal(0, 0.4, size)), 0.03, 0.75))[ring]
    if kind == "conifer":  # dark latewood that fades into the earlywood of the same ring
        dark = np.clip(1 - (share - late) / rng.uniform(0.05, 0.8), 0, 1)
        v = 1 - 0.7 * strength * dark * dark * (3 - 2 * dark)
    elif kind == "sawtooth":
        v = 1 - 0.8 * strength * (1 - share) ** (1 if plain else np.exp(rng.normal(0, 0.4)))
    elif kind == "band":
        v = 1 - 0.7 * strength * np.clip((late - share) / rng.uniform(0.02, 0.3) + 1, 0, 1)
    elif kind == "line":  # thin boundary lines, as in maple and birch
        line = np.exp(-0.5 * ((along - edges[ring]) / rng.uniform(0.6, 1.6)) ** 2)
        v = 0.7 + rng.choice([-1, -1, 1]) * 0.4 * strength * line - 0.08 * (1 - share)
    else:  # rows of large pores in the earlywood
        v = 0.75 - 0.2 * strength * (1 - share)
        early, radius = rng.uniform(0.12, 0.5), rng.uniform(1.0, 5.0)
        number = 2 * int(len(y) * count * rng.uniform(0.01, 0.05) / radius)
        where = rng.integers(0, size, number)
        place = edges[where] + width[where] * (1 - early * rng.beta(1, 1.6, number))
        level = rng.uniform(y[0], y[-1], number)
        place = place + slope * level + bend * level**2 / 2
        pores = np.zeros(v.shape, np.float32)
        for px, py in zip(place, level, strict=True):
            if -5 < px < count + 5:
                centre = (round(px * 8), round((py + half) * 8))
                cv2.circle(pores, centre, round(radius * rng.uniform(0.5, 1.2) * 4), 1.0, -1, cv2.LINE_AA, 3)
        v = v + pores * (-0.5 if rng.random() < 0.75 else 0.4)
    if rng.random() < 0.85:
        v = cv2.GaussianBlur(v.astype(np.float32), (0, 0), sigmaX=rng.uniform(0.25, 1.6), sigmaY=0.3)
    if not plain and rng.random() < 0.7:  # rows of cells and rays along the path
        texture = rng.normal(0, 1, v.shape).astype(np.float32)
        texture = cv2.GaussianBlur(texture, (0, 0), sigmaX=rng.uniform(5, 40), sigmaY=rng.uniform(0.4, 1.5))
        v = v + texture / texture.std() * rng.uniform(0.01, 0.12)
    if not plain and rng.random() < 0.7:
        v = v + rng.normal(0, rng.uniform(0.005, 0.15), v.shape)
    v = v * rng.uniform(40, 220)
    if rng.random() < 0.5:
        v = np.round(v)
    truth = edges[1:]
    return v.astype(np.float32), truth[(truth > 0) & (truth < count - 1)]


# --------------------------------------------------------------------------- strip files


def _write_part(job: tuple) -> list[dict]:
    dataset, part, parts, data, out = job
    cv2.setNumThreads(1)
    items = []

    def save(name: str, strip: dict, tree: str) -> None:
        np.savez(
            out / f"{name}.npz", x=strip["x"].astype(np.float16), truth=strip["truth"].astype(np.float32),
            window=np.array(strip["window"], np.float32),
        )
        items.append({"file": f"{name}.npz", "dataset": dataset, "tree": tree, "rings": len(strip["truth"])})

    if dataset == "synthetic":
        for number in range(part, SYNTHETIC_STRIPS, parts):
            rng = np.random.default_rng(study.seed_of("synthetic", number))
            values, truth = synthetic_strip(rng)
            if rng.random() < 0.35:
                values = degrade(values, rng, 0.7)
            offsets = np.arange(values.shape[0]) - (values.shape[0] - 1) / 2
            straight = lanes.straighten_strip(lanes.Strip(values, offsets, 1.0))
            save(f"synthetic-{number}", {"x": straight.features, "truth": truth, "window": (0, values.shape[1])}, "")
        return items
    for case in training_cases(dataset, data)[part::parts]:
        rng = np.random.default_rng(study.seed_of("strips", dataset, case.image_id))
        gray = study.to_gray(case.load())
        for number in range(STRIPS_PER_IMAGE[dataset]):
            strip = cut_strip(case, gray, clean=number % 3 == 0, rng=rng)
            if strip is not None:
                save(f"{dataset}-{case.image_id}-{number}", strip, case.tree)
    return items


def write_strips(data: Path, out: Path, workers: int) -> None:
    out.mkdir(parents=True)
    jobs = [(d, part, 3 * workers, data, out) for d in SHARES for part in range(3 * workers)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        items = sorted((item for part in pool.map(_write_part, jobs) for item in part), key=lambda i: i["file"])
    (out / "index.json").write_text(json.dumps(items))
    for dataset in SHARES:
        chosen = [i for i in items if i["dataset"] == dataset]
        print(f"{dataset}: {len(chosen)} strips, {sum(i['rings'] for i in chosen)} boundaries")


# --------------------------------------------------------------------------- training batches

CROP, BATCH = 1024, 32
REACH = 8  # samples on each side of a boundary where the network may report it
MOST_BOUNDARIES = 260  # in one crop


class Batches:
    """Random stretches of random strips, stretched and squeezed ring by ring."""

    def __init__(self, folder: Path, fold: int | None, seed: int):
        self.rng = np.random.default_rng(seed)
        folds = study.training_folds()
        self.strips: dict[str, list[tuple]] = {}
        weights: dict[str, list[float]] = {}
        for item in json.loads((folder / "index.json").read_text()):
            if fold is not None and folds.get((item["dataset"], item["tree"])) == fold:
                continue
            with np.load(folder / item["file"]) as stored:
                strip = stored["x"], stored["truth"].astype(np.float64), stored["window"].astype(np.float64)
            self.strips.setdefault(item["dataset"], []).append(strip)
            weights.setdefault(item["dataset"], []).append(max(1, item["rings"]) ** 0.5)
        self.names = sorted(self.strips)
        self.weights = {n: np.array(weights[n]) / sum(weights[n]) for n in self.names}
        self.shares = np.array([SHARES[n] for n in self.names]) / sum(SHARES[n] for n in self.names)

    def draw(self) -> tuple[np.ndarray, ...]:
        return tuple(np.stack(v) for v in zip(*(self._crop() for _ in range(BATCH)), strict=True))

    def _crop(self) -> tuple[np.ndarray, ...]:
        rng = self.rng
        name = self.names[rng.choice(len(self.names), p=self.shares)]
        x, truth, window = self.strips[name][rng.choice(len(self.strips[name]), p=self.weights[name])]
        count = x.shape[2]

        # Change the scale of the whole strip and the width of single rings.
        knots = np.unique(np.concatenate([[0.0], np.clip(truth, 1, count - 2), [count - 1.0]]))
        gaps = np.diff(knots)
        stretch = np.full(len(gaps), np.exp(rng.normal(0, 0.15)))
        if rng.random() < 0.5:
            chosen = rng.random(len(gaps)) < rng.choice([0.1, 0.3, 0.6])
            stretch = stretch * np.where(chosen, np.exp(rng.normal(-0.25, 0.5, len(gaps))), 1)
        stretch = np.maximum(stretch, np.minimum(1, 3.5 / np.maximum(gaps, 1e-3)))  # keep 3.5 samples per ring
        moved = np.concatenate([[0], np.cumsum(gaps * stretch)])
        length = int(moved[-1]) + 1
        start = int(rng.integers(0, max(1, length - CROP + 1))) if length > CROP else 0
        source = np.interp(np.arange(start, min(length, start + CROP), dtype=np.float64), moved, knots)
        base = np.clip(source.astype(int), 0, count - 2)
        share = (source - base).astype(np.float32)
        y = x[:, :, base].astype(np.float32)
        y = y + share * (x[:, :, base + 1].astype(np.float32) - y)
        places = np.interp(truth, knots, moved) - start
        low, high = np.interp(window, knots, moved) - start
        if rng.random() < 0.5:
            y = y[:, ::-1]
        if rng.random() < 0.15:
            y = y.copy()
            y[:, rng.random(y.shape[1]) < 0.3] = 0
        out = np.zeros((*x.shape[:2], CROP), np.float32)
        out[:, :, : y.shape[2]] = y

        # Each boundary may be reported at the samples in ``where``, with a prior weight for each.
        at = np.arange(CROP)
        mask = ((at >= low) & (at < high) & (at < y.shape[2])).astype(np.float32)
        where = np.zeros((MOST_BOUNDARIES, 2 * REACH + 1), np.int64)
        prior = np.full(where.shape, -1e4, np.float32)
        near = np.full(len(places), 20.0)
        if len(places) > 1:
            gaps = np.diff(places)
            near = np.minimum(np.concatenate([[np.inf], gaps]), np.concatenate([gaps, [np.inf]]))
        spans = []
        for place, width in zip(places, near, strict=True):
            if place < -REACH or place > CROP + REACH:
                continue
            half = min(max(1.5, 0.2 * width), 0.45 * width if width > 3.4 else 1.5, REACH)
            first, last = max(0, int(np.ceil(place - half))), min(CROP, int(np.floor(place + half)) + 1)
            if place < half or place + half >= CROP or not mask[int(place)] or len(spans) >= MOST_BOUNDARIES:
                mask[max(0, first - 1) : max(0, last + 1)] = 0  # neither required nor forbidden
            else:
                spans.append((place, width, first, last))
        for number, (place, width, first, last) in enumerate(spans):
            samples = first + np.flatnonzero(mask[first:last])
            where[number, : len(samples)] = samples
            prior[number, : len(samples)] = -0.5 * ((samples - place) / np.clip(0.06 * width, 0.8, 2.5)) ** 2
        return out, mask, where, prior


# --------------------------------------------------------------------------- network


def build_network(stem: int = 16, width: int = 32, levels: int = 7):
    """The PyTorch twin of ``ring_network.RingNetwork``."""
    import torch
    from torch import nn

    class Block(nn.Module):
        def __init__(self, inputs: int, outputs: int, size: int = 5):
            super().__init__()
            self.conv = nn.Conv1d(inputs, outputs, size, padding=size // 2, bias=False)
            self.norm = nn.BatchNorm1d(outputs)
            self.keeps_shape = inputs == outputs

        def forward(self, x):
            y = torch.relu(self.norm(self.conv(x)))
            return x + y if self.keeps_shape else y

        def merged(self) -> tuple[np.ndarray, np.ndarray]:
            """Filters and offsets with the batch normalisation worked in."""
            scale = self.norm.weight.double() / torch.sqrt(self.norm.running_var.double() + self.norm.eps)
            weight = self.conv.weight.double() * scale[:, None, None]
            offset = self.norm.bias.double() - self.norm.running_mean.double() * scale
            return weight.detach().numpy(), offset.detach().numpy()

    class RingNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.stem = nn.ModuleList([Block(3, stem), Block(stem, stem)])
            self.mix = nn.ModuleList([Block(3 * stem, width, 1)])
            self.down = nn.ModuleList([Block(width, width) for _ in range(levels)])
            self.up = nn.ModuleList([Block(width, width) for _ in range(levels - 1)])
            self.head = nn.Conv1d(width, 1, 1)

        def forward(self, x):  # batch x channels x lane groups x samples
            batch, channels, groups, count = x.shape
            y = x.transpose(1, 2).reshape(batch * groups, channels, count)
            for block in self.stem:
                y = block(y)
            y = y.reshape(batch, groups, -1, count)
            y = self.mix[0](torch.cat([y.mean(1), y.amax(1), y.amin(1)], 1))
            kept = []
            for level, block in enumerate(self.down):
                y = block(y)
                if level < levels - 1:
                    kept.append(y)
                    y = nn.functional.avg_pool1d(y, 2)
            for block in self.up:
                y = block(nn.functional.interpolate(y, scale_factor=2, mode="nearest") + kept.pop())
            return self.head(y)[:, 0]

        def arrays(self) -> dict[str, np.ndarray]:
            out = {}
            for name in ("stem", "mix", "down", "up"):
                for number, block in enumerate(getattr(self, name)):
                    out[f"{name}{number}.weight"], out[f"{name}{number}.bias"] = block.merged()
            out["head0.weight"] = self.head.weight.detach().double().numpy()
            out["head0.bias"] = self.head.bias.detach().double().numpy()
            return out

    return RingNet()


def set_loss(torch, log_odds, mask, where, prior):
    """Negative log-likelihood of the annotation, per boundary.

    Every sample reports a boundary with its own probability. Each annotated boundary
    must be reported at one sample near it, and no other sample may report one. The
    output is then a rate: its sum over a stretch of path is the expected ring count.
    """
    log_odds = log_odds.clamp(-15, 15)
    used = prior.amax(2) > -1e3
    reported = log_odds.gather(1, where.flatten(1)).view(where.shape) + prior
    silence = (torch.nn.functional.softplus(log_odds) * mask).sum()
    return (silence - (torch.logsumexp(reported, 2) * used).sum()) / used.sum().clamp(min=1)


def train(folder: Path, out: Path, fold: int | None, seed: int, steps: int, device: str) -> Path:
    import torch

    torch.manual_seed(seed)
    batches = Batches(folder, fold, seed)
    network = build_network().to(device)
    rate = 3e-3
    optimizer = torch.optim.AdamW(network.parameters(), lr=rate, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, rate, total_steps=steps, pct_start=0.1)
    count = sum(p.numel() for p in network.parameters())
    print({n: len(s) for n, s in batches.strips.items()}, f"{count} parameters, PyTorch {torch.__version__}", flush=True)
    begun, total = time.time(), 0.0
    with ThreadPoolExecutor(1) as pool:
        following = pool.submit(batches.draw)
        for step in range(1, steps + 1):
            x, mask, where, prior = (torch.from_numpy(v).to(device) for v in following.result())
            following = pool.submit(batches.draw)
            loss = set_loss(torch, network(x), mask, where, prior)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(network.parameters(), 1.0)
            optimizer.step()
            schedule.step()
            if step % 20 == 0:
                total += float(loss.detach())
            if step % 500 == 0:
                print(f"step {step}, loss {total / 25:.4f}, {time.time() - begun:.0f} s", flush=True)
                total = 0.0
    out.mkdir(parents=True, exist_ok=True)
    target = out / f"{'all' if fold is None else f'fold{fold}'}-seed{seed}.npz"
    np.savez(target, **network.cpu().eval().arrays())
    print("wrote", target)
    return target


def export(files: list[Path], target: Path) -> None:
    networks = []
    for path in files:
        with np.load(path) as stored:
            networks.append({name: stored[name] for name in stored.files})
    text = pack_model(networks)
    lines = "".join(f"    {text[i : i + 100]!r},\n" for i in range(0, len(text), 100))
    head = '"""Weights of the ring boundary networks. Generated by scripts/train_imaging.py; do not edit."""\n'
    target.write_text(f"{head}\nDATA = (\n{lines})\n")
    print(f"{target}: {len(networks)} networks, {len(text)} characters")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    cut = commands.add_parser("strips", help="Cut and draw the training strips")
    cut.add_argument("--data", type=Path, required=True, help="Folder made by fetch_imaging_data.py")
    cut.add_argument("--out", type=Path, required=True, help="New folder for the strips, about 3 GB")
    cut.add_argument("--workers", type=int, default=4)
    fit = commands.add_parser("train", help="Train one network (needs PyTorch)")
    fit.add_argument("--strips", type=Path, required=True)
    fit.add_argument("--out", type=Path, required=True)
    fit.add_argument("--fold", type=int, default=None, choices=range(study.FOLDS), help="Leave out this quarter of the trees")
    fit.add_argument("--seed", type=int, default=0)
    fit.add_argument("--steps", type=int, default=6000)
    fit.add_argument("--device", default="mps", help="PyTorch device: mps, cuda or cpu")
    write = commands.add_parser("export", help="Write trained networks into the package")
    write.add_argument("files", type=Path, nargs="+")
    write.add_argument("--target", type=Path, default=WEIGHTS)
    args = parser.parse_args(argv)
    if args.command == "strips":
        write_strips(args.data, args.out, max(1, min(4, args.workers)))
    elif args.command == "train":
        train(args.strips, args.out, args.fold, args.seed, args.steps, args.device)
    else:
        export(args.files, args.target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
