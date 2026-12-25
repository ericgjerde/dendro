"""Measure the speed and memory of scan-path sampling and ring detection on synthetic 16-bit scans.

Two workloads are available. The default one compares the original and current scan-path samplers.

Example (using the review archive as the baseline):

    PYTHONPATH=src python scripts/benchmark_imaging.py \
        --baseline-root /path/to/dendrochronology-archive \
        --path-length 16384 --repeats 7

The baseline worker imports the archived ``ring_detector._sample_path`` while
the current worker imports ``path_sampler.sample_along_path``. Each runs in a
fresh process with the same interpreter and a deterministic synthetic scan.
Only the sampling call is timed; image creation and imports are excluded.

``--scan FILE`` measures ``detect_rings`` on a large file instead:

    PYTHONPATH=src python scripts/benchmark_imaging.py --scan /tmp/large-scan.tif

It writes a 20,000 x 8,000 pixel scan to FILE unless the file exists, and keeps it. Fresh
processes then detect rings on a path across the whole width ("detect"), do the same with
separate times for decoding and detection ("steps"), and convert the scan for display
("display"). With ``--baseline-root`` the archived code runs on the same file.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import subprocess
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SEED = 20261211
SAMPLE_WIDTH = 5
DPI = 2400


def _make_scan(path_length: int, height: int) -> np.ndarray:
    """Create a deterministic, low-range 16-bit scan with ring-like bands."""
    rng = np.random.default_rng(SEED)
    x = np.arange(path_length, dtype=np.uint32)
    ring_period = 96
    signal = 24_000 - (x % ring_period) * 1_200 // ring_period
    row_noise = rng.integers(-80, 81, size=(height, path_length), dtype=np.int16)
    return np.clip(signal[None, :] + row_noise, 0, 65_535).astype(np.uint16)


def _worker(mode: str, path_length: int, height: int, repeats: int) -> dict[str, object]:
    if mode == "baseline":
        from dendro.imaging.ring_detector import _sample_path

        def sample(image, points):
            return _sample_path(image, points, sample_width=SAMPLE_WIDTH)[0]
    else:
        from dendro.imaging.path_sampler import sample_along_path

        def sample(image, points):
            return sample_along_path(image, points, dpi=DPI, sample_width=SAMPLE_WIDTH).intensities

    image = _make_scan(path_length, height)
    path_points = [(0, height // 2), (path_length - 1, height // 2)]

    # One unmeasured warm-up gives imports and initial allocator work a chance
    # to settle. The archive and current code share the same process settings.
    profile = sample(image, path_points)
    timings = []
    for _ in range(repeats):
        started = perf_counter()
        profile = sample(image, path_points)
        timings.append(perf_counter() - started)

    median_seconds = statistics.median(timings)
    return {
        "mode": mode,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "image_shape": list(image.shape),
        "image_dtype": str(image.dtype),
        "path_length_px": path_length - 1,
        "profile_samples": int(profile.size),
        "warmups": 1,
        "repeats": repeats,
        "median_seconds": median_seconds,
        "samples_per_second": profile.size / median_seconds,
        "profile_min": float(np.min(profile)),
        "profile_max": float(np.max(profile)),
    }


def _write_scan(path: Path, width: int, height: int, channels: int) -> None:
    """Write rings of 0.4 to 3 mm at 1200 DPI, with the bark on the left, noise and one crack."""
    import cv2

    rng = np.random.default_rng(SEED)
    edges = np.cumsum(rng.uniform(19, 142, width // 19))
    ring = np.searchsorted(edges, np.arange(width), side="right")
    left = np.concatenate([[0.0], edges])[ring]
    share = (np.arange(width) - left) / (edges[ring] - left)
    line = 18_000 + 24_000 * np.clip(share / 0.6, 0, 1)  # dark latewood first, then brighter earlywood
    line[width // 3 : width // 3 + 12] = 2_000
    image = np.empty((height, width), dtype=np.uint16)
    for row in range(0, height, 500):
        block = line + rng.normal(0, 900, (min(500, height - row), width))
        image[row : row + 500] = np.clip(block, 0, 65_535)
    if channels > 1:
        image = np.repeat(image[:, :, None], channels, axis=2)
    if not cv2.imwrite(str(path), image):
        raise SystemExit(f"could not write {path}")


def _peak_megabytes() -> float:
    import resource

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / (1e6 if sys.platform == "darwin" else 1e3)


def _scan_worker(mode: str, scan: Path) -> dict[str, object]:
    """Time one task on a scan file: "detect", "steps" or "display"."""
    from dendro.imaging import ring_detector

    report: dict[str, object] = {"task": mode, "megabytes_after_import": round(_peak_megabytes())}
    from PIL.TiffImagePlugin import TiffImageFile

    with TiffImageFile(scan) as header:
        width, height = header.size
    path_points = [(0, round(0.4 * height)), (width - 1, round(0.6 * height))]
    started = perf_counter()
    if mode == "display":
        image = ring_detector.load_image(scan)
        started = perf_counter()
        ring_detector.to_display_image(image)
        return report | {"display_seconds": round(perf_counter() - started, 3), "peak_megabytes": round(_peak_megabytes())}
    if mode == "steps":
        image = ring_detector.load_image(scan)
        report |= {"image_shape": list(image.shape), "image_dtype": str(image.dtype),
                   "image_megabytes": round(image.nbytes / 1e6), "decode_seconds": round(perf_counter() - started, 3),
                   "megabytes_after_decoding": round(_peak_megabytes())}
        started = perf_counter()
        result = ring_detector.detect_rings_in_array(image, path_points, dpi=1200)
    else:
        result = ring_detector.detect_rings(scan, path_points, dpi=1200)
    return report | {"detect_seconds": round(perf_counter() - started, 3), "rings": len(result.ring_widths),
                     "peak_megabytes": round(_peak_megabytes())}


def _run_scan_worker(mode: str, root: Path, scan: Path) -> dict[str, object]:
    env = os.environ | {"PYTHONPATH": str(root / "src")}
    command = [sys.executable, str(Path(__file__).resolve()), "--worker", mode, "--scan", str(scan)]
    report = json.loads(subprocess.run(command, check=True, capture_output=True, text=True, env=env).stdout)
    return {"source": "current" if root == ROOT else "baseline"} | report


def _run_worker(
    mode: str,
    root: Path,
    path_length: int,
    height: int,
    repeats: int,
) -> dict[str, object]:
    env = os.environ.copy()
    source_path = str(root / "src")
    existing_path = env.get("PYTHONPATH")
    env["PYTHONPATH"] = os.pathsep.join(part for part in (source_path, existing_path) if part)
    result = subprocess.run(
        [
            sys.executable,
            str(Path(__file__).resolve()),
            "--worker",
            mode,
            "--path-length",
            str(path_length),
            "--height",
            str(height),
            "--repeats",
            str(repeats),
        ],
        check=True,
        capture_output=True,
        text=True,
        env=env,
    )
    return json.loads(result.stdout)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-root", type=Path, help="Archived source checkout to compare against")
    parser.add_argument(
        "--path-length", type=int, default=16_384, help="Synthetic radial path length in pixels"
    )
    parser.add_argument("--height", type=int, default=256, help="Synthetic scan height in pixels")
    parser.add_argument("--repeats", type=int, default=7, help="Timed runs per sampler")
    parser.add_argument("--scan", type=Path, help="Measure detect_rings on this large scan; written if it does not exist")
    parser.add_argument("--scan-size", type=int, nargs=2, default=(20_000, 8_000), metavar=("WIDTH", "HEIGHT"))
    parser.add_argument("--scan-channels", type=int, choices=(1, 3), default=1)
    parser.add_argument("--worker", choices=("baseline", "current", "detect", "steps", "display"), help=argparse.SUPPRESS)
    return parser


def main() -> int:
    args = _parser().parse_args()
    if args.path_length < 11 or args.height < 3 or args.repeats < 1:
        raise SystemExit("path length must be at least 11, height at least 3, and repeats positive")

    if args.worker:
        report = _scan_worker(args.worker, args.scan) if args.scan else _worker(
            args.worker, args.path_length, args.height, args.repeats
        )
        print(json.dumps(report))
        return 0

    if args.scan:
        if not args.scan.exists():
            _write_scan(args.scan, *args.scan_size, args.scan_channels)
        reports = [_run_scan_worker(task, ROOT, args.scan) for task in ("detect", "steps", "display")]
        if args.baseline_root:
            archive = args.baseline_root.expanduser().resolve()
            reports += [_run_scan_worker(task, archive, args.scan) for task in ("detect", "display")]
        print(json.dumps(reports, indent=2))
        return 0

    if args.baseline_root is None:
        raise SystemExit("--baseline-root is required for a before/after comparison")
    baseline_root = args.baseline_root.expanduser().resolve()
    for source_root in (baseline_root, ROOT):
        if not (source_root / "src/dendro/imaging/ring_detector.py").is_file():
            raise SystemExit(f"could not find imaging package under {source_root}")

    baseline = _run_worker("baseline", baseline_root, args.path_length, args.height, args.repeats)
    current = _run_worker("current", ROOT, args.path_length, args.height, args.repeats)
    speedup = float(baseline["median_seconds"]) / float(current["median_seconds"])
    print(json.dumps({"baseline": baseline, "current": current, "speedup": speedup}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
