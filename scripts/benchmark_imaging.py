"""Compare the original and current scan-path samplers on one uint16 workload.

Example (using the review archive as the baseline):

    PYTHONPATH=src python scripts/benchmark_imaging.py \
        --baseline-root /path/to/dendrochronology-archive \
        --path-length 16384 --repeats 7

The baseline worker imports the archived ``ring_detector._sample_path`` while
the current worker imports ``path_sampler.sample_along_path``. Each runs in a
fresh process with the same interpreter and a deterministic synthetic scan.
Only the sampling call is timed; image creation and imports are excluded.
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
    parser.add_argument("--worker", choices=("baseline", "current"), help=argparse.SUPPRESS)
    return parser


def main() -> int:
    args = _parser().parse_args()
    if args.path_length < 11 or args.height < 3 or args.repeats < 1:
        raise SystemExit("path length must be at least 11, height at least 3, and repeats positive")

    if args.worker:
        print(json.dumps(_worker(args.worker, args.path_length, args.height, args.repeats)))
        return 0

    if args.baseline_root is None:
        raise SystemExit("--baseline-root is required for a before/after comparison")
    baseline_root = args.baseline_root.expanduser().resolve()
    current_root = Path(__file__).resolve().parents[1]
    for source_root in (baseline_root, current_root):
        if not (source_root / "src/dendro/imaging/ring_detector.py").is_file():
            raise SystemExit(f"could not find imaging package under {source_root}")

    baseline = _run_worker("baseline", baseline_root, args.path_length, args.height, args.repeats)
    current = _run_worker("current", current_root, args.path_length, args.height, args.repeats)
    speedup = float(baseline["median_seconds"]) / float(current["median_seconds"])
    print(json.dumps({"baseline": baseline, "current": current, "speedup": speedup}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
