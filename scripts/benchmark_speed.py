"""Time warm dating searches or check the sliding correlation algorithm on pinned inputs."""

import argparse
import hashlib
import json
import platform
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import scipy

from dendro.crossdating import correlator
from dendro.crossdating.matcher import POLICY_VERSION, CrossdateMatcher
from dendro.reference.tucson_parser import load_measurements_csv


@dataclass(frozen=True)
class Search:
    sample: str
    era: tuple[int, int]
    species: str | None


FIXTURES = Path(__file__).resolve().parents[1] / "tests" / "fixtures"


def environment(repeats: int) -> dict:
    return {
        "python": platform.python_version(),
        "machine": platform.machine(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "policy": POLICY_VERSION,
        "repeats": repeats,
    }


def measure_correlation(reference: Path, repeats: int) -> dict:
    """Compare the public lag scan across versions with identical, gap-free inputs."""
    from scipy.stats import pearsonr

    # Read the frozen values directly. Rebuilding masters or conditioning widths
    # with each revision would benchmark different arrays.
    snapshot = json.loads((reference / ".dendro-reference-manifest.json").read_bytes())
    results = {}
    for site, fixture in (
        ("CT002", "walpole/bp7s_measurements.csv"),
        ("NH001", "known_samples/nh001_297031.csv"),
    ):
        master = next(e["master"] for e in snapshot["entries"] if e["site_id"] == site)
        year = master["start_year"]
        x = np.loadtxt(FIXTURES / fixture, delimiter=",", skiprows=1, usecols=1)
        y = np.asarray(master["values"], dtype=np.float64)
        if not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError("The historical comparison requires gap-free inputs.")
        min_overlap = 30
        times = []
        for run in range(repeats + 1):
            start = time.perf_counter_ns()
            rows = correlator.sliding_correlation(x, y, year, min_overlap=min_overlap)
            elapsed = time.perf_counter_ns() - start
            if run:
                times.append(elapsed / 1e6)
            del rows  # Exclude disposal of the previous result from the next timing.

        # Check every lag outside the timer against independent direct calculations.
        expected = []
        for lag in range(min_overlap - len(x), len(y) - min_overlap + 1):
            a = x[max(0, -lag) : min(len(x), len(y) - lag)]
            b = y[max(0, lag) : min(len(y), len(x) + lag)]
            r, p = pearsonr(a, b)
            t = r * np.sqrt((len(a) - 2) / (1 - r**2))
            glk = 50 * (1 + np.mean(np.sign(np.diff(a)) * np.sign(np.diff(b))))
            expected.append((year + lag, len(a), r, t, p, glk))
        actual = [
            (row.position, row.overlap, row.correlation, row.t_value, row.p_value, row.gleichlauf)
            for row in correlator.sliding_correlation(x, y, year, min_overlap=min_overlap)
        ]
        np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-12, equal_nan=False)
        results[site] = {
            "rings": len(x),
            "master_years": len(y),
            "checked_lags": len(actual),
            "input_sha256": hashlib.sha256(x.tobytes() + y.tobytes()).hexdigest(),
            "median_ms": round(float(np.median(times)), 3),
            "p95_ms": round(float(np.percentile(times, 95)), 3),
        }
    return {
        **environment(repeats),
        "correlator_sha256": hashlib.sha256(Path(correlator.__file__).read_bytes()).hexdigest(),
        "correlations": results,
    }


def measure(reference: Path, repeats: int) -> dict:
    scenarios = {
        "79_hemlock": Search("walpole/bp7s_measurements.csv", (1735, 1825), "TSCA"),
        "411_red_spruce": Search("known_samples/nh001_297031.csv", (1500, 2000), "PCRU"),
        "411_all": Search("known_samples/nh001_297031.csv", (1500, 2000), None),
    }
    start = time.perf_counter_ns()
    matcher = CrossdateMatcher(reference_dir=reference)
    init_ms = (time.perf_counter_ns() - start) / 1e6
    results = {}
    for name, scenario in scenarios.items():
        source = FIXTURES / scenario.sample
        widths = load_measurements_csv(source)["width"].to_numpy()
        times = []
        decisions = set()
        for run in range(repeats + 1):
            start = time.perf_counter_ns()
            report = matcher.date_sample(
                widths,
                has_bark_edge=False,
                orientation="auto",
                species_filter=[scenario.species] if scenario.species else None,
                era_start=scenario.era[0],
                era_end=scenario.era[1],
            )
            elapsed_ms = (time.perf_counter_ns() - start) / 1e6
            if run:
                times.append(elapsed_ms)
            best = report.best_candidate
            if best is None:
                raise RuntimeError(f"No candidates in {name}. Check your reference directory.")
            decisions.add((report.status, best.outer_ring_year, best.reference_id))
        if len(decisions) != 1:
            raise RuntimeError(f"Unstable predictions for {name}: {decisions}")
        results[name] = {
            "decision": decisions.pop(),
            "median_ms": round(float(np.median(times)), 3),
            "p95_ms": round(float(np.percentile(times, 95)), 3),
        }
    return {
        **environment(repeats),
        "references": len(matcher.index),
        "fingerprint": getattr(matcher.index, "fingerprint", None),
        "initialization_ms": round(init_ms, 3),
        "searches": results,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=Path("data/reference"))
    parser.add_argument("--repeats", type=int, default=15)
    parser.add_argument(
        "--correlation-only", action="store_true", help="Time and check every lag on two fixed input pairs."
    )
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    benchmark = measure_correlation if args.correlation_only else measure
    print(json.dumps(benchmark(args.reference, args.repeats), indent=2, allow_nan=False))
