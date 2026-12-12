"""Time warm searches on pinned samples and record their predictions."""

import argparse
import json
import platform
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import scipy

from dendro.crossdating.matcher import POLICY_VERSION, CrossdateMatcher
from dendro.reference.tucson_parser import load_measurements_csv


@dataclass(frozen=True)
class Search:
    sample: str
    era: tuple[int, int]
    species: str | None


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
        source = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / scenario.sample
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
        "python": platform.python_version(),
        "machine": platform.machine(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "policy": POLICY_VERSION,
        "repeats": repeats,
        "references": len(matcher.index),
        "fingerprint": getattr(matcher.index, "fingerprint", None),
        "initialization_ms": round(init_ms, 3),
        "searches": results,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=Path("data/reference"))
    parser.add_argument("--repeats", type=int, default=15)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    print(json.dumps(measure(args.reference, args.repeats), indent=2, allow_nan=False))
