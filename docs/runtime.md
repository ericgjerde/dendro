# Where the dating time goes

For a folder of measurements, batch the files. For a study replay, set the worker count. A single search benefits from both the historical correlation change and the new segment scoring code. These measurements used a 16-core Apple silicon Mac with CPython 3.15.3, NumPy 2.5.5, SciPy 1.18.1 and the same 165 local masters. Absolute times vary with hardware, data and system load.

## Dating several samples

Use one invocation for samples that share search options. This loads Python, numerical libraries and the checked reference index once. Each file still gets a separate search and report, in argument order. Use separate invocations for different species filters, era bounds or ring-order assumptions.

```sh
dendro date-classic tests/fixtures/holdouts/*.csv --era-start 1500 --era-end 2050 --json > reports.json
```

For 32 distinct files the existing batch command ran **13.9× faster** than launching the CLI 32 times. Per-sample JSON reports matched field for field. The timing includes process startup, reference verification, both orientations and JSON output.

```text
32 separate calls  ████████████████████████████████████████  22.68 s
One batch          ███                                        1.63 s
```

These are medians of three runs on the first 32 anonymous [external sample files](external-validation.md) sorted by filename. Both used the same code, no species filter and the 1500–2050 search interval. The shorter example above uses the ten files included with a fresh checkout.

## Replaying the external study

The [external validation](external-validation.md) includes 1,634 individual samples and 884 groups of three. Previously the worker pool finished after the individual samples. One process then ran all 3,536 searches for the groups. The updated runner forms the groups in the original order before distributing work. Workers share the load in small batches and each verifies the frozen snapshot against the locked catalog. The single-worker path remains the default.

With 12 workers, the code change reduced elapsed time by **2.62×**. On the updated code, using 12 workers instead of one gave **9.2×** throughput on this machine. Going from the old serial run to the updated parallel run combines both effects.

| Workers | Before (`0f0cb3f`) | Updated | Speedup with the same worker count |
| ---: | ---: | ---: | ---: |
| 1 | 124.29 s | 113.90 s | 1.09× |
| 12 | 32.43 s | 12.38 s | 2.62× |

These wall times include interpreter startup, archive verification, scoring and output. They exclude downloads, sample export and the optional raw-history screen. The 12-worker medians use three runs each (31.50, 32.43, 32.88 seconds before and 12.08, 12.38, 12.58 seconds after). Each single-worker number is one observation. All runs reproduced the published predictions, replicate rows and summary byte for byte.

```sh
# Follow the external study setup once to populate the verified local inputs.
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
time python scripts/validate_external.py --workers 12
for f in predictions.csv replicates.csv results.json; do
    cmp "docs/validation/external-v1/$f" "data/local_validation/external-v1/$f"
done
```

## Timing one search

[The matcher](../src/dendro/crossdating/matcher.py) now groups finalist segments by length. NumPy computes them together using the same annual positions, missing-value masks and order of arithmetic as individual scoring. No sample results are cached. These medians compare 51 warm searches after one warmup at revision `0f0cb3f` and with this change. They exclude startup and index loading. The winning date, reference and status were unchanged for each pair.

| Search | Before | Updated | Speedup |
| --- | ---: | ---: | ---: |
| BP7S, 79 rings, hemlock | 7.097 ms | 4.893 ms | 1.45× |
| NH001, 411 rings, red spruce | 9.678 ms | 7.382 ms | 1.31× |
| NH001, 411 rings, all species | 33.610 ms | 31.047 ms | 1.08× |

Run `python scripts/benchmark_speed.py --repeats 51` to see local median and p95 timings, decisions and the reference fingerprint. The [original 0.3 measurements](validation-results.md#speed-and-verification) used a different baseline, `d048e9f`, which already included the big change below.

## Locating the historical speedup

[Commit ff297ba](https://github.com/ericgjerde/dendro/commit/ff297ba6d3e86c796ae4338cbe522c9d80fd6e49) replaced a separate SciPy Pearson call at each possible alignment with vectorized calculations across alignments. Its commit message reports a greater than 35× improvement on a corpus sweep. That sweep also changed the dating method. The following narrower experiment isolates the public `sliding_correlation` function on identical arrays across versions.

| Pair | Alignments | Parent `956e387` | `ff297ba` | Current | Parent to current |
| --- | ---: | ---: | ---: | ---: | ---: |
| BP7S × CT002 | 356 | 32.147 ms | 0.260 ms | 0.233 ms | 138× |
| NH001 × NH001 | 764 | 70.070 ms | 0.494 ms | 0.470 ms | 149× |

The [benchmark](../scripts/benchmark_speed.py) feeds the same gap-free width columns and stored master arrays into each version, bypassing version-specific preprocessing. It checks all 1,120 alignments against direct calculations of year, overlap, Pearson correlation, t, two-sided p and agreement in annual change. Checks run outside the timer. Each median uses 31 runs after one warmup. These are computational checks only. They provide no independent dating evidence.

To reproduce from the repository root with the locked environment active and the historical commits available, extract just the older Python sources to a temporary directory. Use the current script, fixtures and manifest throughout. Check that the input hashes match and the code hashes differ.

```sh
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
scratch=$(mktemp -d)
for revision in 956e387 ff297ba; do
    mkdir "$scratch/$revision"
    git archive "$revision" src | tar -xf - -C "$scratch/$revision"
    PYTHONPATH="$scratch/$revision/src" python scripts/benchmark_speed.py --correlation-only --repeats 31
done
PYTHONPATH="$PWD/src" python scripts/benchmark_speed.py --correlation-only --repeats 31
```
