# Dendro 0.3 validation results

**Historical results.** The [21 December rerun](validation/external-v2/README.md) compares these original data with the corrected 151-master bank on the same eligible inputs. The site names of 25 December [change some internal figures](reference-layer.md#effect-on-the-internal-benchmarks) again.

The [follow-up external study](external-validation.md) tests these conclusions on previously unused measurements. Its results show substantially lower recovery on the new sample mix.

**Use Dendro for supervised dating.** The strongest improvement came from measuring the same annual interval more than once. On 401 sets of three aligned series, pooling recovered 39 more exact dates than using one series, and 20 more than voting on the three individual dates. A single series still had the same recovery rate as in the [original assessment](codebase-assessment.md). Keep automatic wood identification off.

These December 2026 measurements use policy `2026.12-assisted-ranking-v3` and 165 Northeast masters with fingerprint `fe27906e7faa341c3226611d7af5e57923b257eb7ef2b729af416988fd84f0d0`. See the [measured results in JSON](validation/summary.json), [paired predictions](validation/aligned-series.csv), [species tables](species-validation.md), [release commands](release-checklist.md) and [research plan](platform-plan.md).

## What to measure next

1. Confirm species independently when possible. For a short or low-contrast path, measure a second and third radius. Retain the original scan and the reviewed boundaries from each path.
2. Use the longest credible interval. If all three measurements cover the same annual rings in the same order, compare each individual date with `dendro date-coeval --aligned` on their common interval. Inspect disagreements. A shared building or similar ring count alone cannot establish alignment.
3. Treat `ranked` dates as hypotheses. Inspect the lag profile, subperiod agreement, alternative dates and potential missing rings. An outer-ring date can support a felling year only with separate evidence for the outer edge. Construction may be later.

## How often the first year was right

Exact means the first candidate matched the recorded outer-ring year. Coverage here means the fraction of all inputs that received a **recommendation**. Each method returned a candidate for every input in the table. Large errors count every first choice at least 50 years off, including cases where the correct year appeared elsewhere in the list.

| Test | Exact first year | Within two years | Exact among recommended | Coverage | Large errors |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fixed 1500–2050, source family withheld | 985/1,121 (87.9%) | 994 | 513/513 | 45.8% | 79 |
| Earlier protocol, source file withheld and bounds derived from true span | 1,035/1,121 (92.3%) | 1,042 | 601/601 | 53.6% | 22 |
| Shorter windows, species supplied | 282/462 (61.0%) | 289 | 70/70 | 15.2% | 114 |
| Same windows, unrestricted | 243/462 (52.6%) | 251 | 69/69 | 14.9% | 158 |

The first two rows use the same 91 source files, species labels, automatic orientation, minimum overlap of 30 and up to 20 candidates. Eligibility requires at least 50 rings, a start by 1780 and an end in or after 1800. Hemlock and red spruce account for 808 series. No specimen ends in 1779. Withholding related site names and using fixed bounds makes the first row the better baseline. All 79 large errors stayed ranked only. PIRI and PIPA account for 33 of them, versus 12 for TSCA and PCRU combined. Prioritize additional independent pine references.

The shorter-window experiment used 50, 100 and 150 rings, 124 named site families and 24 taxonomic codes, including mixed oak. For 24 windows, withholding the family left no other reference with that taxon. Of the 50-ring windows, only 35.2% with known species came within two years. Evidence for several species comes from a single family. See the [breakdown and three prior errors](species-validation.md). In unrestricted searches the new corroboration rule withheld recommendations on all three known failures. They remain wrong by 245, 21 and 68 years. It also withheld 14 previously correct recommendations on the 462-window set.

**The overall goals of 95% exact recovery and 50% recommendation coverage remain open.** All 513 recommendations in the fixed-era sweep were exact, but repeated windows, shared trees, site dependence and earlier model development limit what that establishes about 99% precision on new buildings. Site aliases are a proxy for provenance. The assessments reuse source collections and their counts should never be added together.

## Aligned measurements

For each year, pool strictly positive widths using `exp(mean(log(width)))`. A constant scale factor on one radius changes the overall scale, which drops out under log conditioning. Averaging can dampen local growth variation while preserving a shared annual signal. It can also amplify a common measurement error.

| Rings | Tests | Families | One series exact | Three separate searches, vote exact | Pool exact | Pool recommended |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 50 | 154 | 113 | 65 | 72 | 87 | 17 |
| 100 | 140 | 101 | 110 | 119 | 119 | 48 |
| 150 | 107 | 74 | 99 | 102 | 107 | 57 |
| All | 401 | 113 | 274 (68.3%) | 293 (73.1%) | 313 (78.1%) | 122 (30.4%) |

The [study](../scripts/validate_coeval.py) takes at most one triple per length and source file from 154 eligible files. It selects the largest group sharing an end year, breaking ties toward the latest year. It orders members by a hash of the relative source path and series ID, then uses the first three. Member A is the single-series comparison. Across all three members, 785 of 1,203 searches were exact. The vote takes the most frequent first year, resolving ties by hash order. Every method used the same known species, oldest-first order, 1500–2050 window and reference set after withholding the source family and file.

- Compared with member A, pooling reduced the absolute error in 83 cases, increased it in 42 and tied in 276. Large errors numbered 83 for A, 75 for voting and 63 for pooling. All 62 individual A recommendations and 122 pooled recommendations were exact on these data.
- The paired exact-rate gain was **9.7 percentage points** over A and **5.0 points** over voting. Resampling whole named families with replacement 10,000 times, seed 421, gave 95% percentile intervals of **5.8 to 13.6** and **1.8 to 8.1** points respectively. Each draw keeps all windows per family and weights by the number of windows. The vote is a follow-up comparison on the same cases.
- The 107 exact results at 150 rings are encouraging. The sample has verified calendar alignment, common endpoints, complete widths and known species. Some series may represent the same tree. The experiment cannot estimate how often a person aligns unknown timbers correctly. Pooled dates use an individual-series policy and remain experimental.

## Material identification and dating controls

In the [Walpole stress test](../scripts/validate_material_controls.py), 396 complete 79-ring intervals covered 1701–1779. The profile mapped 244 to a supported group across 41 named families and set aside 152 unsupported intervals. The search spanned 1735–1825. First material guesses were correct for 112/176 hemlock, 15/15 white pine, 6/24 hard pine and 5/29 oak intervals. There were no eligible chestnut intervals. Supplying the recorded group put 171/244 dates within two years, including all 32 recommendations.

White pine led on 96 of 100 shuffled versions of one BP7S specimen. This bias makes the 15/15 white pine result weak evidence of identification. Automatic material selection abstained on all 244 mapped intervals and every shuffle by design. Its precision is undefined. Unfiltered date searches recommended none of the shuffles.

The offline suite recovered 7/8 exact first years and one exact recommendation. ME037 missed by eight years, with the true year seventh. Its explicit regression allowance requires a miss of at most ten years, the target among the first ten, and no recommendation. This known failure counts as a miss in the totals. An additional shuffled control must cause automatic abstention. Both evaluable Walpole cases replay one hemlock specimen, BP7S, with a ranked result of 1779. Four other scans remain unavailable. The [NOAA chestnut records](crn-validation.md) verify parsing and indexing only.

## Other mathematical tests

- The [grouped evidence method](evidence-comparison.md) combined adjusted Fisher correlations across reference families. It recovered 106/308 exact dates on sparse or short series versus 202/308 for the primary method. It remains an audit diagnostic.
- The [audit](../src/dendro/crossdating/audit.py) reruns the full search on block permutations. With five-ring blocks, 99 trials and seed 421, zero winning scores matched or exceeded the original for either BP7S or NH001. The smoothed fraction was 0.01 for both. The grouped and primary methods disagreed on BP7S (1795 and 1779). These examples include the full reference set and illustrate why the shuffle statistic cannot certify a year.
- A [one-year shift check](../src/dendro/crossdating/slip.py) uses cumulative sums to compare piecewise Pearson correlations on each side of a possible ring error. Synthetic tests cover both directions. The tool flags a location for review and never edits the series. Field sensitivity remains unknown.

## Speed and verification

The [later runtime investigation](runtime.md) separates the historical correlation improvement, current search timings and parallel study replay.

Measured on Apple silicon with CPython 3.15.3, NumPy 2.5.5 and SciPy 1.18.1. The [matcher timings](../scripts/benchmark_speed.py) compare revision `d048e9f` with 0.3, each using 165 local masters, single-thread numerical libraries, one warmup and 31 measurements per search. The winner and status stayed the same in each pair.

| Warm workload | Old median | New median | Old p95 | New p95 | Speedup |
| --- | ---: | ---: | ---: | ---: | ---: |
| BP7S, 79 rings, hemlock | 13.401 ms | 6.847 ms | 13.900 ms | 7.484 ms | 1.96× |
| NH001, 411 rings, red spruce | 20.086 ms | 9.317 ms | 20.343 ms | 9.474 ms | 2.16× |
| NH001, 411 rings, all species | 76.740 ms | 32.383 ms | 78.136 ms | 34.133 ms | 2.37× |

Reusing reference transforms, computing fewer redundant statistics and deferring expensive calculations helped repeated searches. The short search narrowly missed the 2× goal. Matcher initialization increased from 18.256 to 31.028 ms in a single observation with the new checksum checks. These measurements exclude interpreter startup. Reuse one matcher for batches.

[Sampling a synthetic 16-bit scan](../scripts/benchmark_imaging.py) took 3.55 ms versus 27.56 ms, a 7.77× speedup over 31 warmed runs. The horizontal path spans 16,383 pixels, with five-pixel width on a 256 × 16,384 image. The updated profile includes the endpoint. This timing excludes decoding and manual review.

With the raw files present, all 410 tests passed on macOS with 75% branch-aware coverage. A separate clean install passed 396 and skipped 14 raw-data checks. Local macOS checks covered Ruff, the dependency lock, branch-aware tests, a Tk review and export on a synthetic 16-bit image, a source distribution and a wheel installed outside the repository. The wheel loaded the 165-master snapshot, generated a diagnostic PNG, and returned 1971 for NH001 with bark evidence off. The [CI workflow](../.github/workflows/ci.yml) runs on Linux only. Run the macOS checks locally before a release. Independent [field scans](local-scan-validation.md) and additional regional chronologies remain the highest priority.
