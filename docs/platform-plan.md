# Dendro 0.3 modernization and research plan

**This plan is history.** Version 0.4 carried out its stage 6 with [another method](network-engine.md) and added a [new ring detector](imaging-validation.md) and the [workbench](workbench.md). The [results](validation/network-1/README.md) show how far it reaches the goals below. Stage 7 is still open: nobody has yet tested the program with scans of dated house timbers.

The [December assessment](codebase-assessment.md) sets the baseline. The product should return a defensible outer-ring year when the data support one, preserve competing dates when the evidence is ambiguous, and identify the next measurement that would help. Species identification, dating and a possible felling year are separate claims.

## December 2026 handoff

The [21 December inventory](resources.md) lists field surveys, archive access and overlap checks. Before calibrating a new release, resolve the maple code conflict (`4rc`), distinguish partial widths and density from total widths (`lnl`), and verify four state labels (`w7e`). Keep v1 reproducible and reserve separate projects for a new independent test (`fac`).

The [0.3 results](validation-results.md) record what shipped, what improved and where the accuracy targets remain open. Twelve Beads issues closed. Continue in this order.

1. Collect independent measurements for the four missing Walpole scan cases, historic Northeast chestnut and the sparse pine networks (`9qh`, `tyd`, `b4q`). Document study IDs and shared trees before setting aside evaluation sites.
2. On those untouched sites, compare single radii, voting and aligned geometric means. Include intentionally misaligned and missing-ring controls. Measure calibration, long errors and coverage before changing any recommendation thresholds (`b95`, `acw`, `c4j`).
3. Measure cold reference loading and the short warm search across platforms. Preserve checksum and stale-sidecar detection while reducing startup costs (`dc4`).

## Delivery order

| Stage | Work | Acceptance test | Beads |
| --- | --- | --- | --- |
| 1. Reproducible Python | Move the CLI, development, CI, scientific stack, plotting and validation scripts to CPython 3.15. Check in the lockfile. | Install and exercise a built wheel, strict JSON, headless plots, and tests on Linux in CI and on macOS locally. | ah1 |
| 2. Trustworthy inputs | Validate chronology and units, preserve explicit gaps, reject ambiguous coordinates, bind sessions to scans, and use the same high-bit-depth path in the GUI and detector. | Blank NH001 ring 409 retains 411 positions and the 1971 result. Verify synthetic boundary locations, edits, scaling, export and session replay. | dgm, pm4, rdz |
| 3. One decision path | Share filters, era, reference snapshot, material selection and abstention between production and validation. Require affirmative bark evidence. Report every sample. | Invalid material never broadens search. One usable sample cannot establish agreement. A deliberately wrong expected year fails validation. | 01v, 3kn, qlo, wvr |
| 4. Independent data | Track downloads and sidecars, checksum references and separate CRN fixtures from production. Hold out site families and use one fixed date window. Include short series, rare species and negative controls. | Portable CI holdouts work offline. Report independent families, correct dates, false recommendations, abstentions and sample counts per species. | kad, 2cm, atg, b4q, zjo |
| 5. Faster searches | Profile the real matcher. Remove redundant work for rejected alignments and reuse invariant reference transforms. | Aim for 2× lower warm median latency on both short and long specimens. Report p95 and initial loading separately. Require parity in candidate years, ranking and decisions for optimization-only changes. | acw |
| 6. Better evidence | Compare pooled family evidence against individual peaks, quantify full-search chance matches, and test the effect of uncertain ring boundaries. | On untouched site splits, target ≥95% exact first dates, ≥99% exact recommended dates and ≥50% coverage. Report misses of 50+ years separately. Preserve the current release policy until an alternative clears the tests. | acw, c4j |
| 7. Field validation | Gather independently dated and species-identified timbers, with scanner settings, raw images, bark condition and two readers. Include unsupported woods. | Treat each tree or building as a unit. Evaluate scan-to-date separately from replayed widths. Require evidence for each group before enabling automatic selection. | 9qh, tyd, wvr |

These numbers are goals. Accuracy and coverage must be evaluated together. A system that abstains everywhere has undefined recommendation precision. The [Python release](https://www.python.org/downloads/release/python-3153/) for the initial measurements is 3.15.3. Use [locked uv environments](https://docs.astral.sh/uv/concepts/projects/sync/) and rerun the same checks before updating dependencies.

## Experimental design

1. **Freeze provenance first.** Partition by site, its updates and recollections, with paired RWL and CRN records in the same partition. Use explicit site and specimen identifiers when available. Normalized names are a fallback. Keep multiple windows from a single source together. Never let a sample help build its own master. Report unrestricted and known-species results separately.
2. **Use fixed, blinded searches.** For comparison with the assessment, the 1,121 eligible series use 1500–2050, automatic orientation and minimum overlap 30. That baseline had 985 exact first choices and 513 exact recommendations. Also run age- and species-balanced tests with 50, 100 and 150 rings and regional late-1700s controls. Include all abstentions in the denominator for recovery.
3. **Compare like with like.** Hold preprocessing, eligible references, date range, orientation and missing-year mask fixed when comparing scores. Evaluate the incremental benefit from broader reference searches separately. Inspect paired wins and losses, including the worst species, and resample entire site families for uncertainty estimates. Do not tune the thresholds on the final evaluation sites.
4. **Test negative controls.** Run shuffled and block-shuffled widths, unsupported species, unrelated sites, wrong eras, noisy measurements and single-ring insertions or deletions. Record how often a date or material was recommended. Report the number of independent controls behind every zero-error result.
5. **Promote on field evidence.** Set aside previously unseen trees and buildings before method selection. Publish per-species precision, coverage and uncertainty. Require an independent review for any new false recommendation. Small groups with inadequate evidence remain exploratory. Repeated windows from a single tree cannot supply independent precision estimates.

## Mathematical work

- **Aligned radii.** The first 0.3 experiment compares the geometric mean of synchronized widths against a single series and a vote across the same three series. Use [paired results](validation/aligned-series.csv) to audit the effect on each interval. Acquire new specimens for the next test. Require verified common annual alignment and hold out entire buildings.

- **Family-level evidence.** Compare individual t peaks with Fisher-transformed correlations weighted by effective overlap, scaled against alternative lags and aggregated across site families. Cap influence from an extreme site and count related chronologies once. Inspect wins on short specimens and losses in sparse networks. A pooled score ranks dates and has no direct probability interpretation.
- **Search-wide controls.** Repeating the entire search on block permutations measures the opportunity for chance peaks across lags, sites and both directions. Report the smoothed exceedance fraction `(1 + k) / (1 + B)` for `B` permutations and `k` scores at least as large as observed. This depends on the chosen null model. It cannot establish the probability that a particular date is correct. See the [analysis of crossdating errors](https://www.sciencedirect.com/science/article/pii/S1871101423000493) and [empirical study of oak t statistics](https://discovery.ucl.ac.uk/id/eprint/1543455/).
- **Ring anomalies.** Test a bounded one-year change in alignment as a review suggestion. Require adequate overlapping evidence on both sides, compare against no edit, and penalize extra freedom. Never silently add or remove a measured year. The [edit-distance approach to tree-ring matching](https://www.sciencedirect.com/science/article/pii/S1570866703000285) motivates the experiment.
- **Additional measurements.** A future paired study can combine widths with calibrated earlywood and latewood blue intensity. Estimate a separate lag profile per channel and combine only at the same year. Evaluate against widths alone and account for shared variation. This needs paired references, calibrated scans and a held-out study. [Multi-parameter crossdating research](https://doi.org/10.1016/j.dendro.2026.126485) provides a starting point. Grayscale contrast alone cannot substitute for calibrated channels.

## Field data still needed

Prioritize historical white pine, hard pine, oak and American chestnut, then locally sourced controls including ash. Preserve unaltered scans, anonymized provenance, independent species labels, measured radii, missing-ring annotations, bark condition and verified outer-ring years. Record the basis for each year. A construction date alone does not prove the date of the last surviving ring. Tennessee chestnut tests file compatibility and geographic transfer only. Keep geographically remote material out of the Northeast production reference pool until independently evaluated.
