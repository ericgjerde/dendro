# Experimental grouped dating evidence

## Method

`dendro.crossdating.evidence.rank_grouped_year_evidence` is an opt-in research
ranker. For each reference and candidate outer-ring year, it Fisher-transforms
the overlap correlation and scales it by an AR(1)-adjusted effective overlap:

```text
z_r(y) = atanh(r_r(y)) * sqrt(max(n_eff - 3, 1))
n_eff = n * (1 - rho_sample * rho_reference) / (1 + rho_sample * rho_reference)
```

It centers and MAD-scales each reference's candidate-year evidence against that
reference's shifted-date background, clips extreme reference scores, takes a
median across chronologies with the same normalized site-family name, then
combines family scores with winsorized Stouffer aggregation. This makes updates
within one site count once and limits a single exceptional site from dominating.
The returned score is comparative; it is not a calibrated probability. Nearby
candidate years and geographically related site families are dependent, so the
usual independent-test interpretation of Stouffer scores does not apply.

This is grounded in established crossdating practice that seeks replicated,
independent agreement and accounts for persistence in ring-width series; a
recent dendrochronology chapter discusses effective sample size in the
crossdating context ([Frank, 2022](https://www.dora.lib4ri.ch/wsl/islandora/object/wsl%3A31394/datastream/PDF/Frank-2022-Dendrochronology-%28published_version%29.pdf#page=27)).
A further, better-supported direction is combining independent tree-ring
parameters: recent work evaluates ring width alongside earlywood and latewood
Blue Intensity for difficult samples ([Dendrochronologia, 2026](https://www.sciencedirect.com/science/article/pii/S1125786526000172)).
The effective-overlap correction here is deliberately a simple AR(1) adjustment;
it is not a validated small-sample significance test.

## Fixed-era family holdout result

The comparison used the locally available Northeast RWL corpus, held out every reference with
the source's normalized site-family name, fixed the search era to 1500–2050,
and required at least 30 overlapping rings. For each case, both methods used
the exact same references resolved by `CrossdateMatcher.search_plan()`; the
experimental ranker received the union of those lanes. The production matcher
still applies its fallback-lane penalties, which this experimental aggregation
does not model.

Cases came from the corpus benchmark's eligible RWL series (at least 50 rings,
start year no later than 1780, end year no earlier than 1800) with outer-ring
years inside the fixed era. Cases were included if their post-holdout,
fixed-era same-species primary lane had at most 8 chronologies, or the source
was at most 100 rings long. This produced 308 cases: 283 longer sparse-species
cases and 25 cases of 50–99 rings. Results:

| Cohort | Cases | Matcher exact / within 2 / within 5 years | Grouped exact / within 2 / within 5 years |
| --- | ---: | ---: | ---: |
| Combined sparse or short cohort | 308 | 202 / 207 / 207 | 106 / 113 / 116 |
| Sparse species, 100+ rings | 283 | 202 / 207 / 207 | 106 / 113 / 116 |
| 50–99 rings | 25 | 0 / 0 / 0 | 0 / 0 / 0 |

The grouped method did not improve this holdout and substantially reduced
accuracy on the sparse-species cohort. It should remain experimental and must
not feed dating recommendations. The short-series slice is too small to
conclude that either approach is useful below 100 rings. Improving short-series
dating likely needs additional independent measurements or better matched
reference coverage, not stronger aggregation of these same width-only matches.

## Reproduction

From the repository root, using the project's requested Python environment:

```bash
uv run --locked --extra dev python scripts/compare_evidence.py --reference-dir data/reference
```

Focused tests:

```bash
uv run --locked --extra dev python -m pytest -q tests/test_evidence.py
```
