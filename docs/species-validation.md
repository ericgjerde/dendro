# Northeast species validation

**Historical results.** The [21 December rerun](validation/external-v2/README.md) compares these original data with the corrected 151-master bank on the same eligible inputs.

## Results

This evaluation dates locally available Northeast RWL measurements while withholding every reference entry whose matcher-normalized site name matches the source family. It uses at most one deterministically selected series per RWL file at each of 50, 100 and 150 rings. Each window ends at the series' last measured year. Both modes search a fixed outer-ring era of 1500–2050 and try both input orientations.

The run covered 462 windows from 165 RWL files across 124 normalized site families and 24 species codes. The reference-index fingerprint was `fe27906e7faa341c3226611d7af5e57923b257eb7ef2b729af416988fd84f0d0`. The sample windows from one source and site family are correlated, so 462 is not the number of independent specimens.

| Search mode | Windows | Site families | Exact top-1 | Within ±2 years | Correct year in top 5 | Recommended | Wrong recommendations | Errors over 49 years |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Known species supplied | 462 | 124 | 61.0% | 62.6% | 69.3% | 70 (15.2%) | 0 | 114 (24.7%) |
| Unrestricted species search | 462 | 124 | 52.6% | 54.3% | 59.7% | 69 (14.9%) | 0 | 158 (34.2%) |

The known-species run had at least one remaining same-species reference for 94.8% of windows; 24 windows had no same-species reference after family exclusion. Because the matcher can fall back to other species, the selected reference species still matched the sample's species in 80.1% of its predictions. In unrestricted mode the top reference species matched in 47.6% of predictions. Every recommendation in this run was exact, but recommendations covered only 15.2% of known-species windows and 14.9% of unrestricted windows. The substantial number of un-recommended errors over 49 years shows why candidate availability and recommendation precision need separate reporting.

The unrestricted mode now requires independent corroboration from an additional site family with the same taxon at the exact winning year, a correlation t-value of at least 5 (`t >= 5`) and at least 50 years of overlap. On the broad evaluation, this guard reduced unrestricted recommendations from 83/462 (18.0%) before the guard to 69/462 (14.9%) after it; the observed recommendations were exact in both runs. The false-recommendation benefit is clearest on a fixed challenge set of three prior development regressions:

| Source | Species / series | Rings | True year | Earlier unrestricted recommendation | Current unrestricted result | Top reference |
| --- | --- | ---: | ---: | --- | --- | --- |
| MA002 | TSCA / 037021 | 50 | 1980 | 1735 (−245 years), recommended | 1735 (−245 years), ranked only | PIRI, NY005 Mohonk Lake |
| NY049 | PIRI / EHP08BA1 | 100 | 2002 | 1981 (−21 years), recommended | 1981 (−21 years), ranked only | CHTH, ME040 Saco Heath Bog |
| NY050 | CHTH / SAG11B | 50 | 2015 | 1947 (−68 years), recommended | 1947 (−68 years), ranked only | PCRU, VT001 Camels Hump C A |

The guard downgraded all three historical false recommendations to ranked candidates without changing those top-ranked dates. It recommends none of the three. This is an abstention improvement, not a dating-accuracy improvement: the challenge predictions remain wrong, and two are more than 49 years from the measured endpoint.

Performance varied substantially by series length:

| Window length | Windows | Known species: within ±2 | Unrestricted: within ±2 | Known species: recommendations | Unrestricted: recommendations | Errors over 49 years, known / unrestricted |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 50 rings | 165 | 35.2% | 23.0% | 6 (3.6%) | 4 (2.4%) | 77 / 98 |
| 100 rings | 161 | 72.0% | 62.7% | 24 (14.9%) | 25 (15.5%) | 24 / 44 |
| 150 rings | 136 | 84.6% | 82.4% | 40 (29.4%) | 40 (29.4%) | 13 / 16 |

The 50-ring result is a practical limit: a candidate was returned for every sample, but only 35.2% of known-species top choices were within two years. The matcher's recommendation policy abstained on most short windows. A high precision among those recommendations does not imply high dating coverage.

## Results by species

Counts include all window sizes. Site-family counts are normalized name groups, not a guarantee of independent ecological locations. Accuracy cells with very few families are exploratory and should not be treated as precision estimates.

| Species | Windows | Site families | Known species, within ±2 | Unrestricted, within ±2 | Unrestricted top reference has right species | Same-species reference coverage |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ABBA | 2 | 1 | 0.0% | 0.0% | 0.0% | 0.0% |
| ACSA | 2 | 1 | 0.0% | 0.0% | 0.0% | 0.0% |
| ACSH | 6 | 3 | 50.0% | 33.3% | 33.3% | 100.0% |
| BELE | 6 | 2 | 33.3% | 33.3% | 0.0% | 100.0% |
| CHTH | 56 | 20 | 51.8% | 41.1% | 44.6% | 100.0% |
| CYGL | 6 | 2 | 33.3% | 33.3% | 0.0% | 100.0% |
| CYOV | 3 | 1 | 33.3% | 33.3% | 0.0% | 0.0% |
| FRAM | 2 | 1 | 50.0% | 50.0% | 0.0% | 0.0% |
| FRNI | 11 | 6 | 18.2% | 9.1% | 9.1% | 100.0% |
| JUVI | 6 | 2 | 50.0% | 50.0% | 0.0% | 100.0% |
| LITU | 3 | 1 | 66.7% | 66.7% | 0.0% | 0.0% |
| PCRU | 89 | 16 | 70.8% | 55.1% | 55.1% | 100.0% |
| PIPA | 3 | 1 | 0.0% | 0.0% | 0.0% | 0.0% |
| PIRE | 6 | 2 | 50.0% | 50.0% | 16.7% | 100.0% |
| PIRI | 21 | 5 | 33.3% | 33.3% | 28.6% | 100.0% |
| PIST | 21 | 9 | 42.9% | 42.9% | 33.3% | 100.0% |
| QUAL | 15 | 4 | 53.3% | 46.7% | 20.0% | 100.0% |
| QUPR | 12 | 4 | 66.7% | 66.7% | 16.7% | 100.0% |
| QURU | 13 | 5 | 92.3% | 61.5% | 46.2% | 100.0% |
| QUSP | 41 | 15 | 63.4% | 46.3% | 48.8% | 100.0% |
| QUST | 3 | 1 | 66.7% | 66.7% | 0.0% | 0.0% |
| QUVE | 9 | 3 | 88.9% | 88.9% | 0.0% | 100.0% |
| THOC | 6 | 1 | 0.0% | 0.0% | 0.0% | 0.0% |
| TSCA | 120 | 35 | 81.7% | 78.3% | 81.7% | 100.0% |

The larger groups show a meaningful gain from species information for PCRU, QURU, QUSP and some other hardwoods. TSCA has strong results in both modes. Small groups have too few site families to support a species-wide claim. A value of zero in same-species reference coverage means family exclusion left that window with no reference of the indexed source species; the known-species mode may then use the matcher's fallback behavior.

## Method and limitations

- The known-species run passes the manifest species code to the matcher. The matcher's fallback behavior remains active if the species pool is sparse. The JSON records the selected reference species and same-species reference coverage separately.
- The unrestricted run passes no species filter. Its recommendation decision additionally requires same-taxon support at the exact candidate year from a second site family (correlation t-value `>= 5`, at least 50 years of overlap). Both modes use identical sample windows, fixed year bounds, and family-excluded references; the base matching search requires at least 30 years of overlap.
- Family exclusion applies the matcher's `_normalize_reference_family` helper to each site's name, falling back to its ID when no name is present. It excludes all indexed entries matching that normalized family and constructs the reduced index with `ChronologyIndex.subset()`, preserving a content fingerprint for each held-out reference set. The global index fingerprint and per-result held-out fingerprints are recorded in JSON. Selected `source_file` values are relative to the reference directory, and deterministic selection hashes that relative path, so case selection does not depend on the checkout's absolute location.
- The family rule is a proxy for provenance. NOAA study identifiers, collection history, or geographic neighborhoods could reveal additional related records that name normalization misses.
- The audit uses complete positive-width windows and treats the last RWL observation as the target year. It evaluates dating of measured series. It does not assess ring-boundary measurement error, bark status, felling year, species inference from an unknown specimen, or arbitrary climate and archaeological contexts.
- Metrics describe this snapshot. They are not confidence intervals or representative population estimates. The Northeast corpus is conifer-heavy and has repeated trees from the same sites. Long errors are counted for any top-1 prediction with an absolute offset greater than 49 years, whether or not the matcher recommends it.
- The three fixed challenge cases come from earlier development runs, not a new independent holdout. They are included as regression checks for dangerous historical recommendations. Their downgraded status should not be interpreted as evidence of calibrated uncertainty or general safety across species and eras.

For a species-specific release claim, collect independently verified measurements from multiple unrelated sites, hold out complete study/site families, publish results by window length, and report false recommendations and abstentions. External scans and known bark status are needed to assess felling-date claims.

## Reproduce

Run from the repository root with the development environment installed. The evaluation reads the local raw RWL files and can write a JSON record with each case and prediction:

```sh
python scripts/validate_species.py \
  --reference-dir data/reference \
  --output-json artifacts/species-validation.json
```

Run only the three fixed historical challenge series with:

```sh
python scripts/validate_species.py \
  --reference-dir data/reference \
  --challenge-cases \
  --output-json artifacts/species-validation-challenges.json
```

The study used the local 165-file Northeast RWL corpus. The script and helper tests are [validate_species.py](../scripts/validate_species.py) and [test_species_validation.py](../tests/test_species_validation.py). Refresh this report when reference data, the reference index or matcher policy changes.
