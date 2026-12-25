# Checking Dendro against previously unused tree-ring collections

**Historical results.** The [21 December rerun](validation/external-v2/README.md) compares these original data with the corrected 151-master bank on the same eligible inputs.

**13 December 2026 | Dendro 0.3**

The external study recovered the exact outer-ring year as the first choice in **837 of 1,634 cases (51.2%)** with the recorded taxon supplied. The software recommended only **102 dates (6.2%)**, all exact. Eastern hemlock accounted for 101 of them. Treat the first date as a lead for expert review, especially on short samples and historical oak.

**Metadata review, 21 December.** “Taxon supplied” means the original archive code was passed to the matcher. Harvard and NOAA use ACSA for different maples in these files. The [source audit](resources.md#findings-that-change-how-to-read-the-evidence) identifies 16 affected inputs, 14 reference files with questionable measurement types and four state discrepancies. The archived results still describe the original run. See [all collections](resources/external-collections.csv) and [results by code](resources/taxon-coverage.csv).

## What was new

Dendro compares measurements with reference chronologies and applies a decision policy. It has no fitted training set to subtract. The relevant question is whether the new measurements or related sites contributed to the reference bank or earlier evaluation.

- Five distinct tracked manifests in the available Git history used the same 165 site IDs. The additional study IDs and sites did not match the documented earlier samples. We skipped Harvard Forest EMS Tower and Goose Egg because of potential site overlap. The [screening rules](../data/external_validation/README.md) and selected measurements were frozen at `2cbc621` before scoring against `585415c`. The matcher, thresholds and production reference bank were unchanged.
- The overlap check compared eligible inputs with 6,971 archived series across 175 local RWL files, including repeats. It detected no shared qualifying 30-year width sequence with the prior data. All 39 series from NJ002 shared runs with measurements retained from NJ001 and were removed. The [selection record](../data/external_validation/selection.json) lists exclusions and input hashes.
- Publication checks found four shared papers involving 416 incoming cases. Repeated sites, field crews, related chronologies, modified copies or previous use outside the recorded history are still possible. These are external archive measurements, with dependent cases and differing strengths of date evidence. They now belong to the project's regression evidence. Reserve new collections for any future blind assessment.

## Sources and outcomes

The [source catalog](../data/external_validation/collections.json) lists investigators, publications, direct downloads and checksums for 71 files from 34 collections. After filtering, 33 collections contributed data across 20 taxonomic codes. The study covers measured ends from 1531 to 2016. Every search used 1500–2050. Only widths and optionally a taxon code reached the matcher, with a constant anonymous sample name and no bark assumption.

| Source | Cases | Exact with taxon | Exact without taxon | With taxon, errors ≥50 years | With taxon, recommended |
| --- | ---: | ---: | ---: | ---: | ---: |
| Living trees in NH and NY | 634 | 231 | 207 | 305 | 13 |
| NJ historical oak | 44 | 27 | 14 | 10 | 0 |
| Other NJ and PA archive series | 956 | 579 | 545 | 250 | 89 |
| Total | 1,634 | 837 | 766 | 565 | 102 |

**Living trees.** Neil Pederson's [North Round Pond](https://doi.org/10.6073/pasta/7052fc191d010bd025571c0cc6dc0603) and [Harvard Tract](https://doi.org/10.6073/pasta/b466cab64fe68b778be9325503d508f7) collections provide 475 distinct field trees in Pisgah State Forest, NH. [Rooster Hill](https://doi.org/10.6073/pasta/5b3c0e8d81ab38af9e412c6c3878ffcb) adds 159 in the Adirondacks. We required agreement between the inventory, core notes and annual measurements and selected one eligible core per tree. Mismatched years and unlabelled duplicate hemlock rows were excluded. The measured ends cluster in 2012–2015. The [North Round Pond metadata](https://harvardforest1.fas.harvard.edu/exist/apps/datasets/showData.html?id=HF409) flags dating difficulty for sugar maple. Survey dates constrain the endpoints, while interior ring assignments still rely on the contributing researchers.

**Historical oak.** Cook and Krusic's [Greater Hutchenson Forest region](https://www.ncei.noaa.gov/access/paleo-search/study/13951) and [northern New Jersey](https://www.ncei.noaa.gov/access/paleo-search/study/13952) collections contain historical timber measurements coded QUSP, a mixed oak designation. Of 37 series ending in the 1700s, 26 were exact with the code supplied. The 139-ring NJ008 series WGx09a ended in **1779**. It matched Boston Archaeological Timbers at 1779 with the code, even after excluding references sharing the source paper. Without the code the first year was 1889. That single success warrants caution. The 67-ring series WGx14a ended in 1776 and ranked 1619 first. No historical oak date passed the recommendation checks.

**Other archive series.** We used the [NOAA ITRDB](https://www.ncei.noaa.gov/products/paleoclimatology/tree-ring) raw measurements and compared the Tucson files to the accompanying annual tables. The tables represent the same data and provide a parsing check. The archive does not always identify which radii belong to the same tree. The counts describe series, not independent trees or buildings.

## What the controls show

- Among the 1,218 cases without an identified shared publication, 590 were exact (48.4%). Removing matching publication references from the other 416 searches reduced exact recoveries from 247 to 149. On historical oak the result dropped from 27 to 18 of 44. The smaller reference pool could explain some of this change. It does not establish copying.
- With taxon supplied, 846 cases were within two years and 565 first choices missed by at least 50 years. The 102 recommendations came from only 11 collections. Without taxon, 122 recommendations were exact out of 122 issued. No five-ring block shuffle received a recommendation in 1,634 controls. Shared observations and sparse representation limit precision estimates.
- For 50–99 rings, 62/473 first years were exact. For 100–149 rings the figure was 277/550 and for at least 150 rings it was 498/611. Species, sites and sample ages differ between bins. The [internal benchmark](validation-results.md) had a different mix of long and short samples, sites, eras and taxa. Its 87.9% first-choice rate does not generalize to these collections.
- Pooling independently aligned widths improved exact recovery over a single series in **884 matched trials**. There were 375 exact first choices using the first member, 434 by voting across three searches and 506 by pooling widths. Pooling reduced absolute error relative to the first member 291 times, increased it 151 times and tied 442 times. For 150 rings, pooling recovered 135/149, compared with 107/107 internally. The living-tree subset recovered 122/296 by pooling and 87/296 using one member. These tests supply the alignment, reuse some series across lengths, and do not establish that three timbers from the same building share annual rings.

## Reproduce or use the measurements

From the repository root at this revision, use the project environment and an internet connection on the first run.

```sh
uv sync --locked --extra dev
source .venv/bin/activate
python scripts/validate_external.py --fetch --workers 5 --export-samples
out=data/local_validation/external-v1
dendro date-classic "$out/samples/sample-8edee61721a5b504.csv" \
  --species QUSP --era-start 1500 --era-end 2050 --json
```

The [runner](../scripts/validate_external.py) verifies the input hashes and cohort before scoring. Omit `--fetch` on subsequent runs. The [worker setting](runtime.md#replaying-the-external-study) applies to both individual samples and replicate groups. Use `--verify-only --export-samples` to regenerate the anonymous CSVs and separate answer key without scoring. The archive `external-samples.zip` includes both. Keep the answer key hidden from the method being tested. Use `--screen-history` to recompute the sequence overlap check if all prior raw files are available. Otherwise the runner reuses the recorded history screen and verifies that the selected widths, identities and dates still hash identically.

A clean replay downloaded 71 files and reproduced the [per-sample predictions](validation/external-v1/predictions.csv), [replicate results](validation/external-v1/replicates.csv) and [summary](validation/external-v1/results.json) byte for byte. Six Harvard download paths were corrected during replay. No source bytes, selected cases or scoring rules changed. All 1,634 exported CSVs also passed a round-trip check through the CLI measurement loader.

## Next independent tests

The [survey list](resources.md#which-evidence-to-seek-next) includes named Vermont and New Hampshire projects, dated-building reports, field archives and a separate image benchmark.

[Canadian Forest Service TreeSource](https://treesource.nrcan.gc.ca/en/treerings) offers additional projects with site and measurement metadata. Reserve entirely new projects before changing thresholds. For image analysis, [UruDendro2](https://zenodo.org/records/15652452) supplies 53 loblolly pine cross-section photographs with manually delineated annual rings. Those annotations could test boundary placement separately from calendar dating. Neither resource contributed to the numbers above. Independently dated local building scans, especially pine, oak and chestnut, remain a priority.
