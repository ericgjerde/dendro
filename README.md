# Dendro 0.3

Dendro is a Python CLI for measuring tree rings and investigating possible calendar dates in the northeastern United States. It compares measured widths with site chronologies and reports a possible **outer-ring year**. An expert still needs to check the measurement path, biological plausibility, provenance and competing years.

Start with the [tree-ring resource inventory and evidence gaps](docs/resources.md) to find saved datasets, the species coverage table, candidate surveys and offline recovery instructions. The [paired validation](docs/validation/external-v2/README.md) covers the corrected maple codes, measurement types and states. The first choice was exact on 839 of 1,634 external series with species supplied. All 102 recommended years were exact.

Read the [external test on 1,634 new samples](docs/external-validation.md), [internal validation results](docs/validation-results.md), [species tables](docs/species-validation.md), [modernization plan](docs/platform-plan.md) and [original assessment](docs/codebase-assessment.md). See [runtime measurements and commands](docs/runtime.md) for batch dating, parallel validation and the historical correlation speedup.

## Start with the offline example

Use CPython 3.15 on macOS or Linux and [uv](https://docs.astral.sh/uv/). Run from the repository root. The tracked snapshot contains 149 precomputed whole-ring Northeast masters. The original 165-file snapshot remains available for historical replay. A fresh clone can run this example without downloading any tree-ring data.

```sh
uv sync --locked --extra dev
source .venv/bin/activate
dendro --version
dendro info --json
dendro date tests/fixtures/known_samples/nh001_297031.csv \
  --species PCRU --era-start 1500 --era-end 2000 --json
```

The example should recover 1971. The sample contributes to the reference snapshot, so this checks installation and report generation. Use the separate [holdout checks](docs/release-checklist.md) to measure accuracy. Installing a wheel provides the commands. When running outside the checkout, specify a reference directory containing a manifest or the underlying files with `--reference`.

## Measure and date a timber

```sh
dendro measure beam.2.tif --dpi 1200
dendro date beam.2.measurements.csv --orientation oldest_to_newest \
  --era-start 1650 --era-end 1850 --species TSCA --top 5 \
  --output beam.2.report.json --plot --json
```

1. Use the scanner's actual DPI and an interactive Matplotlib backend. Draw a path from bark toward pith, then press Enter. Press A for suggested boundaries. Left-click adds a boundary and right-click removes one. Review both ends and press Enter to export.
2. The default outputs are `beam.2.measurements.csv` and `beam.2.measurements.session.json`. Exported widths run **oldest to newest**. Version 2 sessions retain physical distances along the path. Legacy sessions preserve their original pixel and DPI convention.
3. A scan passed to `date` or `infer-materials` uses an existing measurement file next to it. Conflicting artifacts stop analysis. The software does not infer a species from the image.
4. For your own CSV use consecutive `ring_index,width_mm` rows. Preserve a missing interior observation as an indexed row with a blank width. Blank endpoints, duplicate or skipped coordinates, negative widths and infinities are rejected. Zero widths count as missing during conditioning. Confirm biological missing rings with an independent radius.
5. Choose the search interval from external evidence. Without context it defaults to 1600–1900. Supply both bounds together. Use `auto` only when order is uncertain. Specify `bark_to_pith` for widths in reverse order.

Use NOAA codes with `--species`. Sugar maple (*Acer saccharum*) is `ACSH` and silver maple (*Acer saccharinum*) is `ACSA`. The external validation runner translates Harvard HF409's sugar maple code in the corrected study. For your own CSV, check the source's scientific name before supplying a code.

### Interpret the evidence

| Status | Interpretation |
| --- | --- |
| `recommended` | The leading alignment passed the named policy's checks. Confirm it independently before relying on the date. |
| `ranked` | Inspect competing years and the correlation and segment plots. The winner can be decades or centuries off. |
| `inconclusive` | Recheck widths, order, era and reference coverage. Automatic material selection can also cause abstention. |

Only use `--bark-edge` when the actual outer edge is present. A recommended outer-ring year with that evidence can support a possible felling year. Reuse, seasoning, trimming and missing outer growth complicate construction dates.

- Supply a trusted species code with `--species`. Sparse networks can add explicitly labeled fallback searches and disable recommendations. `--material-group` strictly restricts the search to one group. Choose one of these filters or automatic selection. Use `--states NH,VT` to restrict the reference pool.
- With no species supplied, the current policy requires corroboration at the exact winning year from another named site family of the same taxon. The reference taxon alone cannot identify the unknown wood.
- JSON includes the candidate dates, reference and search details, failed checks, position warnings and snapshot fingerprint. A candidate's p-value describes one alignment. The full search examines many alignments. Nonfinite statistics appear as JSON null.
- Pass multiple files with shared settings to one `dendro date` call to load the references once. Each input gets its own report. Add `--cross-verify` to check whether at least two samples all have a recommended date for the same outer ring. Check that a shared endpoint is plausible before interpreting agreement.

## Experimental methods

**Aligned replicates.** When independent review establishes the same annual rings in multiple radii, pool their widths by geometric mean. Use the same species, oldest-first order, complete positive widths and the same interval on every radius. The command does no automatic synchronization. Never assume two timbers share a final year just because they came from the same building.

```sh
dendro date-coeval radius-a.csv radius-b.csv radius-c.csv --aligned \
  --species TSCA --era-start 1500 --era-end 2050
```

**Audit a proposed date.** The audit includes the ordinary dating report, an experimental family-based ranking, a one-year shift check for manual review and repeated full searches on block-shuffled measurements. It writes JSON and leaves the original widths and date decision intact.

```sh
dendro audit-date tests/fixtures/walpole/bp7s_measurements.csv \
  --species TSCA --era-start 1735 --era-end 1825 \
  --trials 99 --block-size 5 --seed 421 > bp7s-audit.json
```

Set `--trials 0` to skip permutations. A low exceedance fraction depends on the null model and the number of trials. It cannot tell you the probability that the winning date is correct. The [family-based ranking](docs/evidence-comparison.md) underperformed the primary matcher in testing.

**Walpole material groups.** The local late-1700s house profile explores hemlock, white pine, hard pine, oak and chestnut. It displays hypotheses only. `--auto-material` currently returns inconclusive because none of the groups has independent field calibration. Use a verified group if available.

```sh
dendro infer-materials tests/fixtures/walpole/bp7s_measurements.csv \
  --town Walpole --state NH --built-year-range 1760:1800 --member-type frame --json
dendro date tests/fixtures/walpole/bp7s_measurements.csv \
  --material-group hemlock --era-start 1735 --era-end 1825 --json
```

With Walpole context and no explicit era, Dendro extends the construction range by 25 years on each side. Inference intersects explicit bounds with that window and restricts reference states to the supported Northeast network.

## References and validation

Download [NOAA ITRDB](https://www.ncei.noaa.gov/products/paleoclimatology/tree-ring) references into a separate directory to keep the bundled baseline reproducible. Raw measurements (RWL) and standardized site chronologies (CRN) from the same source can share data.

```sh
dendro download --states nh,vt,ma --file-types rwl,crn --output data/samples/reference
dendro info --reference data/samples/reference --json
dendro parse data/samples/reference/nh/nh001.rwl
```

The default is the seven Northeast states. `--states` takes the code of any US state, and `canada` for all Canadian sites. To download the sites around a place, give its latitude and longitude. NOAA's [study search](https://www.ncei.noaa.gov/access/paleo-search/api) then finds them, so this sends the position to NOAA.

```sh
dendro download --near 43.2 -71.5 --radius 150 --species TSCA,PIST --output data/samples/nearby
```

A lost connection or a busy server gets three new attempts. A file is saved only if it is complete: it must have the size in NOAA's listing, and an error page is refused. If a file fails, run the same command again to get the missing files. Files already on disk do not change without `--overwrite`. The command names those that differ from NOAA's current files.

The [reference layer page](docs/reference-layer.md) explains how files are read and checked, which references are independent, and which problems NOAA's files have. Downloads report new, cached, failed and unparseable files. Changes to reference bytes and NOAA sidecars invalidate the snapshot. The [CRN validation corpus](docs/crn-validation.md) is separate from production. Its Tennessee chestnut records validate parsing and metadata. Northeastern chestnut dating still needs local evidence.

Use [local scan validation](docs/local-scan-validation.md) to register known-date cases, record reference exclusions and run `dendro validate-suite`. Scan replay checks saved human-reviewed boundaries. Testing automatic boundary selection requires independent annotations. The [release checklist](docs/release-checklist.md) lists commands for tests, locked builds, holdouts and full-corpus experiments.
