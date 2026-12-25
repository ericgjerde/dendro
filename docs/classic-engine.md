# The classic engine and its tools

`dendro date-classic` is the dating method of Dendro 0.3. It compares measured widths with one site chronology at a time and reports the best correlation. `dendro date` has replaced it, because the [network engine](network-engine.md) uses all sites at once and states a probability. Use the classic engine to repeat earlier results or to compare two independent methods.

The [external test on 1,634 samples](external-validation.md), the [internal validation results](validation-results.md) and the [species tables](species-validation.md) show how well it works. In the [paired validation](validation/external-v2/README.md), its first choice was exact on 839 of 1,634 external series with species supplied. All 102 recommended years were exact. The [runtime page](runtime.md) has commands for batch dating and measured times.

## Check the installation

The repository contains 149 precomputed whole-ring Northeast masters, so this example needs no download. The original 165-file snapshot remains available for historical replay.

```sh
dendro date-classic tests/fixtures/known_samples/nh001_297031.csv \
  --species PCRU --era-start 1500 --era-end 2000 --json
```

The result should be 1971. The sample is part of the reference snapshot, so this shows only that the installation works. The [release checklist](release-checklist.md) has the holdout checks that measure accuracy. When you run the command outside the checkout, give a reference directory with `--reference`.

## Date a series

```sh
dendro date-classic beam.csv --orientation oldest_to_newest \
  --era-start 1650 --era-end 1850 --species TSCA --top 5 \
  --output beam.report.json --plot --json
```

- For your own CSV use consecutive `ring_index,width_mm` rows. Keep a missing ring inside the series as an indexed row with a blank width. Blank endpoints, duplicate or skipped coordinates, negative widths and infinities are rejected. Zero widths count as missing.
- Choose the search interval from external evidence. Without context it is 1600–1900. Supply both bounds together.
- A scan uses an existing measurement file next to it. Conflicting files stop the analysis.
- Use NOAA codes with `--species`. Sugar maple (*Acer saccharum*) is `ACSH` and silver maple (*Acer saccharinum*) is `ACSA`. Check the scientific name in the source before you supply a code.
- Use `auto` as the orientation only when the order is uncertain, and `bark_to_pith` for widths in reverse order.

### Interpret the evidence

| Status | Interpretation |
| --- | --- |
| `recommended` | The leading alignment passed the named policy's checks. Confirm it independently before relying on the date. |
| `ranked` | Inspect competing years and the correlation and segment plots. The winner can be decades or centuries off. |
| `inconclusive` | Recheck widths, order, era and reference coverage. Automatic material selection can also cause abstention. |

Use `--bark-edge` only when the actual outer edge is present.

- Supply a trusted species code with `--species`. Sparse networks can add labeled fallback searches and disable recommendations. `--material-group` strictly restricts the search to one group. Choose one of these filters or automatic selection. Use `--states NH,VT` to restrict the reference pool.
- With no species supplied, the policy requires corroboration at the exact winning year from another named site family of the same taxon. The reference taxon alone cannot identify the unknown wood.
- JSON includes the candidate dates, reference and search details, failed checks, position warnings and snapshot fingerprint. A candidate's p-value describes one alignment. The full search examines many alignments. Nonfinite statistics appear as JSON null.
- Pass multiple files with shared settings to one call to load the references once. Each input gets its own report. Add `--cross-verify` to check whether at least two samples all have a recommended date for the same outer ring. Check that a shared endpoint is plausible before you interpret agreement.

## Experimental methods

**Aligned replicates.** When independent review establishes the same annual rings in multiple radii, pool their widths by geometric mean. Use the same species, oldest-first order, complete positive widths and the same interval on every radius. The command does no automatic synchronization. Never assume two timbers share a final year just because they came from the same building. `dendro compare-radii` finds the common rings of several radii by itself.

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

Set `--trials 0` to skip permutations. A low exceedance fraction depends on the null model and the number of trials. It cannot tell you the probability that the winning date is correct. The [family-based ranking](evidence-comparison.md) underperformed the primary matcher in testing.

**Walpole material groups.** The local late-1700s house profile explores hemlock, white pine, hard pine, oak and chestnut. It displays hypotheses only. `--auto-material` returns inconclusive because none of the groups has independent field calibration. Use a verified group if available.

```sh
dendro infer-materials tests/fixtures/walpole/bp7s_measurements.csv \
  --town Walpole --state NH --built-year-range 1760:1800 --member-type frame --json
dendro date-classic tests/fixtures/walpole/bp7s_measurements.csv \
  --material-group hemlock --era-start 1735 --era-end 1825 --json
```

With Walpole context and no explicit era, the search extends the construction range by 25 years on each side. Inference intersects explicit bounds with that window and restricts reference states to the supported Northeast network.

## References

The classic engine reads a folder of archive files. Download [NOAA ITRDB](https://www.ncei.noaa.gov/products/paleoclimatology/tree-ring) files into a separate directory to keep the bundled baseline reproducible. Raw measurements (RWL) and standardized site chronologies (CRN) from the same source can share data.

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

The [reference layer page](reference-layer.md) explains how files are read and checked, which references are independent, and which problems NOAA's files have. Changes to reference bytes and NOAA sidecars invalidate the snapshot. The [CRN validation corpus](crn-validation.md) is separate from production. Its Tennessee chestnut records validate parsing and metadata.

## Scans with a known date

Use [local scan validation](local-scan-validation.md) to register cases with a known date, record reference exclusions and run `dendro validate-suite`. Scan replay checks saved human-reviewed boundaries. Testing automatic boundary selection requires independent annotations.
