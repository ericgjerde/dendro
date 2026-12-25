# What changed after correcting the reference data?

**21 December 2026 · Dendro 0.3 · Paired validation**

With species supplied, the first candidate matched the measured outer-ring year in **839 of 1,634 cases (51.35%)**, up from **837 (51.22%)**. The gain was **0.12 percentage points** using unrounded rates. Both new exact dates remained ranked for review. The same 102 cases received recommendations, all exact. Eastern hemlock accounted for 101 of them.

The improvement is small. The same trees and sites contribute multiple observations, and we identified the metadata problems after seeing the original results. Treat this as a regression check. It cannot establish improved accuracy on new timbers.

## Same samples and decision rules

The [original study](../../external-validation.md) and this run used the same 71 input files, source labels at selection, 33 contributing collections, 1,634 cases, 884 aligned triples, 1500–2050 search interval, automatic orientation for individuals and decision policy `2026.12-assisted-ranking-v3`. We reran the overlap check against all 175 historical files, including the 14 removed from matching. No qualifying overlap appeared. No threshold, chronology value or expected date changed.

| Individual search | Exact v1 → v2 | Became exact | Lost exact | Within 2 years | Errors ≥50 years | Exact among v2 recommendations |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Species supplied | 837 → 839 | 2 | 0 | 846 → 848 | 565 → 558 | 102/102 |
| Species withheld | 766 → 766 | 8 | 8 | 775 → 779 | 616 → 600 | 122/122 |
| Species supplied, shared publication references removed | 739 → 740 | 3 | 2 | 745 → 746 | 645 → 640 | 101/101 |

- The species-supplied search changed 50 first-choice years. Thirty moved closer to the recorded date and 20 moved farther away. Twelve errors dropped below 50 years and five crossed into the 50-year error group. **HF409/NRP2029n** moved from 1968 to 2013 and **NJ003/TPH09b** from 1971 to 2000. The latter missed again when references sharing a publication were withheld.
- The unrestricted search changed 111 first-choice years. Eight new exact recoveries offset eight losses. The recommended cases were unchanged in all three searches. The 1,634 shuffled controls produced no recommendations.
- Across the same 884 triples, exact recovery was 375 → 375 for the first member, 434 → 436 for voting and 506 → 507 for the geometric mean. The windows reuse material across lengths.

Compare [v1 predictions](../external-v1/predictions.csv) with [v2 predictions](predictions.csv) by study and series. The [replicate rows](replicates.csv) identify all three members at each length. [Full results](results.json) include cohorts, species, lengths and publication controls.

## Which correction helped?

1. **Measurement type.** The [14 alternate files](../../resources/alternate-channels.csv) comprise nine density files and five earlywood or latewood widths. All 500 series-ID occurrences also appear in their respective parent files across ME005, ME010, ME015 and ME037. IDs can repeat across channels. The [NOAA templates](../../resources/reference-sources.csv) describe the variables as total width in millimeters even where the parameter says density. We excluded those channels from matching and holdout selection without guessing a density conversion. Their original bytes and hashes remain available for historical overlap checks. The bank retains 151 whole-ring masters. With source species codes unchanged, [this run](width-only-results.json) recovered both extra exact years and reduced large errors from 565 to 561.
2. **Maple codes.** Only one of the 15 shared codes had a [name conflict](../../resources/taxon-coverage.csv). Harvard HF409 uses ACSA for sugar maple. Its 16 records now use NOAA ACSH for matching. NOAA ACSA still identifies silver maple. Four first-choice years changed relative to the width-only run. Large errors on these 16 cases went from 10 in v1 to 12 with the corrected bank alone, then to 9 after translation. **Zero of 16** were exact in all three runs. The full sugar maple group recovered only 3 of 129 with no recommendations. Additional independently dated maple sites are a priority. See [survey leads](../../resources.md#which-evidence-to-seek-next).
3. **Location.** The parser now reads the NOAA location field or the Tucson location record. A station ID of ME and an investigator named Ma previously triggered false state assignments. All 165 raw files matched the archived NOAA locations on recheck. Wonderland (ME037, ME037E, ME037L) belongs in Maine and Mohonk Preserve (NY026) in New York. The two partial-width Wonderland files remain excluded. The external searches used no state filter, so this correction did not contribute a date gain.

The [16 original-code rows](width-only-maples.csv) replace the matching rows in v2 to reproduce the intermediate result. All other individual rows and the complete replicate file matched v2 exactly.

## Internal checks

We reran the fixed-era family holdout and the species study on the previous revision (`de42c29`) and the corrected bank. The original tests included 96 alternate-channel series and 42 alternate-channel windows. Comparing only [identical retained cases](internal-pairs.csv) avoids counting dropped samples as improved performance. Pair by mode, site, series and length, and verify the expected year.

| Test | Shared cases | Exact v1 → v2 | Gained / lost | Within 2 years | Errors ≥50 years |
| --- | ---: | ---: | ---: | ---: | ---: |
| Source family withheld | 1,025 | 892 → 894 | 6 / 4 | 901 → 902 | 78 → 72 |
| 50, 100 or 150 rings with species | 420 | 256 → 257 | 4 / 3 | 263 → 263 | 101 → 105 |
| Same windows without species | 420 | 221 → 220 | 1 / 2 | 228 → 228 | 144 → 140 |

The eight-case release check remained at 7 exact. Both evaluable Walpole cases passed. Four missing scans remain untested. The raw-data test suite passed 432 tests. A clean checkout passed 418 with 14 expected skips. A fresh wheel install recovered the 1971 example. Do not combine these denominators with the external study.

## Reproduce the comparison

Use the [locked environment](../../release-checklist.md). The [runner](../../../scripts/validate_external.py) defaults to v1 for historical replay. The first command can reuse the cache or fetch missing inputs. Add `--screen-history` to repeat the overlap check when the complete original RWL corpus is installed. Without it the [selection lock](../../../data/external_validation/selection.json) supplies the original screen.

```sh
python scripts/validate_external.py --study v1 --fetch --workers 8
inputs=data/local_validation/external-v1/inputs
python scripts/validate_external.py --study width-only --inputs "$inputs" --workers 8
python scripts/validate_external.py --study v2 --inputs "$inputs" --workers 8
for f in predictions.csv replicates.csv results.json; do
    cmp "data/local_validation/external-v2/$f" "docs/validation/external-v2/$f"
done
```

Each study loads its own frozen catalog, [v1](../../../data/external_validation/reference-v1.json) or [v2](../../../data/external_validation/reference-v2.json). Changes to the live [reference manifest](../../../data/reference/.dendro-reference-manifest.json) do not reach a replay. The [v2 lock](../../../data/external_validation/corrections-v2.json) pins the v2 catalog and a second sample digest after code translation. Both variants verify the original selection first. The [release commands](../../release-checklist.md#larger-local-experiments) reproduce the internal studies with the 165 original raw files.
