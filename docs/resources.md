# Tree-ring sources, surveys and evidence gaps

**Inventory checked 21 December 2026 · Dendro 0.3 · external study v1**

Start with the [34 collections considered](resources/external-collections.csv), [165 reference files](resources/reference-sources.csv) or [coverage by taxon code](resources/taxon-coverage.csv). These tables link the measurements to the [published results](external-validation.md). The December 13 study is complete. Its 1,634 measurements are now regression cases. Keep future test projects separate from calibration data and the reference bank.

The [21 December correction and rerun](validation/external-v2/README.md) fixed the three metadata issues below. It left 151 whole-ring masters. Since 25 December the active index also has positions, more elevations and corrected site names, and two of these masters are excluded because their files are wrong. See the [reference layer](reference-layer.md). The values of the other 149 masters did not change. The source inventory and its first-choice counts describe v1 so the original decisions remain auditable.

## What is saved

| Material | Available from Git | Additional files on the research machine |
| --- | --- | --- |
| Production references | [Master values, depth, years, positions, source IDs and hashes](../data/reference/.dendro-reference-manifest.json). The [original snapshot](../data/external_validation/reference-v1.json) retains all 165 masters. The [corrected snapshot](../data/external_validation/reference-v2.json) is the frozen bank of the second external replay. The [reference inventory](resources/reference-sources.csv) adds NOAA collection IDs, scientific names, parameter labels, geography, source links and metadata hashes. | 165 original Tucson RWL files. The preservation archive also contains a separately stored NOAA metadata and annual data table for each file. |
| External study | [Catalog](../data/external_validation/collections.json) with investigators, publications, URLs and hashes for 71 files. [Selection record](../data/external_validation/selection.json) with exclusions and duplicate IDs. [Protocol](../data/external_validation/README.md) with controls and group construction. | 31 NOAA measurement files and 31 annual tables, plus nine Harvard Forest tree, core and annual measurement tables. Three additional Harvard data dictionaries were captured for this audit. |
| Predictions and evaluation | [Individual predictions](validation/external-v1/predictions.csv), [884 aligned comparisons](validation/external-v1/replicates.csv) and [aggregates](validation/external-v1/results.json). These contain answer information. | 1,634 anonymous measurement CSVs, a separate answer key, and the original export ZIP containing both. |
| Other fixtures | [Walpole source files](walpole-open-data-sources.md), [chronology parser checks](crn-validation.md), [small regression samples](../tests/fixtures/holdouts/README.md) and the [Walpole test specification](../tests/fixtures/walpole_benchmark_v1.json). | Local scans and sessions belong under the [known-date intake workflow](local-scan-validation.md). The bundled BP7S [scan record](../tests/fixtures/walpole/bp7s_scan.json) is a placeholder. |

### What else the files can tell us

- **Tree and core quality.** The Harvard tables retain collection date, status, diameter, canopy, tree and core IDs, measured and observed endpoints, pith, gaps, missing or false rings, reaction wood and comments where recorded. Join using the study, plot, tree and core identifiers. These support error analysis by core quality. Record unknown fields as unknown.
- **Calendar evidence.** Preserve annual coordinates, original units, missing-value conventions, source bytes, change history and the distinction between measured end, bark edge, harvest and construction. A NOAA annual table and its RWL are two encodings of the same observations. CRNs are site chronologies. Keep related files together in any split.
- **Future field work.** Save unedited scans, DPI or scale, boundary coordinates, reader corrections, radius orientation, independent species evidence, edge condition, specimen and building IDs, evidence for the date, and permissions for use or redistribution. Keep locations and answer keys out of the inputs. A building date alone cannot label each timber's last ring.

### Local preservation and recovery

The two archives in `data/local_validation/preservation-2026-12-21/` are **local only**. The [SHA-256 checksums](resources/archive-sha256.txt) are committed. No off-machine backup is implied.

- `measurements-only.zip` contains only the 1,634 numbered width sequences, each with `ring_index,width_mm`. Use this copy when the scorer should receive no labels. Keep the original `external-samples.zip` away from the scorer because it includes the key.
- `replay-sources.zip` contains the source files, protocol, snapshot, fixtures, answer key, result tables, inventories, separate metadata directory and an internal checksum list. Use a fresh scratch directory. Keep the additional metadata outside `data/reference` to preserve the frozen fingerprint. Retain original citations and check each provider's terms before sharing.

The restore check used the [runner](../scripts/validate_external.py) at `284cafe` and the locked Python environment. It verified 449 files, repeated the historical overlap screen and regenerated the key, all measurement CSVs and all three result files byte for byte, offline. From the repository root with the environment activated, reproduce it without overwriting local work.

```sh
set -e
saved="$PWD/data/local_validation/preservation-2026-12-21"
checks="$PWD/docs/resources/archive-sha256.txt"
(cd "$saved" && shasum -a 256 -c "$checks")
scratch=$(mktemp -d)
git archive 284cafe scripts src | tar -xf - -C "$scratch"
unzip -q "$saved/replay-sources.zip" -d "$scratch"
(
    cd "$scratch"
    shasum -a 256 -c SHA256SUMS
    export PYTHONPATH="$PWD/src"
    python scripts/validate_external.py --screen-history --workers 8 --export-samples
    for f in predictions.csv replicates.csv results.json; do
        cmp "docs/validation/external-v1/$f" "data/local_validation/external-v1/$f"
    done
)
```

Without the local archives, follow the [download and replay steps](external-validation.md#reproduce-or-use-the-measurements). The separate historical overlap check requires all prior raw files. A hash can verify a recovered file but cannot restore missing bytes.

## Findings that change how to read the evidence

1. **A matching code can mean a different species.** [Harvard HF409](https://harvardforest1.fas.harvard.edu/exist/apps/datasets/showData.html?id=HF409) uses ACSA for sugar maple, *Acer saccharum*. The bank's only ACSA entry, [NY052](https://www.ncei.noaa.gov/pub/data/paleo/treering/measurements/northamerica/usa/ny052-rwl-noaa.txt), labels silver maple, *Acer saccharinum*. Three NOAA sugar maple references use ACSH, including [NY048](https://www.ncei.noaa.gov/pub/data/paleo/treering/measurements/northamerica/usa/ny048-rwl-noaa.txt). All 16 HF409 ACSA cases missed the exact year with the code supplied. None received a recommendation. This identifies an ambiguity in the filter and the published representation flag. It does not establish why the predictions missed. V2 translates only HF409 ACSA to ACSH. The 16 cases still had no exact dates or recommendations. See `dendrochronology-4rc` and follow-up `dendrochronology-51x`.
2. **165 reference files represent 151 NOAA collections.** Nine files carry density keywords and five carry partial-width keywords across ME005, ME010, ME015 and ME037. Some [NOAA metadata](https://www.ncei.noaa.gov/pub/data/paleo/treering/measurements/northamerica/usa/me005x-rwl-noaa.txt) call the parameter maximum density while the variable rows say total width. Verify the channel and units before pooling. The 14 flagged references won 21 searches with a supplied code and 42 unrestricted searches. None of these first choices were exact or recommended. The same sample may occur in both counts. Removing those files could change other rankings too. The [channel audit](resources/alternate-channels.csv) records shared series IDs and conflicting variable units. The [width-only comparison](validation/external-v2/width-only-results.json) isolates the change in matching. See `dendrochronology-lnl`.
3. **Four state labels disagree.** The snapshot puts ME037, ME037E and ME037L in Massachusetts and NY026 in Maine. NOAA places [Wonderland](https://www.ncei.noaa.gov/pub/data/paleo/treering/measurements/northamerica/usa/me037-rwl-noaa.txt) in Maine and [Mohonk Preserve](https://www.ncei.noaa.gov/pub/data/paleo/treering/measurements/northamerica/usa/ny026-rwl-noaa.txt) in New York. V2 corrects state filtering, and all 165 source locations were checked against NOAA. The external study used no state filter. See `dendrochronology-w7e`.
4. **Previously seen data can look new.** Eight of the ten supplemental Walpole RWL files match reference bytes exactly. Only the two Tennessee chestnut files are outside that snapshot. The external screen also removed 39 NJ002 series overlapping NJ001. HF407 and HF408 were set aside for possible site overlap. With publication-linked masters withheld, exact recovery fell from 247 to 149 in the 416 affected cases. See [controls and limitations](external-validation.md#what-the-controls-show).

## Which evidence to seek next

The following are survey leads reviewed on 21 December. None contributed to v1. Project counts come from their catalogs and have not passed our overlap, length or date checks. No data agreements or access requests were submitted.

| Priority and question | Candidate sources | What to save or verify first |
| --- | --- | --- |
| 1. Can we date actual late-1700s New Hampshire timbers? | Oxford's [Bean House](https://www.dendrochronology.us/BNNHx1.html) has multiple oak felling seasons in 1788–1793. [Gilman Garrison House](https://www.dendrochronology.us/GGH.html) documents reuse. The [Hudson-Mohawk report index](https://www.hmvarch.org/dendro.html) offers other structural leads. | Seek permission for sample-level widths, scan images, member IDs, edge notes, laboratory dates and reference lineage. Reserve whole buildings. Record uncertain cases such as the [23-ring Fort Frederick post](https://hmvarch.org/dendro/ny-albany-stockade-posts-dendro.pdf) separately. |
| 2. Can independent radii improve pine and oak recovery? | Vermont's DendroEcological Network [project 33](https://www.uvm.edu/femc/dendro/project/33) covers white pine and hemlock, with 507 trees reported. [Project 35](https://www.uvm.edu/femc/dendro/project/35) lists 53 white oaks and 108 cores. | Prioritize project 33. Verify units, newest-first columns, shared tree IDs, missing rings and exclusions. Compare single radii and aligned pooling on held-out plots. Never assign adjacent cores to different splits. |
| 3. Where do we lack species coverage? | [Hubbard Brook project 17](https://www.uvm.edu/femc/dendro/project/17) covers beech and sugar maple in NH. [Vermont project 70](https://www.uvm.edu/femc/dendro/project/70) covers American chestnut. | Preserve treatment groups and source taxonomies. Project 70 previews 2010–2018 growth, below the v1 minimum of 50 positive rings. Seek long historic Northeast chestnut series separately. |
| 4. Does the approach transfer to other regions? | [Canadian Forest Service CFS-TRenD](https://treesource.rncan.gc.ca/en/treerings) includes inventory and targeted collections, with access conditions by project. | Look first in Québec and New Brunswick. Choose eligible, unrelated projects before scoring. Save access terms, project, plot, taxon, core identifiers and crossdating provenance. Lock a new test before altering the method. |
| 5. Can we measure ring boundaries reliably? | [UruDendro2](https://zenodo.org/records/15652452) provides 53 annotated loblolly pine sections from Uruguay. [Harvard Forest's physical archives](https://harvardforest.fas.harvard.edu/data-archives/sample-archives/) include tree cores. | Compare detected boundaries with hand annotations, then separately test scans of known-date local material. Check specimen availability and permissions. Image agreement alone cannot verify a calendar date. |
| 6. Which species are plausible locally? | [HF307](https://harvardforest1.fas.harvard.edu/exist/apps/datasets/showData.html?id=hf307) documents a 1929–1930 Pisgah survey of forest plots and stumps. | Retain survey location, era, sampling method and composition as context. Keep these records out of the annual-width benchmark. Check for geographic overlap with HF409 and HF410. |

**Immediate gaps.** The [coverage table](resources/taxon-coverage.csv) shows five external codes with no same-code reference (122 cases) and nine bank codes without an external case, including pitch pine. White pine recovered 10/43 exact first dates with the code supplied and received zero recommendations. Historical oak recovered 27/44 with zero recommendations. Hemlock accounts for 101 of 102 recommendations across the entire supplied-code study. The four missing [Walpole scan cases](../tests/fixtures/walpole_benchmark_v1.json) are white pine, hard pine, oak and chestnut. The original hemlock example still needs an actual field scan.

## Reading the tables

The inventories join the frozen [predictions](validation/external-v1/predictions.csv) to the [catalog](../data/external_validation/collections.json) by study and to the [v1 snapshot](../data/external_validation/reference-v1.json) by reference ID. The audit checked every original source hash. New NOAA templates were linked by raw-file URL, landing page and code. The Harvard data dictionaries supply the study-specific names. The metadata hashes refer to the retrieved files, which may change upstream.

- In [external collections](resources/external-collections.csv), the date range covers retained measured ends. Blank results indicate no retained cases. The publication exclusion column counts linked references. Cases without identified links reuse their original supplied-code predictions in the exclusion analysis.
- In [reference sources](resources/reference-sources.csv), first-choice counts describe which file won each search. They cannot measure the standalone accuracy of that reference. Review flags identify metadata discrepancies. Raw and companion file hashes are distinct.
- In [taxon coverage](resources/taxon-coverage.csv), coverage refers to literal codes and scientific names without author suffixes. Mixed oak (QUSP) is a group. The table preserves reported codes, including the maple conflict. Empty results differ from zero successes.

Use the [internal tests](validation-results.md), [species study](species-validation.md), [alternative scoring experiment](evidence-comparison.md), [runtime checks](runtime.md) and [research plan](platform-plan.md) for their respective questions. The [April gap analysis](corpus-gap-analysis.md) describes a superseded evaluation. Avoid combining counts from overlapping studies.
