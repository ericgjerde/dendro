# Dendro codebase assessment

The [implementation plan](platform-plan.md) and [validation results](validation-results.md) describe the changes made after this assessment.

Reviewed 11 December 2026 at `2a827e7` on `codex/shippable-v1-remediation`. The checkout contained 165 raw Northeast RWL files and the same reference manifest as the Git snapshot. The assessment covers the CLI, reference ingestion, crossdating, Walpole inference, imaging, plots, validation, packaging and CI.

I would use the matcher for supervised investigation of clean, correctly ordered measurements. **I would delay a public release** until the tool preserves missing rings, requires explicit evidence for felling claims, and can abstain reliably on material identification. Keep the numerical core and prioritize input validation and reporting.

## How well dating works

I ran the [corpus sweep](../src/dendro/crossdating/benchmark.py) and two sensitivity checks on the same 1,121 series from 91 files. Each search knew the indexed species, allowed the normal fallback policy, tried both orientations, required 30 overlapping rings and retained up to 20 candidates.

| Exclusion and outer-ring search window | Exact first choice | Within two years | Exact among recommended |
| --- | ---: | ---: | ---: |
| Source file, true series span extended by 50 years at each end | 1,035 | 1,042 (93.0%) | 601/601 |
| Site family, same window | 989 | 1,002 (89.4%) | 513/513 |
| Site family, fixed 1500–2050 | 985 | 994 (88.7%) | 513/513 |

For the stricter checks I excluded every entry whose site name matched the source after the matcher's `_normalize_reference_family` transformation. This is a proxy for shared provenance. It can miss related records or group unrelated ones. Four of five release examples matched another record from the same named family, including Nancy Brook and its recollection. All five still recovered the exact year with the stricter exclusion.

The distinction between **ranked** and **recommended** is useful. In the standard sweep 22 first choices missed by at least 50 years, all ranked only. I would retain the date thresholds. Track exact-year precision and the share of samples receiving a recommendation separately. The benchmark reports two unmet precision targets for hardwood and sparse references because neither produced a recommendation. Treat that precision as undefined and set an explicit coverage target where appropriate.

These results apply to the selected reference corpus. Hemlock and red spruce account for 808 cases. Eligibility requires an end year of at least 1800, so the sweep contains no samples ending in 1779. Series from a shared site are correlated, and the sweep uses the project's own reference pool. Independent scan data is still needed.

## Why I would pause automatic material selection

The [inference engine](../src/dendro/materials/inference.py) can recommend a material when its date is merely ranked. It combines a context prior, the best dating score, reference availability and the gap to another year. The best scores come from searches over very different numbers of references. A well-represented group has more opportunities to find an attractive match.

I took one 79-ring window covering 1701–1779 from every series with complete, positive widths for those years. I withheld the source site family and used the Walpole frame profile, 1760–1800 construction range, automatic orientation and the CLI's default 1600–1900 search. I assigned that context to regional records for a stress test. The table covers the 227 windows that map to supported material groups. Establishing field accuracy requires independently identified Walpole timbers.

| Indexed group | Windows | Recommended hemlock | No material recommendation |
| --- | ---: | ---: | ---: |
| Hemlock | 176 | 163 | 13 |
| White pine | 15 | 11 | 4 |
| Hard pine | 24 | 19 | 5 |
| Oak mapped by the current profile | 12 | 9 | 3 |

The engine ranked hemlock first on all 51 pine and oak windows from 14 source files. It recommended hemlock on 39. Following automatic selection recovered the date within two years on just 2 of those 51, counting abstentions as unrecovered. Supplying the indexed species recovered 15 of 51. None of those 39 incorrect material recommendations produced a recommended date.

I also shuffled the 79 BP7S widths 100 times, preserving the distribution and destroying their calendar order. The engine recommended hemlock 83 times. The CLI supplies its default era even when a construction range is given. The benchmark instead extends the construction range by 25 years on each side. Using that narrower 1735–1825 window produced 98 hemlock recommendations on the same permutations.

**Keep material suggestions exploratory.** Before enabling automatic filtering, measure per-group precision, abstention, and false recommendations on shuffled, unsupported and independent known-material cases. Compare each group's best score with the distribution it gets on controls under the same search conditions. Resolve the 15 `QUSP` entries that the profile excludes even though the [inventory](../data/walpole_open_sources/manifest.json) identifies MA009 as oak. Track this in `dendrochronology-wvr` and `dendrochronology-3kn`.

## Findings to fix before release

| Priority | Reproduced behavior | Change I recommend |
| --- | --- | --- |
| P1 · `dgm` | The [CSV loader](../src/dendro/reference/tucson_parser.py) drops rows with missing widths. Clearing only ring 409 of the 411-ring NH001 CSV changed the recommendation from 1971 to 1970 with no warning. | Preserve interior gaps in the time axis or reject the file with the offending row. Validate ring indices and calendar years before reducing inputs to arrays. |
| P1 · `01v` | [The CLI](../src/dendro/cli/main.py) assumes bark is present, even for a plain CSV. It reported a possible felling year. A recommended sample plus a five-ring inconclusive sample produced `agreement=true`. Without `--cross-verify`, multiple files yielded only the first report. | Require positive bark evidence. Preserve per-sample outcomes and require at least two comparable dates for agreement. Report incomplete comparisons explicitly. |
| P1 · `3kn` | With the NH001 fixture, `--material-group hemlook` searched all species and recommended red spruce. Valid `chestnut` returned ranked red spruce through broad fallback. | Reject unknown groups and incompatible options. Keep manual and automatic group filters strict. Report insufficient coverage when a group has no usable references. |
| P1 · `pm4` | For `beam.2.tif` the resolver selected `beam.session.json` before `beam.2.measurements.csv`. On a synthetic 16-bit TIFF using levels 44–220 the [viewer](../src/dendro/imaging/viewer.py) loaded all zeros and found no boundaries. The [detector](../src/dendro/imaging/ring_detector.py) found all 11 internal transitions. | Bind artifacts to the full scan stem, verify session provenance and use one bit-depth-aware preprocessing and sampling path for interactive and batch analysis. |
| P1 · `qlo` | Changing expected Walpole years to 1690 in a temporary suite yielded zero passes and exit code 0. The [runner](../scripts/validate_crossdating.py) unconditionally succeeds for Walpole and sweep runs. Its Walpole path can date a group after inference abstains. | Share the production selection and era logic. Fail required-case regressions and unexpected skips. Keep exploratory sweeps explicitly separate from release checks. |
| P2 · `ah1` | Python 3.9 fails importing [plots](../src/dendro/visualization/plots.py) and the validation script because they evaluate union annotations immediately. A perfect self-match emitted `Infinity`, which strict JSON rejects. | Postpone annotation evaluation or adjust the declared Python floor. Test the installed wheel at that floor. Encode nonfinite statistics explicitly and serialize with `allow_nan=False`. |
| P2 · `kad` | Adding a NOAA sidecar after indexing left species empty. The [index](../src/dendro/reference/chronology_index.py) checks only reference files for staleness. The [downloader](../src/dendro/reference/downloader.py) counts cached files as downloads and continues on individual request errors. | Track sidecars and a reference snapshot identifier, report failed and cached artifacts separately, and write downloads atomically. |

Issue suffixes in the table refer to `dendrochronology-<suffix>` in [Beads](../.beads/issues.jsonl).

## Engineering assessment

- **Keep the core.** The correlation implementation checks jointly observed years, protects against nearly constant windows and handles gaps in adjacent-year statistics. The separation of conditioning, scoring and recommendation policy makes the results inspectable. Cached, read-only reference arrays and versioned manifests support fast offline use.
- **Consolidate decisions before splitting files.** The CLI, serial and parallel benchmark paths, and Walpole runner each reconstruct parts of the search. Introduce one analysis function that receives validated measurements, resolves the search constraints and emits the report. Let Click, plots and benchmarks consume that report. Include effective filters, search window, input warnings, reference fingerprint and failed recommendation criteria. Label per-alignment p-values so readers do not interpret them as confidence in the winning date across the whole search.
- **Test the actual workflow.** The Walpole suite passed two representations of BP7S. Four other cases skipped. The scan is a [placeholder](../tests/fixtures/walpole/bp7s_scan.json) and the runner reads saved widths. Add real scan-to-session tests, check agreement with manually verified measurements and exercise the local intake runner planned in `dendrochronology-zjo`. The CLI plot also leaves the correlation profile empty because it never receives the lag series.
- **Make CI informative without raw downloads.** Store small held-out measurement fixtures with source-family exclusions. Run them against the committed manifest, exercise the built wheel and retain the larger local sweep as a versioned release artifact. Refresh the [April analysis](corpus-gap-analysis.md) alongside each policy change.

## Verification and reproduction

On macOS, Python 3.10.19 and 3.12.12 each passed 247 tests with raw data. An isolated archive of tracked files on 3.10 passed 235 with 12 skipped. Branch-aware coverage on 3.12 was 67% overall, 95% in correlation, 88% in matching, 40% in the CLI and 18% in the viewer. The wheel and source distribution built. The installed 3.12 wheel produced the expected 1971 result. On 3.9.13 the wheel installed, but test collection and `date --plot` failed. GUI interaction and a complete live NOAA download were outside this check.

Run from the repository root with the development environment activated and the raw data present. Manifest SHA-256 was `aab52ae37ec957968e0bd7d1a9650145bddb875225b694a97cd12f211a46d66d`.

```sh
python scripts/validate_crossdating.py --reference-dir data/reference \
  --corpus-sweep --scope all --workers 6 --top-n 20 \
  --suite-file tests/fixtures/validated_northeast_v1.json
sample=tests/fixtures/known_samples/nh001_297031.csv
gap=$(mktemp -d)/gap.csv
sed 's/^409,.*/409,/' "$sample" > "$gap"
for input in "$sample" "$gap"; do
  dendro date "$input" --era-start 1500 --era-end 2000 --json
done
```

The shuffled control needs only the committed manifest and fixtures. Run it in Python from the same directory.

```python
from collections import Counter
import numpy as np
from dendro.materials.inference import MaterialInferenceContext, MaterialInferenceEngine
from dendro.reference.tucson_parser import load_measurements_csv

widths = load_measurements_csv("tests/fixtures/walpole/bp7s_measurements.csv")["width"].to_numpy()
engine = MaterialInferenceEngine(reference_dir="data/reference")
context = MaterialInferenceContext(town="Walpole", state="NH",
                                   built_year_range=(1760, 1800), member_type="frame")
for start, end in [(1600, 1900), (1735, 1825)]:
    rng = np.random.default_rng(421)
    print(start, end, Counter(
        engine.infer(rng.permutation(widths), sample_name="control", context=context,
                     era_start=start, era_end=end).recommended_material
        for _ in range(100)
    ))
```
