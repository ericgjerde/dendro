# Local Known-Date Scan Validation

This workflow exists to close the main remaining blocker in the repo: real `scan -> measure -> infer/date` validation with trusted local samples.

## What This Is For

Use it when you have a real slice, log round, core, or timber sample and you know the true outer-ring year or cut date with confidence.

Examples:
- a hemlock firewood round cut this year
- a white pine slice from a felled tree with a known cut year
- an ash sample used to verify that unsupported materials stay `inconclusive`

## Suite Workflow

Create a suite once:

```bash
dendro init-validation-suite data/local_validation/walpole_firewood \
  --name "Walpole firewood known-date scans" \
  --town Walpole \
  --state NH \
  --built-year-range 1760:1800
```

Add a supported case:

```bash
dendro add-validation-case data/local_validation/walpole_firewood hemlock_round_2026_001 \
  --species-name "Eastern Hemlock" \
  --species-code TSCA \
  --material-group hemlock \
  --true-outer-ring-year 2026 \
  --sample-origin firewood \
  --bark-edge \
  --scan-dpi 1200
```

Add an unsupported-policy case such as ash:

```bash
dendro add-validation-case data/local_validation/walpole_firewood ash_round_2026_001 \
  --species-name "White Ash" \
  --species-code FRAM \
  --expected-policy-outcome unsupported_inconclusive \
  --true-outer-ring-year 2026 \
  --sample-origin firewood \
  --scale-included
```

Check readiness at any time:

```bash
dendro validation-info data/local_validation/walpole_firewood
dendro validation-info data/local_validation/walpole_firewood --json
```

## Per-Case Files

Each case lives under `cases/<case_id>/` and includes:
- `case.json`: required metadata and expected policy outcome
- `README.md`: capture checklist and artifact paths
- `artifacts/scan.tif`: the future raw scan image
- `artifacts/measurement.session.json`: saved review session from `dendro measure`
- `artifacts/measurements.csv`: canonical exported widths

## Minimum Metadata

Every case should record:
- trusted species name
- true outer-ring year
- whether bark edge is present
- expected policy outcome:
  - `supported_dateable`
  - `unsupported_inconclusive`

Recommended:
- species code
- supported material group when applicable
- scan DPI or an in-frame scale
- cut date
- sample origin such as `firewood` or `structure`

## Why Unsupported Cases Matter

Ash is useful even though it is not part of the Walpole shipping claim. It helps validate that the pipeline does not produce false confident material/date recommendations on out-of-scope material.

## Execute a suite

Once each required case has its scan, reviewed session, and measurements CSV, run:

```bash
dendro validate-suite data/local_validation/walpole_firewood \
  --reference data/reference \
  --era-start 1600 \
  --json \
  --output walpole-validation.json
```

The default search era is 1600 through the current year, an appropriate starting
range for local firewood and the present regional reference bank. It is fixed
for the whole run and can be widened explicitly before examining validation
results. The case's true outer-ring year is used only to score
the result, never to set the search window. Supported cases use their recorded
species code or material group as the known input and pass when a ranked or
recommended date is within two years. Unsupported cases use the automatic
material policy and pass only when dating is inconclusive with no candidate.
Every case and selected track is required. Missing files, malformed sessions,
measurement gaps, measurement disagreement, or incorrect policy results make
the command exit with status 1. Reviewed CSV and session measurements must have
a width for every recorded ring position; blank CSV cells are rejected by the
validation runner, including in `--measurement-only` mode. The JSON report
records counts, candidate years, warnings,
explicit exclusions, reference fingerprint, and per-track outcomes.

By default the command runs three tracks independently:

- `csv` reads the exported measurements.
- `session` replays the canonical widths stored in the measurement session.
- `scan_replay` reloads the named scan and reconstructs widths from that
  session's manually reviewed path and ring-boundary positions. Version 2
  sessions use saved fractional path-distance coordinates in millimeters;
  legacy sessions retain their original pixel-index × 25.4 / DPI interpretation.
  It checks that the scan, saved coordinates, DPI, session widths, and CSV still
  agree.

`scan_replay` does not auto-detect rings or assess whether the recorded manual
boundaries are scientifically correct. A qualified reviewer still needs to
inspect each scan, verify the bark/pith direction, and check boundary placement.
Use `--measurement-only` to run CSV cases before the scan/session artifacts are
available. That run reports only the measurement track and must not be counted
as scan validation.

### Preventing reference leakage

Leave-one-source-family-out validation matters when a known sample also appears
in the reference bank. Put explicit reference file paths in a case's
`reference_exclusions` list in `case.json`. Paths are resolved under the
`--reference` directory. The runner excludes those files and every indexed
reference with the same normalized site family. If the sample's source is not
known, say so in the case notes and report the benchmark as not source-family
held out. Use separate sites, not just separate tree series from the same site,
for reported accuracy claims.
