# Dendro 0.3 release checks

Run in a clean checkout from the repository root. Use CPython 3.15.3 for comparison with the published measurements. The lockfile supplies the development and scientific libraries.

```sh
uv sync --locked --extra dev
source .venv/bin/activate
uv lock --check
ruff check src scripts tests
MPLBACKEND=Agg python -m pytest -q --cov=dendro --cov-branch
python scripts/validate_crossdating.py --reference-dir data/reference \
  --holdout-suite tests/fixtures/holdouts_v1.json
python scripts/validate_crossdating.py --reference-dir data/reference \
  --walpole-suite tests/fixtures/walpole_benchmark_v1.json
uv build --no-build-isolation --python .venv/bin/python
```

- The manifest holdout excludes whole named families. Inspect **accuracy separately from passing the gate**. ME037 is a tracked weak ranked case, and the shuffled control must cause automatic abstention. An unexpected recommendation or missed required case must fail the check. The four missing scan fixtures in the Walpole suite are expected skips.
- Use `MPLBACKEND=TkAgg python scripts/smoke_viewer.py` on a GUI desktop or prefix with `xvfb-run -a env` on a Linux host with Tk and Xvfb. The smoke drives a review of a synthetic 16-bit image and reloads a version 2 session.
- Install the wheel in a fresh environment and run the README example from outside the source tree using absolute paths to the measurement and reference directory. Check for 1971, bark edge false, a nonempty fingerprint and strict JSON. The [CI workflow](../.github/workflows/ci.yml) includes this check.
- Confirm that the snapshot, policy, known weaknesses and version numbers agree across documentation and reports. Review [external scan requirements](local-scan-validation.md) before making any new field claims.

## Larger local experiments

These studies require the original 165 raw RWL files under `data/reference`. The current index should report 149 active masters, 16 excluded files (14 alternate channels and two with wrong content) and no parse failures. See the [paired validation](validation/external-v2/README.md) for the current counts and external replay commands. A new download can yield different inputs. Record the index fingerprint and retain all reports for the release. Keep calibration sites separate from new evaluation sites.

```sh
reports=$(mktemp -d)
dendro info --json > "$reports/index.json"
python scripts/validate_crossdating.py --reference-dir data/reference \
  --suite-file tests/fixtures/validated_northeast_v1.json
python scripts/validate_crossdating.py --reference-dir data/reference \
  --corpus-sweep --scope all --fixed-era-family-holdout --workers 6 --top-n 20 \
  --suite-file tests/fixtures/validated_northeast_v1.json --output-json "$reports/family.json"
python scripts/validate_species.py --output-json "$reports/species.json"
python scripts/validate_species.py --challenge-cases --output-json "$reports/challenges.json"
python scripts/validate_coeval.py --output "$reports/replicates.json"
python scripts/validate_material_controls.py --output "$reports/controls.json"
python scripts/compare_evidence.py --reference-dir data/reference
python scripts/benchmark_speed.py --repeats 31 > "$reports/latency.json"
```

To compare with the reviewed revision, extract its tracked sources into an empty directory. The first command below measures the earlier matcher against its tracked manifest. For the published startup comparison both checkouts also had their corresponding raw reference trees present.

```sh
baseline=$(mktemp -d)
git archive d048e9f | tar -x -C "$baseline"
PYTHONPATH="$baseline/src" python scripts/benchmark_speed.py \
  --reference "$baseline/data/reference" --repeats 31 > "$reports/latency-before.json"
python scripts/benchmark_imaging.py --baseline-root "$baseline" \
  --path-length 16384 --repeats 31 > "$reports/imaging.json"
```

The fixed-era sweep checks that cases exist and source families were excluded. It is a research report. Review the per-slice accuracy and recommendation coverage even when the command exits successfully. Omit `--fixed-era-family-holdout` only to reproduce the older, easier file-exclusion protocol with truth-dependent date bounds.
