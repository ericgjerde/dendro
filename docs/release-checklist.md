# Release checks

Run these in a clean checkout, from the repository root. Use CPython 3.15.3 for a comparison with the published results. The [CI workflow](../.github/workflows/ci.yml) runs the first two groups on Linux for every push.

## 1. Code

```sh
uv sync --locked --extra dev
source .venv/bin/activate
uv lock --check
ruff check src scripts tests
OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg python -m pytest -q -n 4 --dist loadfile --cov=dendro --cov-branch
```

Some tests need Node or the raw archive files under `data/reference`. Without them they are skipped.

`MPLBACKEND=TkAgg python scripts/smoke_viewer.py` drives the window of `dendro measure` with a synthetic 16-bit scan. On a Linux host without a screen, put `xvfb-run -a env` in front.

## 2. The package

```sh
uv build --no-build-isolation --python .venv/bin/python
```

Install the wheel in a fresh environment, outside the source tree. Then check three things:

- `dendro --version` shows the new version.
- `dendro date` finds 1971 for `tests/fixtures/known_samples/nh001_297031.csv` with the references in the package. The sample's own site is among them, so this checks the installation and not the accuracy.
- `dendro workbench` opens its page.

## 3. The network engine

The [results](validation/network-1/README.md) of the network engine come from two scripts. [The reference network](../data/network/README.md) page lists all commands.

```sh
python scripts/build_network_bank.py fetch                 # 107 MB from NOAA and Harvard Forest, checked by SHA-256
python scripts/build_network_bank.py build --output bank.npz
python scripts/blind_test.py report                        # the published summary, from the saved files
```

- The fingerprint of `bank.npz` must equal the one that `dendro bank info` shows. The published bank was built on Apple silicon. Another processor can round the last digits differently. In that case, compare the dates of some samples instead.
- After `report`, `git diff docs/validation/network-1` must be empty.
- If the engine or its settings have changed, repeat the development studies with a bank from `build --held-out`. The blind test cannot be repeated. A new engine needs new sealed sites and a new folder for its results.

## 4. The workbench

Do the complete job once in a browser, from a scan to the printed report. `python -m tests.workbench_scan timber.tif --dpi 1200 --last-year 1787` makes a scan with a known year.

## 5. The classic engine

```sh
python scripts/validate_crossdating.py --reference-dir data/reference \
  --holdout-suite tests/fixtures/holdouts_v1.json
python scripts/validate_crossdating.py --reference-dir data/reference \
  --walpole-suite tests/fixtures/walpole_benchmark_v1.json
```

The holdout suite excludes whole named families. Inspect **accuracy separately from passing the gate**. ME037 is a tracked weak ranked case, and the shuffled control must cause automatic abstention. An unexpected recommendation or a missed required case must fail the check. The four missing scan fixtures in the Walpole suite are expected skips.

## 6. The documents

Version numbers, figures and known weaknesses must agree in the README, the documents and the results. Review the [external scan requirements](local-scan-validation.md) before you make any new claim about real scans.

## Larger local experiments

These studies of the classic engine require the original 165 raw RWL files under `data/reference`. The current index should report 149 active masters, 16 excluded files (14 alternate channels and two with wrong content) and no parse failures. See the [paired validation](validation/external-v2/README.md) for the current counts and external replay commands. A new download can yield different inputs. Record the index fingerprint and retain all reports for the release. Keep calibration sites separate from new evaluation sites.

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
