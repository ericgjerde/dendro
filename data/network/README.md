# Reference network

The network engine (`dendro date`, `dendro date-building`) compares a sample with a bank of public tree-ring sites from the northeastern US and eastern Canada. This directory records where that bank comes from, what was corrected, and how the engine is tested. The bank itself is a generated file: `src/dendro/dating/data/northeast.npz`.

| File | Content | Tracked |
| --- | --- | --- |
| `catalog.json` | 645 files of the International Tree-Ring Data Bank (NOAA) and 3 Harvard Forest studies: place, species, investigators, URL and SHA-256 | yes |
| `corrections.json` | dating errors, wrong channels and unusable series found in those files, each with its reason | yes |
| `elsewhere.json` | 168 files from other parts of the world, to test wood that does not belong here | yes |
| `sealed.json` | the 115 files of the blind test | yes |
| `blind-test.md` | the rules of the blind test | yes |
| `protocol.json` | hashes of the code, the bank and the rules, written before the blind test | yes |
| `files/` | the archive files as downloaded, 107 MB | no |

## Rebuild the bank

```bash
uv run python scripts/build_network_bank.py fetch            # download the files and check each SHA-256
uv run python scripts/build_network_bank.py audit            # list dating problems that remain
uv run python scripts/build_network_bank.py build            # write the bank of the package
```

`fetch` never replaces a file and stops if the archive has changed. `build` drops series that occur twice, such as the same trees filed under two site codes. It names every file and series that it leaves out.

With `--held-out`, `audit` and `build` leave out the files of the blind test and of the external study. The studies below use such a bank.

## What the audit does

Published dates contain errors. The audit compares every site with the network of all other sites, then every series with the rest of its own site and the network.

- A site or series that fits another date with a probability of 99 % is misdated. Whole-site errors were looked at one by one and corrected under `shifts` or `cuts`.
- A series without support at its stated date is left out (`excluded_series`).
- A site that contradicts the network at its stated dates is left out (`excluded_sites`). Tapped sugar maples and timber from another region behave like this. Their dates can still be right.
- A site with too little support to confirm its dates stays in the bank and is marked as unconfirmed. A result that rests mainly on such sites carries a warning.

Many templates label every channel "total ring width". The file keywords show which files hold earlywood, latewood or density, and those are left out.

## Tests

The engine was developed with the 411 open sites and the 1,634 measurements of [the external study](../external_validation/README.md). For each sample, the references of its own site, of sites with the same name, of sites within 15 km and of sites with some of the same trees are left out.

```bash
uv run python scripts/build_network_bank.py build --held-out --output data/local_validation/network-1/heldout.npz
uv run python scripts/validate_network.py pieces      # the open series, cut into pieces of 50 to 150 rings
uv run python scripts/validate_network.py external    # the external study
uv run python scripts/validate_network.py historic    # timbers of old buildings, one by one and together
uv run python scripts/validate_network.py buildings   # simulated groups of timbers
uv run python scripts/validate_network.py stress      # wrong species, place, direction or ring count
uv run python scripts/validate_network.py distance    # New England pieces without references nearby
uv run python scripts/validate_network.py elsewhere   # wood from other parts of the world
uv run python scripts/validate_network.py radii       # one core of a tree and the average of two
uv run python scripts/validate_network.py classic     # both engines on the same samples and sites
```

After the blind test, its files became witnesses too, and the audit found more errors. A bank that you build with `--held-out` today has one site and 57 series less than the bank of the published studies. Commit `6fe8d0e` builds that bank exactly.

Those results can be too good, because the same data shaped the engine. The blind test used 72 sites in 36 places that nobody had looked at. [Its rules](blind-test.md) were fixed before the first of these files was opened.

```bash
uv run python scripts/blind_test.py freeze    # once
uv run python scripts/blind_test.py run       # once; later runs only compare
uv run python scripts/blind_test.py report
```

The test ran on 25 December 2026 from commit `6fe8d0e`. The bank of the package, later corrections and later code had no part in it. To repeat it, check out that commit, run `fetch`, build the bank with `--held-out`, and run the test. Its CSV files must equal the published ones.

Results: [docs/validation/network-1](../../docs/validation/network-1/README.md).

**The bank of the package** holds 523 sites, 112 more than the bank of the studies. It was checked with the same samples. Again, the references of a sample's own site and of its neighbours were left out.

| Samples, counted with care | Number | Dates | Right |
| --- | ---: | ---: | ---: |
| Timbers of old buildings, dated together | 495 | 378 | 378 |
| The external study | 1,634 | 566 | 564 |
| Pieces from every fifth site | 5,367 | 899 | 899 |
| Simulated buildings from every fifth site, all versions | 4,763 | 1,107 | 1,104 |

```bash
uv run python scripts/validate_network.py pieces --bank src/dendro/dating/data/northeast.npz --every 5 --dry-run
```

## Credit

The measurements belong to their investigators, who are named in `catalog.json`. Cite the original study when you publish a date that rests on it. The archives are the [International Tree-Ring Data Bank](https://www.ncei.noaa.gov/products/paleoclimatology/tree-ring) of NOAA's National Centers for Environmental Information and the [Harvard Forest Data Archive](https://harvardforest.fas.harvard.edu/harvard-forest-data-archive).
