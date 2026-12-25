# Reference network

The network engine (`dendro date`, `dendro date-building`) compares a sample with a bank of public tree-ring sites from the northeastern US and eastern Canada. This directory records where that bank comes from, what was corrected, and how the engine is tested. The bank itself is a generated file: `src/dendro/dating/data/northeast.npz`.

| File | Content | Tracked |
| --- | --- | --- |
| `catalog.json` | 645 files of the International Tree-Ring Data Bank (NOAA) and 3 Harvard Forest studies: place, species, investigators, URL and SHA-256 | yes |
| `corrections.json` | dating errors, wrong channels and unusable series found in those files, each with its reason | yes |
| `sealed.json` | the 115 files of the blind test | yes |
| `protocol.json` | hashes of the code, the bank and the rules, written before the blind test was scored | yes |
| `files/` | the archive files as downloaded, 77 MB | no |

## Rebuild the bank

```bash
uv run python scripts/build_network_bank.py fetch            # download the files and check each SHA-256
uv run python scripts/build_network_bank.py build            # write the bank of the package
uv run python scripts/build_network_bank.py audit            # list dating problems that remain
```

`fetch` never replaces a file and stops if the archive has changed. `build` drops series that occur twice, such as the same trees filed under two site codes.

## What the audit does

Published dates contain errors. The audit compares every site with the network of all other sites, then every series with the rest of its own site and the network.

- A site or series that fits another date with a probability of 99 % is misdated. Whole-site errors were looked at one by one and corrected under `shifts` or `cuts`.
- A series without support at its stated date is left out (`excluded_series`).
- A site that contradicts the network at its stated dates is left out (`excluded_sites`). Tapped sugar maples and timber from another region behave like this. Their dates can still be right.
- A site with too little support to confirm its dates stays in the bank and is marked as unconfirmed. A result that rests mainly on such sites carries a warning.

Many templates label every channel "total ring width". The file keywords show which files hold earlywood, latewood or density, and those are left out.

## Blind test

The development of the engine used the 411 open sites and the 1,634 measurements of [the external study](../external_validation/README.md). Those results can therefore be too good. The blind test uses sites that nobody had looked at.

**Sealed sites.** On 24 December 2026 a search of the NOAA archive found sites that this project did not hold yet. They were grouped into families: sites closer than 15 km, or with the same name within 100 km. A family was sealed if the SHA-256 of `dendro-blind-2026-12:` plus its site codes was divisible by 4. The choice used names and coordinates only, before any file was downloaded. It gave 36 families with 115 files. The files were stored and hashed, but not opened.

**Rules, fixed before scoring:**

1. `scripts/validate_network.py freeze` records the SHA-256 of the engine, the file reader, the scripts, the catalog, the corrections and the bank. `sealed` refuses to run if any of them differs.
2. The references are the held-out bank: no sealed site and no site of the external study. For each sample, references with the same name, within 15 km or with some of the same trees are also left out.
3. Files that hold another channel than total ring width are left out by the rule of the bank build. The same holds for files that the reader cannot read, series with fewer than 20 rings, series that repeat 30 rings of an open or earlier sealed series, and sites with fewer than 3 usable series. No other file or series is removed, and the report names every file that was left out.
4. Every series is dated four times: whole, and as one random window of 50 to 150 rings; each with the absent rings in place (`archive`, ring count stated as verified) and with the absent rings removed (`counted`, ring count stated as reviewed). Species and place are given. The direction of measurement is not.
5. As a control, every series is also dated back to front with the wrong direction stated. Every claim about a control is wrong.
6. The archive dates count as true, also where the engine disagrees.
7. **Main result:** the share of right claims over all four versions. `recommended` is right if the year is exact. `placed` is right within two years. The goal is at least 99 % for each. The report gives exact 95 % bounds per claim and per site, because series of one site are not independent.
8. **Second result:** the same without contested dates. A site is contested if the audit described above puts all its trees together at another date with a probability of 99 %. A series is contested if the other trees of its own site, without the network, put it at the engine's year with the same probability. All contested dates are listed.
9. Groups of six timbers from six trees of one sealed site test `date-building` in the same way, with both results.
10. The sealed sites are scored once. No threshold or parameter changes because of the result. A later run of `sealed` compares the new predictions with the published ones and changes nothing.

```bash
uv run python scripts/build_network_bank.py build --held-out --output data/local_validation/network-1/heldout.npz
uv run python scripts/validate_network.py external    # the external study
uv run python scripts/validate_network.py windows     # windows of 50 to 240 rings from the open sites
uv run python scripts/validate_network.py buildings   # simulated groups of timbers
uv run python scripts/validate_network.py stress      # wrong species, place, direction or ring count
uv run python scripts/validate_network.py sealed      # the blind test
```

Results: [docs/validation/network-1](../../docs/validation/network-1/README.md).

## Credit

The measurements belong to their investigators, who are named in `catalog.json`. Cite the original study when you publish a date that rests on it. The archives are the [International Tree-Ring Data Bank](https://www.ncei.noaa.gov/products/paleoclimatology/tree-ring) of NOAA's National Centers for Environmental Information and the [Harvard Forest Data Archive](https://harvardforest.fas.harvard.edu/harvard-forest-data-archive).
