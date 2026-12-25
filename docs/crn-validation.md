# NOAA CRN parser and reference-index validation

## What this validates

`data/validation_crn/` contains a small, reproducible set of NOAA/NCEI International Tree-Ring Data Bank (ITRDB) chronology files and their NOAA metadata sidecars. The eight Northeast records cover five states and eight taxa. Two Tennessee American chestnut records are kept in a separate regression folder for the open chestnut parser checks.

This is a parser, metadata-resolution, species-filter, and index-invalidation smoke corpus. It does not measure dating accuracy or prove that any unknown sample has been dated correctly. CRN files are site-level standardized chronologies with sample-depth fields; they are not raw individual-tree ring-width series. NOAA describes site chronologies as optional files that may be derived from the raw measurements, so a CRN must not be treated as independent ground truth when its source measurements also appear in a scoring index. See NOAA's [ITRDB workflow](https://www.ncei.noaa.gov/pub/data/paleo/data_management/ITRDBworkflow.pdf#page=3) and [tree-ring archive](https://www.ncei.noaa.gov/products/paleoclimatology/tree-ring).

The index regression copies only `data/validation_crn/references/` into a fresh temporary directory and asserts that it contains no `.rwl` files. The Tennessee regressions are under `tn_regression/` and never enter that index. This separation prevents these tests from accidentally combining a chronology with individual series from the same archive collection. For future dating benchmarks, holdouts should be grouped by collection/site family, and the source RWL collection used to build a CRN must not also appear among the candidate references for that held-out sample.

## Northeast chronology records

Every chronology has its NOAA CRN plus the corresponding `*-crn-noaa.txt` metadata sidecar. The sidecar provides the NOAA collection ID, site name, taxon, source study URL, and other study metadata. Sidecar values are retained separately from what is embedded in the CRN; the CRN parser may report a chronology/header identifier that differs from the NOAA collection ID.

| NOAA collection | Site | State | Taxon code | CRN years |
| --- | --- | --- | --- | ---: |
| CT001 | Bigelow Pond | CT | TSCA | 1659–1985 |
| MA001 | Livingston Massachusetts | MA | PCRU | 1697–1971 |
| ME022 | Sag Pond | ME | THOC | 1674–1986 |
| ME023 | Soper Brook West Branch | ME | PIST | 1692–1982 |
| NH005 | Rattlesnake Mountain and Town Pound, Rumney | NH | PIRE | 1690–2008 |
| NY002 | Dark Hollow Trail | NY | QUAL | 1648–1977 |
| NY003 | Mohonk Lake | NY | QUPR | 1690–1973 |
| NY005 | Mohonk Lake | NY | PIRI | 1622–1973 |

The tested filter `species=["pist"], states=["me"], file_type="crn"` returns only ME023. These checks validate metadata filtering and successful indexing of these files; they do not evaluate whether one species can date another species, and they do not establish species-general crossdating performance.

## TN012 and TN013 chestnut regressions

The existing open Tennessee `.crn` files are byte-identical to the NOAA chronology files fetched for this check. Matching NOAA template sidecars are stored beside copies under `data/validation_crn/tn_regression/`. Tests check the raw headers, fixed-column years, data values, NOAA collection IDs, site metadata, taxon codes, and date bounds.

| NOAA collection | Raw CRN header ID / name | NOAA sidecar site name | Taxon | Years | NOAA landing page |
| --- | --- | --- | --- | ---: | --- |
| TN012 | PORSTD / Porters Creek | Porter's Creek | CADN | 1700–1924 | [Study 4924](https://www.ncei.noaa.gov/access/paleo-search/study/4924) |
| TN013 | GBRSTD / Greenbrier | Greenbriar | CADN | 1641–1930 | [Study 5386](https://www.ncei.noaa.gov/access/paleo-search/study/5386) |

Both NOAA sidecars identify *Castanea dentata* (American chestnut), give the same start and end years as the raw CRN headers, and provide the collection IDs TN012/TN013. The raw CRN's first header ID is PORSTD or GBRSTD; `STNDRD` on the data rows labels the standardized chronology. These are separate identifiers and must not be conflated. In TN013, the initial `9990` is a missing value before the first valid 1641 observation; the parser must keep the first value at 1641 rather than shift it to 1640. The first raw index values and NOAA sidecar values agree (`1.133` for TN012 and `1.270` for TN013, represented as 1133 and 1270 in the Tucson file).

The regression compares every year of both CRNs with NOAA's `age_CE`, `trsgi`, and `numsamp` rows in the staged sidecars: all 225 TN012 values and all 290 TN013 values align, including sample depth and the partial first decade. NOAA's template leaves the dataset DOI and publication citation fields blank for these records, so the manifest preserves each named investigator, study title, NOAA study link, archive URL, and access date without inventing a DOI.

The source's spelling difference for TN013 is preserved rather than silently normalized: the NOAA sidecar says “Greenbriar,” while the raw chronology header says “Greenbrier.” TN012 similarly has an apostrophe in the sidecar's “Porter's Creek” but not in the raw header's “Porters Creek.” The NOAA metadata coordinates correspond to the raw header's rounded degree-minute coordinates. The sidecar is the source for the NOAA collection name and metadata resolution; the raw header remains the source for its in-file spelling and record layout.

The NOAA sidecars link to the source files and their parent study metadata. See also NOAA's [TN012 raw CRN](https://www.ncei.noaa.gov/pub/data/paleo/treering/chronologies/northamerica/usa/tn012.crn), [TN012 metadata sidecar](https://www.ncei.noaa.gov/pub/data/paleo/treering/chronologies/northamerica/usa/tn012-crn-noaa.txt), [TN013 raw CRN](https://www.ncei.noaa.gov/pub/data/paleo/treering/chronologies/northamerica/usa/tn013.crn), and [TN013 metadata sidecar](https://www.ncei.noaa.gov/pub/data/paleo/treering/chronologies/northamerica/usa/tn013-crn-noaa.txt). The acquisition URLs and SHA-256 hashes for every bundled file are recorded in `data/validation_crn/manifest.json`.

## Strict reading

Each line of a CRN file has an ID, a year and ten pairs of an index value and a number of samples. The parser checks the complete file. It raises an error with the file and line if

- a value or a number of samples is damaged, or a value has no number of samples while another value in its line has one,
- a line of values cannot be read, or the file ends inside a line,
- a line does not start in the year after the line before it,
- the ID changes.

The index lists such a file as skipped and keeps the others.

The last two rules also refuse a file with several chronologies. NOAA has 72 of these (`*_crns.crn`, 30 in the United States and 42 in Canada). Each has a raw, a standard, a residual and an ARSTAN chronology under one ID. The parser before 25 December returned the last one for all years without a message. NOAA also has each chronology in its own file, and `dendro download` takes only those.

We compared 400 NOAA files with the tables in their templates: all 161 of the Northeast and 240 others, less one without a template. In 399 files every year, value and number of samples is equal. CA637A has a damaged byte in line 100 of NOAA's own file and gives an error. In 28,000 randomly damaged files no wrong value came back without an error. The parser before gave wrong values in 1,145 of 6,000.

Two kinds of damage cannot be seen: a file that is cut exactly between two values, which is right but shorter, and a digit that is replaced by another digit. The index compares the years of the header with the values and writes a warning if they differ. This also occurs in 19 of 274 undamaged files.

## Running the regression tests

```bash
PYTHONPATH=src python -m pytest tests/test_crn_corpus.py
```

The test suite is offline: all source data and metadata it needs are staged locally. It verifies that edits to a local NOAA sidecar change the reference-index fingerprint and refresh the resolved metadata. It does not fetch from NOAA during a test run.
