# Reference layer

**Checked 25 December 2026 · manifest format 5 · 149 masters**

The reference layer downloads tree-ring files from NOAA, reads them and builds the [reference manifest](../data/reference/.dendro-reference-manifest.json). The matcher dates samples against this manifest, so a wrong year, width or site name here can cause a wrong date later. The layer has one rule: it reads a value exactly, or it reports a problem. It never guesses in silence.

| Task | Code |
| --- | --- |
| Download files, find sites near a place | [downloader.py](../src/dendro/reference/downloader.py), [noaa.py](../src/dendro/reference/noaa.py) |
| Read site facts | [metadata.py](../src/dendro/reference/metadata.py) |
| Read RWL and CRN files | [tucson_parser.py](../src/dendro/reference/tucson_parser.py) |
| Write RWL files | [tucson_writer.py](../src/dendro/reference/tucson_writer.py) |
| Build and load the manifest | [chronology_index.py](../src/dendro/reference/chronology_index.py) |

## Site facts

Each fact comes from the first source that has it: the NOAA template next to the data file, the same template from NOAA if requests are allowed, or the header in the data file. In a template, a labelled field such as `Site_Name` has precedence over the title.

| Fact | Rule |
| --- | --- |
| Position | The midpoint of the four bounds. It is left out if the bounds are in the wrong order, impossible, or not in North America, which shows a wrong sign. |
| Elevation | Left out if it is not between −100 and 6,200 m. |
| Years | Left out if the first year is after the last year. A file whose header says that its years are not calendar years is excluded from dating. |
| Species | `Tree_Species_Code`. If the title and the data file agree on another code, that code is used. |
| Measurement type | One source that names density, earlywood, latewood or blue intensity is enough to exclude the file. No single field is reliable. |

If two sources disagree, `parser_warnings` in the manifest entry says so. This covers the species, the state, a position that differs by more than 0.25° and an elevation that differs by more than 100 m. The live manifest has a position for all 149 references and an elevation for 134. NOAA gives no elevation for the other 15.

### The site name shows which references are independent

The matcher takes each site name as an independent witness of a year. The benchmarks hold out a site by its name. So one place, or one set of trees, must have one name.

1. **One place.** `Site_Name` has a number if a place has several collections, and old titles have words such as "Update". If one of the two names only extends the other, the shorter one is the place. Otherwise `Site_Name` is used.
2. **The same rings.** NOAA has copies of measured series under other site names, mostly in regional collections. The index compares runs of 30 years, independent of the unit. Files that share a run get the site name of the largest file. The RWL and the CRN file of one code also get one name. A warning in the entry keeps the old name.

Before, these five references counted as sites of their own. The number of site families went from 124 to 119.

| Reference | Name before | Name now | Belongs to |
| --- | --- | --- | --- |
| ME050 | me050 | Ironbound Island | ME017 and ME018, the same place |
| NY025 | Mohonk Lake 1996 Update | Mohonk Lake | NY003 and NY005, the same place |
| MA020 | Tekoa Mountain Wildlife Management Area | Tekoa Mountain | MA016, which has the same 31 series |
| ME034 | Acadia National Park Stand 6 | Acadia National Park Regional | ME033, which has 15 of the 20 series |
| ME035 | Acadia National Park Stand 8 | Acadia National Park Regional | ME033, which has 14 of the 20 series |

Another 15 names changed, but not their families. For example, "Spruce Glen update" is now "Spruce Glen".

**If you add references or select test samples, look for copies first.** Among 429 files with whole-ring widths, 14 pairs share series. Outside the present manifest these are CANA325 with CANA036, CANA316 and CANA317, CANA036 with CANA316, KY002 with KY004, OH001 with OH007, TN028 with TN032, and WV002, WV005 and WV010 with each other. A sample from one file of a pair is not a test if the other file is a reference.

The rule has limits. It cannot see a copy that is shorter than 30 to 39 years, a copy with other rounding, or copies between two CRN files. Different trees from neighbouring sites keep their own names: 28 pairs of references with the same species are within 5 km of each other. An example is Mohonk Lake Talus Slope, Rock Rift Road and Spruce Glen, three hemlock sites within 1 km.

### Effect on the internal benchmarks

We ran each benchmark with the old and the new names, on one computer with the same matcher. The masters are equal in both runs. They are the 151 masters from before ME015 and ME041 were excluded. No run has a wrong recommendation.

| Benchmark | Result | 124 families | 119 families |
| --- | --- | ---: | ---: |
| Corpus sweep, 1,025 series | First year exact | 894 | 891 |
| | Recommended | 478 | 478 |
| Species and length, 420 windows | First year exact, species given | 257 | 252 |
| | Recommended, species given | 63 | 58 |
| | First year exact, species not given | 220 | 216 |
| | Recommended, species not given | 62 | 55 |
| Aligned measurements, 361 sets | First year exact, one series | 247 | 239 |
| | Recommended, one series | 54 | 50 |
| | First year exact, three series pooled | 278 | 275 |
| | Recommended, three series pooled | 105 | 98 |
| Material controls, 244 windows | Within two years, material given | 171 | 167 |
| Evidence comparison, 308 series | First year exact, matcher | 199 | 200 |
| | First year exact, grouped method | 104 | 116 |

**The old figures were too high.** Each lost recommendation had support from the sample's own trees or place, or from one place with two names. The grouped method gains, mostly for white pine, because the three Acadia files now count as one witness. The hold-out, Walpole and challenge tests did not change.

The [external study](validation/external-v2/README.md) keeps its frozen names. With the new names, its 839 exact first years and its 102 recommendations stay the same. Three other first choices change, and they are wrong in both runs.

## Measurement files (RWL)

Columns 1–8 have the series ID, columns 9–12 the year, and ten columns of 6 characters the widths. The stop marker of each series gives its unit: 999 means 0.01 mm and −9999 means 0.001 mm.

A damaged file gives an error with the file, the line and the reason:

```text
$ dendro parse me998.rwl
Error parsing file: me998.rwl, line 2: series ABC001 continues in 1955 instead of 1953
```

| In the file | Result |
| --- | --- |
| Tabs, a cut value, widths that are not in their columns, text after column 80 | Error |
| A missing line, a second width for a year, no stop marker, a value after the stop marker | Error |
| A width above 100 mm, more than 50 absent rings in a row, a last year in the future | Error |
| A year such as `ABCDEFG-1005`, which can be 1005 or −1005 | The next lines decide. If they cannot, error |
| Ten numbers out of their columns, one for each year of the decade | Read in order, with a warning |
| −999 and other negative codes, or a blank width | A gap: the ring was not measured |
| 0 | An absent ring |
| A median width that changes by more than 5 times at a break in the core | Warning: the unit can change there |
| A median width above 10 mm | Warning: the file can have another unit |

`parse_rwl_file` stops at the first problem. The index uses `strict=False`: it leaves out the damaged series, keeps the others and writes the reason into the entry. A file without a readable series is listed as skipped.

### Comparison with NOAA's tables

Each NOAA template has the measurements a second time, as a table. We compared every value of our parser with these tables.

| | 165 reference files | 334 other files |
| --- | ---: | ---: |
| Series | 6,589 | 10,573 |
| Years with a width on either side | 918,473 | 1,629,315 |
| Equal | 895,274 | 1,591,204 |
| Equal after the table's rounding to 0.01 mm | 22,010 | 0 |
| Negative code in the file, 0 in the table | 420 | 660 |
| Break in the core, 0 or −7 in the table | 156 | 396 |
| Years that are missing in the table | 22 | 3,047 |
| Other unit in the table | 591 | 33,988 |
| Measured ring, 0 in the table (VA024) | 0 | 20 |

In every one of these differences the parser has the content of the RWL file. The tables also write the 119 series IDs of ME033, ME034 and ME035 without hyphens. Their 8,223 widths agree. MI021 is the only file with an error: series PLK18A has 1,691 zero widths in a row at line 182.

A gap and an absent ring are different statements. The tables write both as 0, so use the RWL files.

In 420,000 randomly damaged files the parser returned no wrong year or width without an error or a warning. The parser before this work did so in 5,912 of 24,000. The [fuzz tests](../tests/test_tucson_fuzz.py) repeat a smaller number with a fixed seed.

Some damage leaves a valid file, so no parser can see it: a cut between two series, a missing first line of a series, or a digit that is replaced by another digit. The index compares the years in the file header with the ring years. This can show a cut or a missing line.

## Chronology files (CRN)

A CRN file must have one chronology without missing or damaged lines. See the [CRN page](crn-validation.md#strict-reading) for the rules and the comparison.

## Write an RWL file

`write_rwl_file` writes one or more series. It reads its own text back before it saves the file, and it raises an error if a year or a width would change.

```python
import numpy as np
from dendro.reference.tucson_parser import RingWidthSeries
from dendro.reference.tucson_writer import RWLHeader, write_rwl_file

widths = np.array([1.25, 0.98, np.nan, 0.0, 1.10])  # In mm. NaN: not measured. 0: absent ring.
series = RingWidthSeries("Pisgah core 12 north", 1790, 1794, widths, unit_mm=1.0)
ids = write_rwl_file("pisgah.rwl", [series], header=RWLHeader("PIS", "Pisgah", "TSCA"))
# {'Pisgah core 12 north': 'PisgC49E'}
```

- An ID has 8 columns. A longer name gets a short ID that depends only on the name. The returned table shows which ID belongs to which name.
- The unit in the file is 0.01 mm if that keeps all widths, and 0.001 mm if not. A ring of 9.99 mm looks like the stop marker 999, so its series always gets 0.001 mm.
- We wrote and read 540 NOAA files: 18,631 series with 2,793,682 widths came back equal, with the same IDs.

## Download

See the [README](../README.md#references-and-validation) for the commands.

- **Area.** All US states, and Canada as one area, because NOAA's file names do not show the province. `--near` uses NOAA's [study search](https://www.ncei.noaa.gov/access/paleo-search/api) and then checks the distance to each site.
- **Faults.** A lost connection or a busy server gets three new attempts, after 1, 4 and 16 seconds. An empty answer, a web page or a file with another size than NOAA's listing is refused. A file appears on disk only when it is complete. The command lists each file that failed or cannot be read, and then ends with exit code 1. `dendro parse` shows the reason for one file.
- **Changes at NOAA.** NOAA corrects files without a new name. The command keeps your files and names those that differ.

## Rebuild the manifest

Loading a folder of raw files builds a manifest if there is none, or if a file changed. The tracked manifest comes from the 165 files of 20 January 2026 and NOAA's templates. These commands give the same bytes in about one minute, in bash or zsh:

```sh
new=$(mktemp -d)
cp -Rp data/reference/{ct,ma,me,nh,ny,ri,vt} "$new"
python -c "from dendro.reference.chronology_index import ChronologyIndex as C; C('$new', allow_remote_metadata=True)"
cmp "$new/.dendro-reference-manifest.json" data/reference/.dendro-reference-manifest.json
```

A new manifest gets a new fingerprint. The external replays do not use it: each study loads its own frozen copy from [data/external_validation](../data/external_validation/README.md).

## Known problems in NOAA's files

We keep the raw values and give a warning. The masters use the relative change from year to year, so a constant unit error in a series has no effect on them. Two files are excluded from the manifest, because their content is wrong. The [list of archive errors](archive-errors.md) has the evidence.

| Files | Problem |
| --- | --- |
| ME015 | Excluded. The file is labelled as ring width but holds a density. |
| ME041 | Excluded. Its years are one too late: 19 of 21 other cedar sites fit best one year earlier. |
| NH006 | Before about 1665 its years are three too late. The later rings are right. |
| MA012 phd6a, phd6b, phd7 | Their years are 74 too early. |
| ME033, ME034, ME035 | The marker says 0.01 mm, but the widths are in 0.001 mm. NOAA corrected this in June 2026. |
| MA023 ACU04A, MA028 MBL20A, MA033 UTF18A, MA034 WHD17C, ME040 SAC15B, SAC22B and SAC23A, ME041 TLH17B | The unit changes at a break in the core. The median width before the break is 6 to 20 times the one after it. In other broken cores it is at most 3 times. |
| MA003, MA004, MA012, ME005, ME010, NY018, NY028, VT012 | The years in the header differ from the ring years. The ring years are used. |
| MA018, ME040, NY034, NY035 | The position in the data file differs from the template. The template is used. |
| CT004, NY038, VT007 | The elevation in the data file differs from the template. The template is used. |
| MA016, MA020 | The same trees have two positions, 27.5 km apart. |
| VA040 | The marker says 0.01 mm, the table 0.001 mm. Both give possible widths, so the parser cannot see this. |
| OH016, MI031, CANA658, MI036 | The species code is wrong in the template (the first three) or in the data file (MI036). |
| WI013 | The rings have the years 1 to 252, but the wood is about 12,000 years old. |

### NOAA changed eight of our files

NOAA changed MA023, MA028, MA033, ME033, ME034, ME035 and ME040 on 22 June 2026, and NY003 on 23 September 2026. The correction of ME033, ME034 and ME035 is right, and NY003 only has another order of lines and other gap codes. In MA023, MA028, MA033 and ME040, NOAA divided five complete series by 10, but only the part before the break has the wrong unit. So the part after the break is now 10 times too narrow, and break years have the width 0.

Keep the present files. With the new files no master changes by more than 0.1 standard deviations in any year. Do not use `--overwrite` on the reference folder.
