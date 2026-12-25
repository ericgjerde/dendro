# Ring detection on real wood

**25 December 2026 | Dendro 0.3**

On annotated images that were kept out of development, the new ring detector makes **28.7 errors per 100 rings**. The released detector makes 82.9 on the same images. An error is a missed ring or a false ring. Only 18 % of the held-out radii have no error at all, so **do not date from an unchecked ring count**. The detector now states how sure it is of each boundary and where a ring may be missing. With these values a person can check the weak places first.

| Set | Images | Radii | Rings | Released | No network | New | 95 % interval, new |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Held out | Pine discs (UruDendro) | 264 | 4,341 | 49.7 | 21.0 | **15.8** | 9 to 24 |
| Held out | Pine discs (UruDendro2) | 208 | 4,058 | 56.0 | 17.3 | **11.6** | 9 to 14 |
| Held out | Spruce cores, full resolution | 135 | 3,630 | 114.0 | 36.6 | **25.0** | 18 to 35 |
| Held out | Spruce cores, 1,200 DPI | 135 | 3,630 | 84.9 | 35.7 | **26.0** | 18 to 37 |
| Held out | Spruce cores, 600 DPI | 135 | 3,608 | 77.9 | 43.2 | **23.0** | 16 to 33 |
| Held out | Spruce cores, 300 DPI | 135 | 3,563 | 84.8 | 59.3 | **28.6** | 19 to 44 |
| Held out | Hardwood strips | 244 | 9,055 | 98.4 | 52.3 | **44.1** | 39 to 50 |
| External | Pine discs (UruDendro4) | 816 | 14,194 | 72.9 | 52.6 | **24.8** | 20 to 29 |
| External | Honey locust discs | 72 | 1,515 | 143.3 | 226.3 | **145.1** | 121 to 171 |
| External | Disturbed pine cores, full resolution | 42 | 3,083 | 76.5 | 14.5 | **9.7** | 4 to 18 |
| External | Disturbed pine cores, 1,200 DPI | 42 | 3,083 | 50.6 | 13.3 | **8.6** | 4 to 17 |
| External | Disturbed pine cores, 600 DPI | 42 | 3,075 | 72.6 | 20.5 | **8.6** | 4 to 17 |
| External | Disturbed pine cores, 300 DPI | 42 | 3,059 | 81.0 | 35.2 | **11.0** | 4 to 20 |

The table gives errors per 100 rings. Held-out images come from trees that were not used for development. External images come from sources that were not used at all. "Released" is the detector at commit `aa02da4`. "No network" is the best method that was found without a trained network. The interval comes from 2,000 random draws of whole trees. The total of 28.7 takes each source at its stored resolution.

- **Pine and spruce: 9 to 29 errors per 100 rings.** On the cores the result changes little between 600 DPI and the full resolution. 300 DPI gives a few more errors.
- **Hardwood photographs: 44 errors per 100 rings.** Ash and red oak do best, the maples and black walnut do worst ([species table](#accuracy-in-detail)). A person must still check every ring there. The pictures are coarse: 180 pixels per inch, of surfaces sanded with 60 grit. Their authors marked only clear ring edges, so some of the "false" marks may be real rings.
- **Honey locust: 145 errors per 100 rings.** The new detector is no better than the released one here, and its confidence values are wrong as well. The networks have never seen this wood. Other wood that they have not seen can fail in the same way.

## What this means for a measurement

**1. Read `expected_errors` first.** It is the number of false and missed boundaries that the detector expects on the whole path. The table shows how often the count was really right.

| Expected errors on the path | Held-out radii | no error | at most one error | External radii | no error | at most one error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| below 1 | 47 | 77 % | 94 % | 2 | 0 % | 100 % |
| 1 to 2 | 120 | 50 % | 78 % | 44 | 34 % | 66 % |
| 2 to 4 | 235 | 22 % | 46 % | 136 | 22 % | 51 % |
| 4 to 8 | 174 | 4 % | 16 % | 270 | 7 % | 26 % |
| 8 and more | 275 | 0 % | 0 % | 478 | 0 % | 3 % |

Even below 1, about one held-out count in four had an error. From 8 on, almost no radius was free of errors. Mark the rings by hand there, or improve the surface or the scan.

**2. Check the weak places.** `review_list()` returns them, the weakest first. This table shows what a review gains on held-out images. It assumes that the person decides correctly at every place on the list.

| Images | No check: errors per 100 rings | radii without error | Check from 30 % risk: places per 100 rings | errors left | radii without error | Check from 10 % risk: places per 100 rings | errors left | radii without error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Pine discs (UruDendro) | 15.8 | 24 % | 17 | 4.6 | 62 % | 40 | 1.9 | 80 % |
| Pine discs (UruDendro2) | 11.6 | 28 % | 15 | 5.1 | 54 % | 42 | 2.6 | 73 % |
| Spruce cores, 1,200 DPI | 26.0 | 21 % | 22 | 5.4 | 54 % | 48 | 2.1 | 78 % |
| Hardwood strips | 44.1 | 1 % | 53 | 11.8 | 11 % | 102 | 3.2 | 48 % |
| **All held-out images** | 28.7 | 18 % | 32 | 8.1 | 45 % | 68 | 2.8 | 68 % |

A path with 100 rings has about 200 places: each boundary, and each piece between two boundaries. On hardwood a check from 10 % risk covers half of them.

**3. Draw the path with care.**

- Draw it from the bark to the pith. A reversed path gives wrong boundaries. On development images the detector notices 71 % of reversed paths and warns.
- Start at the outer edge of the wood. Marks in the bark count as rings. The outermost ring is then `intervals[0]`. It is not part of `ring_widths`, which holds only rings between two boundaries. This matters for a felling date.
- Stop where the rings begin to run along the path. That happens when a core passes beside the pith. The wood rays cross the path there, and the detector takes them for rings.
- Cross the rings at a right angle, or use `ring_widths_perpendicular`.

**4. Measure a second radius, and crossdate.** No detector can find a ring that is absent on the path. Very narrow rings are often missed too. Spruce core 00014024b has groups of very narrow rings and damaged wood. The detector misses 39 to 57 of its 153 rings.

## Use in code

```python
from dendro.imaging.ring_detector import detect_rings

result = detect_rings("core.png", [(120, 236), (13700, 236)], dpi=3231)  # bark to pith
print(len(result.ring_widths), "rings,", round(result.expected_errors, 1), "errors expected")
for place in result.review_list(min_risk=0.1):
    print(f"{place.start_mm:.1f} to {place.end_mm:.1f} mm: {place.reason} ({place.risk:.0%})")
```

This is larch core 00034004b, measured up to the place where the rings begin to run along the path. It prints `72 rings, 3.8 errors expected` and a list of 7 places to check.

| Field | Meaning |
| --- | --- |
| `boundaries[i].confidence` | Probability that this is a ring boundary |
| `intervals[i].missed_probability` | Probability that at least one more boundary lies in this piece |
| `intervals[i].expected_missed` | Expected number of missed boundaries in this piece. It can exceed 1 |
| `intervals[i].tilt_degrees` | Angle between the path and the shortest way across the ring |
| `ring_widths` | Raw widths along the path, as before |
| `ring_widths_perpendicular` | The same rings, corrected for the angle |
| `direction_agrees` | `False` when the rings suggest that the path runs from the pith to the bark |
| `dpi_check` | Comparison with the resolution in the file |

`detect_rings_in_array` does the same for an image in memory. Keep `sensitivity` at 0.5: on development images, 0.3 and 0.7 made more errors with every source. `max_ring_width_mm` only leads to a warning that names wider rings.

## Limits

**Not tested.** As far as the sources say, no image here comes from a flatbed scanner or from building timber. There is no beech, hemlock, red spruce, white pine, tamarack, birch, elm or chestnut. Hardwood was tested only on coarse photographs. The results for *Picea abies* and *Pinus taeda* are the nearest evidence for red spruce and for hard pines such as pitch pine.

**Known weak points.**

- Wood unlike the training images can fail completely, as honey locust does.
- Wood rays look like rings beside the pith (see [Whole cores](#whole-cores)).
- Dark bands inside wide rings are marked as boundaries. This is the main fault in the three UruDendro4 radii that were inspected because of many false marks.
- A crack or a scratch no longer hides the rings around it, but it is often marked itself. In two synthetic tests such marks had a confidence of 0.92 and 0.81.
- Joints in a stitched image can be marked. They explain 4 of the 147 false marks on the held-out spruce cores.
- A ring narrower than 5 pixels cannot be measured well. The result carries a warning when it has such rings.
- The Matplotlib viewer still suggests boundaries with the released one-line method. On development images that makes almost four times as many errors as the new detector.

**The best next step** is to annotate scans from the scanner, the surfaces and the species that Dendro is used for. The authors of the spruce images trained a network on cores from their own camera. On 14 whole cores it makes 3.1 errors per 100 rings, and this detector makes 9.1, or 7.4 when marks outside the dated rings are left out.

## Accuracy in detail

| Images | Recall | Precision | Missed | False | Mean count error | Radii without error | At most one error | Median width error | Errors per 100, wide limit |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Pine discs (UruDendro) | 89.5 % | 94.5 % | 458 | 228 | -0.9 | 24 % | 45 % | 2.1 % | 12.2 |
| Pine discs (UruDendro2) | 92.9 % | 95.4 % | 287 | 182 | -0.5 | 28 % | 48 % | 1.8 % | 7.6 |
| Spruce cores, full resolution | 79.0 % | 95.1 % | 762 | 147 | -4.6 | 22 % | 39 % | 2.4 % | 20.6 |
| Spruce cores, 1,200 DPI | 79.6 % | 93.5 % | 742 | 200 | -4.0 | 21 % | 36 % | 2.2 % | 23.0 |
| Spruce cores, 600 DPI | 80.1 % | 96.2 % | 717 | 113 | -4.5 | 30 % | 37 % | 2.8 % | 20.9 |
| Spruce cores, 300 DPI | 75.4 % | 94.9 % | 876 | 144 | -5.4 | 22 % | 36 % | 3.7 % | 27.3 |
| Hardwood strips | 77.9 % | 78.0 % | 2,003 | 1,986 | -0.1 | 1 % | 2 % | 5.6 % | 37.6 |
| Pine discs (UruDendro4) | 89.5 % | 86.2 % | 1,488 | 2,028 | +0.7 | 8 % | 22 % | 1.0 % | 22.5 |
| Honey locust discs | 40.7 % | 32.2 % | 898 | 1,301 | +5.6 | 0 % | 0 % | 3.2 % | 125.0 |
| Disturbed pine cores, full resolution | 93.3 % | 96.9 % | 207 | 91 | -2.8 | 5 % | 19 % | 2.7 % | 7.2 |
| Disturbed pine cores, 1,200 DPI | 93.6 % | 97.7 % | 196 | 68 | -3.0 | 7 % | 31 % | 2.7 % | 7.4 |
| Disturbed pine cores, 600 DPI | 92.8 % | 98.5 % | 220 | 44 | -4.2 | 7 % | 17 % | 2.8 % | 8.0 |
| Disturbed pine cores, 300 DPI | 89.7 % | 99.1 % | 314 | 24 | -6.9 | 7 % | 14 % | 3.4 % | 10.9 |

"Mean count error" is the mean difference between detected and annotated rings per radius. Missed and false rings cancel in it, so it can look good when the widths are wrong.

By kind of wood, on held-out images at the stored resolution:

| Wood | Trees | Rings | Released | New | 95 % interval, new | Recall | Precision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Conifer | 31 | 12,029 | 71.2 | **17.2** | 14 to 22 | 87 % | 95 % |
| Ring-porous | 24 | 4,111 | 97.5 | **31.8** | 25 to 39 | 83 % | 85 % |
| Diffuse-porous | 29 | 3,336 | 97.9 | **51.6** | 43 to 61 | 76 % | 73 % |
| Semi-ring-porous | 13 | 1,608 | 101.5 | **59.6** | 47 to 75 | 68 % | 71 % |

Hardwood species on held-out strips:

| Species | Trees | Rings | Released | New | 95 % interval, new | Recall | Precision | New, development trees |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ash (*Fraxinus sp.*) | 5 | 1,155 | 101 | **22** | 11 to 35 | 87 % | 91 % | 21 |
| Red oak (*Quercus rubra*) | 7 | 828 | 92 | **30** | 21 to 45 | 89 % | 82 % | 33 |
| Basswood (*Tilia americana*) | 5 | 807 | 86 | **31** | 23 to 39 | 75 % | 92 % | 46 |
| Hackberry (*Celtis occidentalis*) | 5 | 1,013 | 92 | **37** | 27 to 45 | 71 % | 89 % | 35 |
| White oak group (*Quercus sp.*) | 7 | 1,115 | 102 | **39** | 26 to 57 | 86 % | 77 % | 42 |
| Tulip poplar (*Liriodendron tulipifera*) | 5 | 635 | 82 | **41** | 33 to 52 | 81 % | 79 % | 46 |
| Black cherry (*Prunus serotina*) | 6 | 712 | 107 | **44** | 34 to 57 | 65 % | 88 % | 49 |
| Hickory (*Carya sp.*) | 6 | 912 | 102 | **51** | 34 to 78 | 85 % | 70 % | 46 |
| Black walnut (*Juglans nigra*) | 7 | 696 | 101 | **71** | 65 to 78 | 45 % | 74 % | 67 |
| Sugar maple (*Acer saccharum*) | 7 | 754 | 106 | **75** | 56 to 102 | 85 % | 59 % | 62 |
| Silver maple (*Acer saccharinum*) | 6 | 428 | 114 | **77** | 63 to 91 | 73 % | 60 % | 55 |

There are only 5 to 7 trees for each species, so the intervals are wide. The [authors of the hardwood images](https://doi.org/10.1016/j.inpa.2023.10.002) report F1 values from 0.63 to 0.84 for their network. The values here run from 0.56 to 0.89. They used another split and another matching rule, so this is only a rough comparison.

### Development images

The new detector was scored here with networks that had not seen the tree in question. The other two methods were scored directly. The settings of "No network" were chosen on these images.

| Images | Radii | Rings | Released | No network | New | 95 % interval, new |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Pine discs (UruDendro) | 248 | 4,002 | 44.6 | 18.0 | **14.9** | 10 to 19 |
| Pine discs (UruDendro2) | 216 | 4,201 | 57.6 | 17.5 | **11.1** | 9 to 14 |
| Spruce cores, full resolution | 87 | 3,715 | 86.5 | 30.3 | **20.0** | 13 to 27 |
| Spruce cores, 1,200 DPI | 87 | 3,715 | 86.8 | 28.5 | **18.2** | 12 to 25 |
| Spruce cores, 600 DPI | 87 | 3,703 | 92.7 | 42.0 | **20.8** | 13 to 31 |
| Spruce cores, 300 DPI | 87 | 3,668 | 89.0 | 63.7 | **20.9** | 14 to 29 |
| Hardwood strips | 259 | 9,828 | 93.7 | 49.6 | **44.0** | 39 to 49 |

## Confidence

A confidence of 0.9 should mean that 9 of 10 such boundaries are right. On all held-out images together this holds: the mean confidence is 0.862, and 0.873 of the boundaries are right. The probability of a missed ring is a little too high (0.106 stated, 0.087 found).

| Images | Boundary: stated | found | ranking | Missed ring: stated | found | ranking |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Pine discs (UruDendro) | 0.93 | 0.94 | 0.90 | 0.06 | 0.05 | 0.89 |
| Pine discs (UruDendro2) | 0.93 | 0.95 | 0.86 | 0.06 | 0.04 | 0.84 |
| Spruce cores, full resolution | 0.90 | 0.95 | 0.79 | 0.08 | 0.10 | 0.91 |
| Spruce cores, 1,200 DPI | 0.89 | 0.94 | 0.85 | 0.09 | 0.09 | 0.92 |
| Spruce cores, 600 DPI | 0.90 | 0.96 | 0.83 | 0.08 | 0.09 | 0.91 |
| Spruce cores, 300 DPI | 0.87 | 0.95 | 0.78 | 0.09 | 0.11 | 0.82 |
| Hardwood strips | 0.79 | 0.78 | 0.77 | 0.16 | 0.12 | 0.89 |
| Pine discs (UruDendro4) | 0.85 | 0.86 | 0.89 | 0.18 | 0.06 | 0.94 |
| Honey locust discs | 0.66 | 0.32 | 0.60 | 0.43 | 0.18 | 0.89 |
| Disturbed pine cores, full resolution | 0.95 | 0.97 | 0.89 | 0.04 | 0.04 | 0.81 |
| Disturbed pine cores, 1,200 DPI | 0.95 | 0.98 | 0.91 | 0.03 | 0.03 | 0.85 |
| Disturbed pine cores, 600 DPI | 0.95 | 0.98 | 0.96 | 0.03 | 0.03 | 0.87 |
| Disturbed pine cores, 300 DPI | 0.95 | 0.99 | 0.94 | 0.03 | 0.06 | 0.66 |

"Ranking" is the chance that a right case has a better value than a wrong one. A coin gives 0.5, perfect values give 1.

The values fail in two places. On honey locust the detector is far too sure of its boundaries. On UruDendro4 it expects three times as many missed rings as there are, so it asks for more review than necessary.

All held-out images, by stated confidence:

| Confidence | Cases | Stated | Found |
| --- | ---: | ---: | ---: |
| 0.5 to 0.6 | 1,767 | 0.550 | 0.545 |
| 0.6 to 0.7 | 1,848 | 0.650 | 0.666 |
| 0.7 to 0.8 | 2,124 | 0.752 | 0.771 |
| 0.8 to 0.9 | 3,109 | 0.855 | 0.880 |
| 0.9 to 0.95 | 2,678 | 0.927 | 0.948 |
| 0.95 to 0.98 | 2,914 | 0.967 | 0.973 |
| 0.98 to 1 | 5,646 | 0.991 | 0.992 |

| Probability of a missed ring | Cases | Stated | Found |
| --- | ---: | ---: | ---: |
| 0 to 0.01 | 6,130 | 0.005 | 0.009 |
| 0.01 to 0.02 | 3,061 | 0.015 | 0.016 |
| 0.02 to 0.05 | 3,727 | 0.032 | 0.029 |
| 0.05 to 0.1 | 1,998 | 0.070 | 0.045 |
| 0.1 to 0.2 | 1,357 | 0.143 | 0.085 |
| 0.2 to 0.3 | 622 | 0.246 | 0.162 |
| 0.3 to 0.5 | 1,036 | 0.401 | 0.318 |
| 0.5 to 1 | 1,313 | 0.723 | 0.630 |

The expected number of errors also tells whether an image is good enough:

| Expected errors per 100 boundaries | Held-out: radii | real errors per 100 rings | without error | at most one error | External: radii | real errors per 100 rings | without error | at most one error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| below 5 | 26 | **1.7** | 85 % | 96 % | 3 | **1.9** | 0 % | 33 % |
| 5 to 10 | 103 | **3.5** | 58 % | 82 % | 45 | **5.5** | 27 % | 60 % |
| 10 to 20 | 255 | **12.3** | 23 % | 45 % | 132 | **9.1** | 20 % | 49 % |
| 20 to 40 | 192 | **23.5** | 6 % | 22 % | 244 | **16.2** | 9 % | 27 % |
| 40 to 70 | 141 | **47.4** | 2 % | 4 % | 235 | **27.6** | 2 % | 9 % |
| 70 and more | 134 | **70.3** | 0 % | 2 % | 271 | **75.0** | 0 % | 1 % |

## Whole cores

The authors of the spruce images also published 14 whole cores with ring widths that a person measured and dated. None of these trees was used for development. The files hold widths and no drawn boundaries. The detected widths were therefore aligned with the dated ones by a search in which every missed and every false ring has a cost. Three lines were measured on each core.

| Method | DPI | Missed | False | Of these outside the outermost dated ring | Errors per 100 rings | Errors per 100 rings inside it |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Released | 1,200 | 3,123 | 52 | 0 | 67.1 | 67.1 |
| Released | 3,231 | 2,300 | 276 | 11 | 54.4 | 54.2 |
| No network | 1,200 | 419 | 153 | 84 | 12.1 | 10.3 |
| No network | 3,231 | 417 | 136 | 77 | 11.7 | 10.1 |
| **New** | 1,200 | 328 | 119 | 85 | 9.4 | 7.7 |
| **New** | 3,231 | 320 | 110 | 80 | 9.1 | 7.4 |

Each line starts in front of the wood. The mark at the outer edge of the outermost ring is right, but this score counts it as false. At 1,200 DPI that explains 37 of the 85 marks outside the dated rings. The other 48 lie in the bark. The last column leaves all 85 out. The two columns about marks outside were added after the score. The score did not change.

The [authors' own network](https://zenodo.org/records/7981462) makes 40 false and 11 missed rings on 1,634 rings of the same cores, or 3.1 per 100 (`RealWorldDetectionClasses.xlsx` in their archive). It is clearly better on this material.

For 11 more cores only the dated number of rings is known:

| Core | Species | Dated rings | Marks on three lines | Marks before the rays | Expected errors |
| --- | --- | ---: | ---: | ---: | ---: |
| 34004a | *Larix decidua* | 82 | 102 to 121 | 67 to 73 | 117 to 130 |
| 34004b | *Larix decidua* | 77 | 170 to 175 | 73 to 76 | 79 to 105 |
| 34012a | *Larix decidua* | 84 | 76 to 78 |  | 7 to 13 |
| 34012b | *Larix decidua* | 86 | 83 to 88 |  | 23 to 38 |
| 34050a | *Larix decidua* | 86 | 81 to 83 |  | 8 to 12 |
| 34060a | *Larix decidua* | 80 | 74 to 81 |  | 45 to 66 |
| 34060b | *Larix decidua* | 89 | 89 to 90 |  | 16 to 18 |
| 34064a | *Larix decidua* | 93 | 89 to 92 |  | 16 to 19 |
| 34064b | *Larix decidua* | 93 | 94 to 95 |  | 17 to 28 |
| 37029b | *Larix decidua* | 208 | 287 to 342 | 190 to 211 | 190 to 272 |
| 70040a | *Pinus sylvestris* | 95 | 152 to 175 | 97 to 100 | 77 to 80 |

On seven cores the count is between 10 too low and 2 too high. Equal counts can still hide errors that cancel. The other four cores pass beside the pith, and the rings run along the path for the last 20 to 28 mm. There the detector counts wood rays. The expected errors are high on all four, so the result does warn. The place where the rays start was read by eye from the marks, after the score. The authors' network handles these cores much better: its table lists 18 false detections on the 978 rings of the ten larch cores. It does not list missed rings for them.

## Angle correction

A path that crosses the rings at an angle makes them look too wide, by a factor of 1 / cos(angle). The detector estimates the tilt of the rings along the path and gives both widths. `ring_widths` stays raw. Nothing switches to corrected widths by itself. A warning appears when the raw widths are more than 5 % too wide in total.

Paths at 25° to 45° to the radius:

| Images | Widths | Raw width / true width | Corrected width / true width | Median error, raw | Median error, corrected |
| --- | ---: | ---: | ---: | ---: | ---: |
| Pine discs (UruDendro) | 4,048 | 1.175 | **1.005** | 17.5 % | **2.5 %** |
| Pine discs (UruDendro2) | 4,223 | 1.180 | **1.004** | 18.0 % | **2.5 %** |
| Honey locust discs | 123 | 1.112 | **1.011** | 11.2 % | **3.5 %** |
| Pine discs (UruDendro4) | 13,675 | 1.160 | **1.013** | 16.0 % | **2.2 %** |
| Pine discs (UruDendro) (development) | 3,733 | 1.177 | **1.005** | 17.7 % | **2.5 %** |
| Pine discs (UruDendro2) (development) | 4,156 | 1.177 | **1.005** | 17.8 % | **2.6 %** |

The search covers tilts up to 51°. Rings with a stronger tilt can be lost.

## Resolution, contrast and large scans

**Resolution.** Every width is a pixel count divided by the resolution, so a wrong DPI value scales the whole series. `check_dpi` compares the value in use with the value stored in the file. If they differ by more than 0.5 %, the warning names both values and the factor by which the widths would be wrong. 72 and 96 DPI get a separate message, because programs write these values when they do not know the resolution. `detect_rings` puts the warning first in `result.warnings` and the full comparison in `result.dpi_check`. `dendro measure` now takes the resolution from the file when `--dpi` is not given. Until now it assumed 1,200 DPI without a word.

**Contrast.** `check_contrast` compares the spread of the brightness with the bit depth that the scan uses. The same wood gives the same answer at 8, 12 and 16 bits.

**Large scans.** Only the pixels near the path are analysed. The numbers below are for a synthetic 16-bit gray scan of 20,000 x 8,000 pixels (320 MB) and a path across its whole width. They were measured on an Apple M1 Max while other jobs were running, and the fastest of three runs is given ([record](validation/imaging-v1/large-scan.json)).

| Step | Released: time | peak memory | New: time | peak memory |
| --- | ---: | ---: | ---: | ---: |
| `detect_rings` | 3.1 s | 845 MB | 2.1 s | 920 MB |
| Conversion for display | 2.3 s | 4,914 MB | 0.8 s | 956 MB |
| `detect_rings`, colour scan (960 MB, one run) | 4.3 s | 2,445 MB | 3.1 s | 2,207 MB |
| Conversion for display, colour scan (one run) | 5.5 s | 14,518 MB | 3.6 s | 3,039 MB |

Decoding the file takes most of the time in `detect_rings`: 1.7 s of 2.1 s for the gray scan. OpenCV reads at most 2^30 pixels. `load_image` now says so and names the setting that raises the limit.

## How it works

1. The detector cuts a band of parallel lanes around the path and straightens it. The band covers 1 mm on each side from 300 DPI on, and more on coarser images.
2. It normalises brightness locally and limits outliers. A crack or a pen mark can then not outweigh the rings on the rest of the path.
3. It estimates the tilt of the rings along the path and shifts the lanes, so that a tilted boundary lines up in all lanes.
4. Three small networks with different random starts rate every position. Each has 70,129 parameters. They run with NumPy alone and are stored in the package (`ring_weights.py`, 0.5 MB).
5. A boundary is accepted when its probability reaches `1 - sensitivity`. The probability that is left over between two boundaries is the probability of a missed boundary there.

The path must run from the bark to the pith. In conifers a boundary then is a sharp change from bright earlywood to dark latewood. The released detector chose between the two directions by itself and accepted a reversed path without a word.

## Other methods that were tested

All of these were compared on development trees only. "Mean error" is the mean over the four development sources, in errors per 100 rings. Spruce counts once, as the mean of its four resolutions.

- **No network.** The same aligned lanes, edge filters at four scales and a search for the best sequence of boundaries with a preference for even ring widths. Its settings come from a random search on all development images. On the images that it was tuned on, its mean error is 31.5. The networks have 22.5 on trees that they had not seen in training. The tables show the same order on held-out trees.
- **One network or three.** One network has a mean error of 23.2 to 24.1, depending on the random start. Three have 22.5, and their confidence values rank true boundaries above false ones a little better.
- **A network that sees every lane.** It was no better than the network that sees the lanes in eight groups (25.4 and 24.3 in an earlier comparison).
- **A rule for wide gaps.** A gap wider than `max_ring_width_mm` was searched again for a weaker boundary. 40 % of the annotated rings on the UruDendro development discs are wider than the default of 10 mm, so the rule added errors (21.9 instead of 15.6 per 100 rings on UruDendro). It was removed. The setting now only leads to a warning that names the wide rings.
- **Automatic direction.** The detector compares the evidence for both directions of the path. It gives a wrong warning on 11 of 1,059 development radii and would notice 71 % of reversed paths. That is good enough for a warning (`direction_agrees`), but not for a switch without a person.
- **One line of pixels.** The viewer still uses the released one-line method. It now ignores single strong marks when it sets the threshold, so one crack no longer hides every ring. The price is a slightly higher mean error: 84.1 instead of 82.1 at the viewer's sensitivity of 0.7, and 71.6 instead of 71.0 at 0.5.

## Images

| Source | Wood | Images | Trees (development / held out) | Pixels per inch | Licence |
| --- | --- | ---: | ---: | --- | --- |
| [UruDendro](https://zenodo.org/records/15110647) | *Pinus taeda*, photographs of sanded discs | 64 | 7 / 7 | 56 to 171, published scale | CC BY 4.0 |
| [UruDendro2](https://zenodo.org/records/15652452) | *Pinus taeda*, phone photographs of discs | 53 | 9 / 9 | 116 to 196, nominal | CC BY 4.0 |
| [Indiana hardwoods](https://doi.org/10.1016/j.inpa.2023.10.002) | 11 hardwood species, radial strips from photographs of discs sanded with 60 grit | 503 | 70 / 66 | 180, nominal | MIT |
| [Spruce core tiles](https://zenodo.org/records/7981462) | *Picea abies*, increment cores under a microscope camera | 60 | 13 / 15 | 3,231, published scale | CC BY 4.0 |
| [UruDendro4](https://zenodo.org/records/15653340) | *Pinus taeda*, photographs of discs | 102 | external, 24 | 101 to 361, nominal | CC BY 4.0 |
| [UruDendro3a](https://zenodo.org/records/15652668) | *Gleditsia triacanthos* (honey locust, ring-porous), discs | 9 | external, 9 | 210 to 304, nominal | CC BY 4.0 |
| [Pine cores from a debris-flow site](https://zenodo.org/records/22915111) | *Pinus sylvestris*, sanded cores with disturbed growth | 9 | external, 7 | 5,000, nominal | CC BY 4.0 |

[sources.json](validation/imaging-v1/sources.json) lists every archive with its size, checksums and licence. Archives above 3 GB were read in part. Each file taken from them was checked against the CRC-32 in the archive, and the listed MD5 is the published one. The images are not in this repository. The spruce tiles give 70 core pieces from 30 trees. Ten pieces are not scored, because their direction of growth is not clear or because too few rings lie on one side of the pith.

"Nominal" means that the source gives no scale. The scale then comes from a stated diameter class, an assumed diameter of 300 mm, screws in the picture or the usual core diameter. A nominal scale affects the widths in millimetres and the 1 mm limit of the matching rule. It does not affect the ring counts much.

Core images were also reduced to 1,200, 600 and 300 pixels per inch, because these are common scanner settings. Most disc photographs are coarser than 200 pixels per inch, so they cannot stand for a 1,200 DPI scan.

No open set with drawn boundaries was found for beech, hemlock, red spruce or white pine, or for flatbed scans of building timber.

## Rules

**Split.** Whole trees went to development or held-out, within each source and species, in the order of a SHA-256 hash of the tree name. The [split](validation/imaging-v1/split.csv) was committed at `dd8fca6`, before any tuning. Three sources were kept out of tuning completely. They are called external here. All choices used development trees only. Held-out and external images were scored once, with the final networks.

**Radii.** A disc gives eight radii at even angles from the outermost ring to the pith. A hardwood strip gives one. A core gives three parallel lines, from the bark side to 2.5 mm before the pith.

**Matching.** Detected and annotated boundaries are paired one to one. A pair counts when the distance is at most 25 % of the narrower neighbouring ring, but at least 3 pixels and at most 1 mm. On the UruDendro development discs, single annotators differ from the consensus by more than this limit at 0.35 % of 7,765 boundaries. The tables also give a second score with a limit of 50 % ("wide"). It separates a badly placed boundary from a missed or false ring.

**Errors per 100 rings** are missed plus false boundaries, divided by annotated boundaries. A radius "without error" has no missed and no false boundary. For dating this is the number that matters most, because one error shifts all older rings by a year.

## Corrections during the study

These faults were in the evaluation or in earlier versions of the new detector. All but the last were found on development images and corrected before any held-out image was scored.

- 20 of 80 core images run through the pith into the opposite radius. Their paths did not run from bark to pith. Radii now end before the pith (`ec0791a`).
- The hardwood authors marked only clear ring edges. Wood outside the marked span was first scored as if it had no rings (`ec0791a`).
- The spruce cores are joined from tiles. The first version left black lines one pixel wide between tiles in 6 of 23 development runs, and it kept black padding at the end of 5 runs.
- The copy of the released detector used the path sampler of the package. A correction there changed the baseline. The copy is now independent, and it gives the same boundaries as the released code on 480 of 480 development runs.
- Commit `dc4b05e` says that the one-line method searches wide gaps again and uses a typical strong peak as its reference. Both made it worse on real wood. `bc7fd6c` takes them back.
- The first run of the held-out score stopped at the new detector. Rounding had put the end of 18 held-out paths one pixel outside the image, and the detector rejects such paths. That run had already written the held-out tables of the released method and of the method without a network. It gave no held-out result for the new detector. The loader was corrected (`1530313`), no development or external path changed, and all three methods were scored again with unchanged code.

Two development labels are wrong and were left in place. In spruce core 8002b a broken piece (46 boundaries) lies the wrong way round, so its three radii run from pith to bark. It was not used for training. The direction check flags this piece. On UruDendro disc F09d the drawn rings are shifted against the visible ones. A shift of the marks by at most 0.8 mm, chosen for each radius, would lower the errors on its eight radii from 108 to 5. These labels cause 2.6 of the 14.9 errors per 100 rings on the UruDendro development discs, and they stay in the score.

Before the split was frozen, one image each of four trees that are now held out (hardwoods 037, 113 and 144, UruDendro F03) and part of one external core (pt4_51_c) had been viewed. After the split only development images were viewed until the final score, with one exception: the position of the pith on the 11 larch and pine cores was read by eye, before any detector ran on them.

## Repeat the measurements

```sh
python scripts/fetch_imaging_data.py DATA        # 9.1 GB on disk; large archives are read in part
python scripts/validate_imaging.py score --data DATA --split heldout --detector current --output rows.json
python scripts/validate_imaging.py report --rows rows.json --name heldout-current
python scripts/validate_imaging.py oblique --data DATA --split heldout --output oblique-heldout.json
python scripts/validate_imaging.py whole --data DATA --output whole-cores-current.csv
python scripts/validate_imaging.py counts --data DATA --output counted-cores-current.csv
python scripts/benchmark_imaging.py --scan scan.tif
```

`--detector baseline` is the released method, `--detector classical` the method without a network, and `--detector current` the new one. The [result files](validation/imaging-v1/README.md) use the same words in their names. At commit `1ac6235` all held-out and external scores, the oblique paths and the core tables were measured a second time. All 21 files came out the same, byte for byte. With `--workers 3` that takes about six minutes on an Apple M1 Max.

The held-out images are now used up: they belong to the regression evidence. A later change to the detector needs new images for an unbiased score.

`scripts/train_imaging.py` describes how the networks were trained. It needs PyTorch, which is not a dependency of Dendro.
