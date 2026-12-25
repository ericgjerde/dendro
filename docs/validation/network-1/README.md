# How often the network engine is right

**December 2026 | Dendro 0.4**

`dendro date` and `dendro date-building` make two kinds of claims. This page tests both.

- **Exact year** (`recommended`): the last ring grew in the stated year. A claim that is one year off is wrong.
- **Within two years** (`placed`): a claim that is three years off is wrong.

The dates in the archive count as true. The number in parentheses is how many wrong claims to expect from the probabilities that the engine states itself. The goal is that 99 of 100 claims are right.

## The blind test

The test used 72 sites in 36 places, with 2,217 series that nobody in this project had looked at. [The rules](../../../data/network/blind-test.md) were written before the first of these files was opened. The engine was [frozen](../../../data/network/protocol.json) on 25 December 2026. The test ran once ([log](sealed-log.jsonl)).

The rules name one main result: pieces of 50 to 150 rings, counted with care.

- **Exact year.** Shown: 301 of 301 claims were right. With 95 % confidence, at least 99 % are right.
- **Within two years.** Met, but not proven: 223 of 223 claims were right. The test is too small to prove 99 %; the 95 % bound is 98.7 %.

| Claim | Claims | Right | Share | 95 % bound | Places with a claim | Places without an error | 95 % bound |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Exact year | 301 | 301 | 100.0 % | 99.0 % | 21 | 21 | 86.7 % |
| Within two years | 223 | 223 | 100.0 % | 98.7 % | 28 | 28 | 89.8 % |
| Exact year, with corrected archive dates | 301 | 301 | 100.0 % | 99.0 % | 21 | 21 | 86.7 % |
| Within two years, with corrected archive dates | 223 | 223 | 100.0 % | 98.7 % | 28 | 28 | 89.8 % |

The first bound treats every claim as independent. The second one counts whole places, and one wrong claim makes a place wrong.

The main result holds no wrong claim.

The other versions have no goal:

| Rings | Samples | Exact year | Wrong (expected) | Within two years | Wrong (expected) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Whole series, every absent ring known | 2,217 | 26.2 % | 1 (1.1) | 3.6 % | 0 (0.3) |
| Whole series, counted with care | 2,217 | 14.2 % | 1 (1.3) | 11.4 % | 1 (0.9) |
| Pieces, every absent ring known | 3,284 | 16.5 % | 0 (1.2) | 1.4 % | 0 (0.2) |
| **Pieces, counted with care** | 3,284 | 9.2 % | 0 (1.6) | 6.8 % | 0 (0.8) |
| Pieces, counted with the usual errors | 3,284 | 7.5 % | 2 (1.3) | 6.7 % | 0 (0.8) |
| Pieces, poor count, stated as automatic | 3,284 | 0.0 % | 0 (0.0) | 0.3 % | 0 (0.1) |
| Control: pieces back to front | 3,284 | 0.0 % | 0 (0.0) | 0.0 % | 0 (0.0) |

- **Controls.** 0 of 3,284 controls got a claim. This is within the limit of 1 %. If half of all samples were controls, 100.0 % of the claims would be right.

- **Archive dates.** Before the engine dated any sample, the checks in the rules found wrong dates in three cores ([details](../../archive-errors.md#the-early-part-of-a-single-series)). IL006 571813 and 571823 come from one tree and are one year too late before about 1920. CANA037 120031 is 15 years too late before about 1760.

- **Left out.** [`sealed-notes.csv`](sealed-notes.csv) names 56 files and series that the rules leave out, with the reason.

One simulated building for each site that allows it: six trees, cut within 30 years, with 50 to 80 rings each.

| Buildings | Timbers | Exact year | Wrong (expected) | Within two years | Wrong (expected) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Every absent ring known | 324 | 34.0 % | 1 (0.2) | 3.1 % | 0 (0.0) |
| Counted with care | 330 | 21.5 % | 0 (0.3) | 16.4 % | 0 (0.2) |
| Counted with the usual errors | 348 | 16.7 % | 1 (0.3) | 14.4 % | 0 (0.2) |
| Counted with care, search of 150 years | 324 | 22.8 % | 0 (0.3) | 20.4 % | 0 (0.3) |
| The same without the true year | 336 | 0.0 % | 0 (0.0) | 0.6 % | 2 (0.0) |

Every wrong claim outside the main result, with its cause:

| Version | Sample | Wood | Archive year | Claimed year | Cause |
| --- | --- | --- | ---: | ---: | --- |
| Piece, usual errors | IL021 RBO17B | oak of unknown species | 2014 | 2013 | One ring edge was missed, 11 rings before the end. |
| Piece, usual errors | VA021 BWR31A | baldcypress | 1809 | 1808 | One ring edge was missed, 2 rings before the end. |
| Whole series, counted with care | VA021 BWR50D | baldcypress | 1940 | 1939 | One ring is absent on the core, 8 years before the end. |
| Whole series, absent rings known | WV009 PIRI40B | pitch pine | 2014 | 1938 | By chance, the core fitted when it was read from bark to pith. The program gives a warning when it reads a core in that direction. |
| Whole series, counted with care | WV009 PIRI40B | pitch pine | 2014 | 1938 | The same core. |
| Building, absent rings known | IL006 571823 | shortleaf pine | 1906 | 1905 | The archive date of this core is one year too late. The claimed year is right. |
| Building, usual errors | OH013 HUB08A | American beech | 1999 | 1998 | One ring is absent on the core, 3 years before the end. |
| Building, without the true year | CANA668 1328b | Norway spruce | 2006 | 1871 | The search left out the true years. |
| Building, without the true year | CANA668 1317a | Norway spruce | 2009 | 1874 | Another timber of the same building. |

The main result for each kind of wood:

| Species | Samples | Exact year | Wrong (expected) | Within two years | Wrong (expected) |
| --- | ---: | ---: | ---: | ---: | ---: |
| tuliptree | 48 | 39.6 % | 0 (0.1) | 22.9 % | 0 (0.0) |
| eastern hemlock | 422 | 26.5 % | 0 (0.5) | 17.1 % | 0 (0.2) |
| black oak | 37 | 16.2 % | 0 (0.1) | 21.6 % | 0 (0.0) |
| oak of unknown species | 201 | 18.4 % | 0 (0.2) | 11.9 % | 0 (0.1) |
| American beech | 28 | 10.7 % | 0 (0.0) | 17.9 % | 0 (0.0) |
| white oak | 593 | 15.8 % | 0 (0.5) | 10.3 % | 0 (0.2) |
| shortleaf pine | 63 | 0.0 % | 0 (0.0) | 17.5 % | 0 (0.0) |
| overcup oak | 51 | 5.9 % | 0 (0.0) | 9.8 % | 0 (0.0) |
| chestnut oak | 93 | 5.4 % | 0 (0.0) | 6.5 % | 0 (0.0) |
| pin oak | 21 | 9.5 % | 0 (0.0) | 0.0 % | 0 (0.0) |
| shagbark hickory | 22 | 4.5 % | 0 (0.0) | 4.5 % | 0 (0.0) |
| red pine | 144 | 4.2 % | 0 (0.0) | 2.1 % | 0 (0.0) |
| sugar maple | 319 | 2.2 % | 0 (0.1) | 1.9 % | 0 (0.0) |
| black spruce | 113 | 1.8 % | 0 (0.0) | 1.8 % | 0 (0.0) |
| pitch pine | 69 | 0.0 % | 0 (0.0) | 2.9 % | 0 (0.0) |
| baldcypress | 533 | 0.8 % | 0 (0.0) | 1.1 % | 0 (0.0) |
| paper birch | 17 | 0.0 % | 0 (0.0) | 0.0 % | 0 (0.0) |
| white ash | 13 | 0.0 % | 0 (0.0) | 0.0 % | 0 (0.0) |
| European larch | 120 | 0.0 % | 0 (0.0) | 0.0 % | 0 (0.0) |
| Dahurian larch | 19 | 0.0 % | 0 (0.0) | 0.0 % | 0 (0.0) |
| dawn redwood | 14 | 0.0 % | 0 (0.0) | 0.0 % | 0 (0.0) |
| Norway spruce | 37 | 0.0 % | 0 (0.0) | 0.0 % | 0 (0.0) |
| white spruce | 70 | 0.0 % | 0 (0.0) | 0.0 % | 0 (0.0) |
| Virginia pine | 33 | 0.0 % | 0 (0.0) | 0.0 % | 0 (0.0) |
| balsam poplar | 17 | 0.0 % | 0 (0.0) | 0.0 % | 0 (0.0) |
| northern white cedar | 187 | 0.0 % | 0 (0.0) | 0.0 % | 0 (0.0) |

**What it covers.** All 72 sites are stands of trees, sampled between 1965 and 2023: 29 in the Midwest, 28 in eastern Canada, 13 in the South and two in the Northeast (Pennsylvania and Rhode Island). None of them is an old building. The studies on open data below cover old buildings and New England.

## Single samples from open sites

These data also shaped the engine, so the results can be too good. For each sample, the references leave out its own site, sites with the same name, sites within 15 km and sites with some of the same trees. The archive series were cut into pieces of 50 to 150 rings.

| Rings | Samples | Exact year | Wrong (expected) | Within two years | Wrong (expected) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Every absent ring known | 22,418 | 21.5 % | 2 (10.4) | 1.5 % | 3 (1.6) |
| Counted with care | 22,418 | 13.1 % | 6 (13.3) | 8.1 % | 1 (7.0) |
| Counted with the usual errors | 22,418 | 11.1 % | 16 (11.3) | 7.7 % | 1 (6.7) |
| Poor count, stated as reviewed | 22,418 | 0.3 % | 4 (0.4) | 0.6 % | 2 (0.5) |
| Poor count, stated as automatic | 22,418 | 0.0 % | 0 (0.0) | 0.4 % | 0 (0.4) |
| Control: back to front | 22,418 | 0.0 % | 0 (0.0) | 0.0 % | 8 (0.1) |

- **Every absent ring known:** as after the work of an expert.
- **Counted with care:** absent rings are missing from the count, because nobody can see them on one radius.
- **Counted with the usual errors:** in 3 of 10 pieces, 1 ring in 100 is also missed or counted twice.
- **Poor count:** the errors of the detector without a check. Do not state such a count as `reviewed`.
- **Control:** the piece runs in the wrong direction, so every claim about it is wrong.

**All 6 wrong exact years in the second row have the same cause.** In one year, 5 to 27 rings before the end, the tree formed no ring at the place of the core. The count lacks this year, and the result is one year too early. A core from another side of the tree can show such a ring. Sugar maple is affected most: 3 of its 29 exact years were wrong. In the third row, 15 of the 16 wrong years are one year off, and one is two years off.

### Does the stated probability hold?

![The share of right years is as high as the stated probability, or higher](probability.svg)

The archive holds samples that somebody was able to date. The engine assumes that half of all samples cannot be dated at all. This makes it too modest for these samples, above all when it states a low probability. For the 2,492 samples with at least 99 %, it stated 99.5 % on average, and 99.4 % of the years were right. The figure shows the samples that were counted with the usual errors.

### More rings give more dates

![The share of samples with a date grows with the number of rings](length.svg)

| Rings | Samples | Exact year | Wrong (expected) | Within two years | Wrong (expected) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 50–64 | 5,271 | 3.3 % | 0 (0.9) | 2.3 % | 0 (0.6) |
| 65–79 | 4,751 | 7.6 % | 0 (1.7) | 4.0 % | 0 (0.8) |
| 80–99 | 5,146 | 14.2 % | 1 (3.3) | 9.4 % | 1 (1.9) |
| 100–129 | 5,185 | 21.7 % | 3 (4.9) | 13.2 % | 0 (2.5) |
| 130–150 | 2,038 | 27.4 % | 2 (2.4) | 17.0 % | 0 (1.2) |

### The kind of wood

| Species | Samples | Exact year | Wrong (expected) | Within two years | Wrong (expected) |
| --- | ---: | ---: | ---: | ---: | ---: |
| tuliptree | 414 | 39.4 % | 0 (0.6) | 15.0 % | 0 (0.2) |
| black oak | 177 | 30.5 % | 0 (0.3) | 11.9 % | 0 (0.1) |
| white oak | 3,267 | 28.1 % | 0 (3.7) | 12.0 % | 0 (1.5) |
| bur oak | 391 | 24.8 % | 0 (0.5) | 14.1 % | 0 (0.2) |
| eastern hemlock | 3,951 | 23.3 % | 2 (4.0) | 14.1 % | 0 (2.0) |
| oak of unknown species | 534 | 21.5 % | 0 (0.5) | 9.7 % | 0 (0.2) |
| chestnut oak | 572 | 12.2 % | 0 (0.4) | 9.8 % | 0 (0.2) |
| post oak | 290 | 6.6 % | 0 (0.1) | 15.2 % | 0 (0.2) |
| eastern red cedar | 1,517 | 9.3 % | 0 (0.8) | 11.9 % | 0 (0.7) |
| shagbark hickory | 246 | 13.4 % | 0 (0.2) | 7.7 % | 0 (0.1) |
| red oak | 398 | 9.6 % | 0 (0.2) | 10.1 % | 0 (0.1) |
| pitch pine | 391 | 5.1 % | 1 (0.1) | 6.4 % | 0 (0.1) |
| eastern white pine | 1,091 | 5.9 % | 0 (0.4) | 5.5 % | 0 (0.2) |
| red spruce | 2,308 | 6.4 % | 0 (0.8) | 4.9 % | 1 (0.5) |
| white spruce | 562 | 7.6 % | 0 (0.2) | 0.9 % | 0 (0.0) |
| sugar maple | 862 | 3.4 % | 3 (0.1) | 4.3 % | 0 (0.1) |
| Atlantic white cedar | 1,325 | 2.9 % | 0 (0.3) | 3.3 % | 0 (0.2) |
| red pine | 836 | 1.0 % | 0 (0.1) | 1.6 % | 0 (0.1) |
| black ash | 274 | 0.4 % | 0 (0.0) | 1.8 % | 0 (0.0) |
| black spruce | 462 | 0.4 % | 0 (0.0) | 1.5 % | 0 (0.0) |
| northern white cedar | 1,038 | 0.4 % | 0 (0.0) | 0.6 % | 0 (0.0) |
| baldcypress | 278 | 0.0 % | 0 (0.0) | 0.0 % | 0 (0.0) |

Kinds of wood with fewer than 150 pieces are in [`results.json`](results.json).

### The distance to the nearest reference

New England pieces, with all references within the given distance left out:

| No reference within | Samples | Exact year | Wrong (expected) | Within two years | Wrong (expected) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 15 km | 4,602 | 11.2 % | 0 (2.3) | 6.7 % | 0 (1.3) |
| 50 km | 4,602 | 8.9 % | 0 (1.9) | 5.8 % | 0 (1.1) |
| 100 km | 4,602 | 6.4 % | 0 (1.3) | 4.6 % | 0 (0.9) |
| 200 km | 4,602 | 3.3 % | 0 (0.7) | 2.0 % | 0 (0.5) |
| 400 km | 4,602 | 0.3 % | 0 (0.1) | 0.4 % | 0 (0.1) |

### New England by kind of wood

The same pieces, with no reference within 15 km. A date is an exact year or a year within two years:

| Wood | Sites | Samples | With a date | Samples with 100 rings or more | With a date |
| --- | ---: | ---: | ---: | ---: | ---: |
| eastern hemlock | 22 | 1,160 | 38 % | 383 | 64 % |
| red spruce | 9 | 700 | 30 % | 257 | 56 % |
| oak | 18 | 498 | 16 % | 147 | 35 % |
| Atlantic white cedar | 19 | 1,284 | 6 % | 405 | 17 % |
| eastern red cedar | 1 | 138 | 1 % | 47 | 4 % |
| white pine, pitch pine and red pine | 6 | 393 | 0 % | 84 | 0 % |
| sugar maple, ash and balsam fir | 5 | 429 | 0 % | 45 | 0 % |

### Old and new wood

| Century of the last ring | Samples | Exact year | Wrong (expected) | Within two years | Wrong (expected) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1200s | 48 | 0.0 % | 0 (0.0) | 0.0 % | 0 (0.0) |
| 1300s | 102 | 0.0 % | 0 (0.0) | 0.0 % | 0 (0.0) |
| 1400s | 168 | 5.9 % | 0 (0.1) | 8.3 % | 0 (0.1) |
| 1500s | 269 | 2.6 % | 0 (0.0) | 4.1 % | 0 (0.1) |
| 1600s | 596 | 6.5 % | 0 (0.2) | 5.9 % | 0 (0.1) |
| 1700s | 1,843 | 8.1 % | 0 (0.8) | 7.2 % | 0 (0.6) |
| 1800s | 4,035 | 10.7 % | 2 (2.3) | 9.3 % | 0 (1.3) |
| 1900s | 7,711 | 16.4 % | 1 (5.4) | 8.2 % | 0 (2.4) |
| 2000s | 7,604 | 13.7 % | 3 (4.5) | 8.2 % | 1 (2.4) |

## Timbers of one building

The archive has 34 open sites that each hold two or more timbers of one old building. 33 of these buildings got at least one date, and 31 got at least one exact year.

| Timbers of old houses | Timbers | Exact year | Wrong (expected) | Within two years | Wrong (expected) |
| --- | ---: | ---: | ---: | ---: | ---: |
| One by one | 495 | 24.4 % | 0 (0.6) | 23.8 % | 0 (0.4) |
| Together | 495 | 49.7 % | 0 (0.8) | 28.5 % | 0 (0.5) |
| Together, every absent ring known | 495 | 72.1 % | 0 (0.6) | 9.9 % | 0 (0.1) |

The buildings in New England and eastern New York:

| Building | From Walpole | Wood | Timbers | Rings (median) | Newest ring | Dated one by one | Dated together | of these, exact year |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| West Dummerston Covered Bridge (VT011) | 22 km | eastern hemlock | 4 | 242 | 1847 | 4 | 4 | 4 |
| West Brattleboro Apartments (VT010) | 29 km | eastern hemlock | 14 | 161 | 1869 | 11 | 12 | 11 |
| Guilford Center Meeting House (VT009) | 36 km | eastern hemlock | 2 | 238 | 1834 | 2 | 2 | 2 |
| Green River House (VT013) | 39 km | eastern hemlock | 3 | 228 | 1834 | 3 | 3 | 3 |
| United Methodist Church, Townsend (MA013) | 75 km | oak of unknown species | 7 | 124 | 1769 | 3 | 6 | 4 |
| First Parish Church, Groton (MA009) | 86 km | oak of unknown species | 9 | 107 | 1753 | 5 | 6 | 2 |
| Crailo House Rensselaer (NY046) | 119 km | oak of unknown species | 6 | 127 | 1706 | 4 | 4 | 3 |
| Mabee Farm (NY044) | 133 km | oak of unknown species | 10 | 144 | 1793 | 8 | 10 | 7 |
| Coffin House Newbury (MA004) | 133 km | oak of unknown species | 7 | 112 | 1712 | 1 | 0 | 0 |
| Cooper-Frost-Austin House, Cambridge (MA006) | 134 km | oak of unknown species | 4 | 112 | 1680 | 1 | 2 | 0 |
| Tuttle House, Ipswich (MA011) | 136 km | oak of unknown species | 6 | 111 | 1671 | 0 | 4 | 0 |
| Fairbanks House, Dedham (MA008) | 138 km | oak of unknown species | 10 | 83 | 1682 | 2 | 6 | 4 |
| Gedney House, Salem (MA010) | 139 km | oak of unknown species | 4 | 95 | 1702 | 1 | 3 | 2 |
| Pierce House, Dorchester (MA012) | 141 km | oak of unknown species | 15 | 94 | 1703 | 4 | 11 | 7 |
| Deane Winthrop House, Winthrop (MA007) | 142 km | oak of unknown species | 8 | 89 | 1695 | 1 | 2 | 1 |

The next table uses simulated buildings: six trees of one site, cut within 30 years, with 50 to 80 rings each.

| Building | Timbers | Exact year | Wrong (expected) | Within two years | Wrong (expected) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Every absent ring known | 1,974 | 38.1 % | 1 (1.6) | 2.7 % | 1 (0.3) |
| Counted with care | 1,950 | 23.8 % | 0 (2.1) | 17.4 % | 2 (1.1) |
| Counted with the usual errors | 1,992 | 22.2 % | 2 (2.0) | 14.4 % | 0 (1.0) |
| Poor count, stated as automatic | 1,943 | 0.1 % | 0 (0.0) | 0.2 % | 0 (0.0) |
| Two kinds of wood | 1,452 | 16.1 % | 1 (1.1) | 12.7 % | 0 (0.7) |
| Three timbers | 1,128 | 15.5 % | 0 (0.9) | 12.2 % | 0 (0.5) |
| Two timbers from each of three trees | 1,740 | 25.9 % | 1 (1.8) | 12.6 % | 1 (0.9) |
| Cut within 150 years | 1,985 | 13.9 % | 2 (1.3) | 10.3 % | 0 (0.8) |
| One of six from another region | 2,046 | 19.4 % | 1 (1.8) | 11.2 % | 1 (0.8) |
| Stated place 200 km off | 1,968 | 18.9 % | 0 (1.8) | 11.7 % | 0 (0.7) |
| No reference within 700 km | 1,932 | 1.1 % | 0 (0.2) | 0.7 % | 0 (0.1) |
| Search of 150 years | 1,968 | 26.1 % | 0 (2.3) | 16.0 % | 3 (1.1) |
| Search of 150 years without the true year | 1,932 | 0.0 % | 0 (0.0) | 0.0 % | 0 (0.0) |
| The same with two timbers | 790 | 0.0 % | 0 (0.0) | 0.0 % | 0 (0.0) |

4 of the 16 wrong claims in this table concern series whose archive date is itself wrong ([list](../../archive-errors.md)). The engine gave the corrected year.

### The years between two timbers

The engine also states how many years lie between the last rings of two timbers that match each other. These claims do not need a calendar date. For the timbers of the 34 old buildings, counted with care, 3,294 of 3,295 were right. The simulated buildings:

| Building | Pairs that match | Exact number of years | Wrong (expected) | Within two years | Wrong (expected) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Every absent ring known | 3,330 | 1,348 | 9 (4.3) | 208 | 3 (1.1) |
| Counted with care | 3,330 | 382 | 0 (2.5) | 1,145 | 8 (4.0) |
| Counted with the usual errors | 3,129 | 354 | 2 (2.1) | 902 | 1 (3.5) |
| Poor count, stated as automatic | 60 | 0 | 0 (0.0) | 1 | 0 (0.0) |
| Two kinds of wood | 1,639 | 115 | 2 (0.8) | 420 | 0 (1.6) |
| Three timbers | 661 | 51 | 0 (0.3) | 198 | 1 (0.8) |
| Two timbers from each of three trees | 3,224 | 540 | 2 (3.2) | 1,101 | 6 (3.8) |
| Cut within 150 years | 1,861 | 135 | 1 (0.8) | 428 | 3 (1.7) |
| One of six from another region | 2,444 | 248 | 1 (1.6) | 697 | 3 (2.5) |
| Stated place 200 km off | 3,158 | 292 | 1 (1.9) | 966 | 1 (3.4) |
| No reference within 700 km | 2,408 | 35 | 0 (0.2) | 593 | 3 (2.2) |
| Search of 150 years | 3,441 | 418 | 1 (2.6) | 1,118 | 7 (4.2) |
| Search of 150 years without the true year | 2,299 | 52 | 0 (0.3) | 543 | 2 (2.1) |
| The same with two timbers | 167 | 0 | 0 (0.0) | 45 | 1 (0.2) |

12,277 of the 12,335 claims are right (99.5 %). 24 of the 58 wrong ones concern series whose archive date is itself wrong. With the corrected dates, they are right.

## A second radius

The same years of a tree, measured on one core and on two. `dendro compare-radii` joins the two and compares their ring counts.

| Rings | Samples | Exact year | Wrong (expected) | Within two years | Wrong (expected) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 60, one core | 4,411 | 6.8 % | 2 (1.4) | 3.6 % | 0 (0.7) |
| 60, two cores | 4,411 | 14.6 % | 1 (1.6) | 1.2 % | 0 (0.3) |
| 80, one core | 3,855 | 13.7 % | 1 (2.5) | 8.9 % | 1 (1.3) |
| 80, two cores | 3,855 | 28.0 % | 2 (2.5) | 3.7 % | 0 (0.7) |
| 100, one core | 3,210 | 21.9 % | 1 (3.2) | 12.8 % | 0 (1.5) |
| 100, two cores | 3,210 | 40.0 % | 5 (2.6) | 5.4 % | 0 (0.7) |
| 130, one core | 2,145 | 31.4 % | 0 (2.9) | 17.2 % | 1 (1.2) |
| 130, two cores | 2,145 | 52.2 % | 2 (2.2) | 9.0 % | 0 (0.7) |

## A wrong description

Samples of the external study, with an error in what the user states:

| Statement | Samples | Exact year | Wrong (expected) | Within two years | Wrong (expected) |
| --- | ---: | ---: | ---: | ---: | ---: |
| All correct | 1,634 | 35.1 % | 0 (1.0) | 2.2 % | 0 (0.1) |
| Direction of the rings open | 1,634 | 33.3 % | 0 (1.0) | 2.0 % | 0 (0.1) |
| Place open | 1,634 | 28.8 % | 0 (0.9) | 1.8 % | 0 (0.1) |
| Place 200 km off | 1,634 | 28.9 % | 0 (1.0) | 2.4 % | 0 (0.2) |
| Only conifer, ring-porous or diffuse-porous | 1,634 | 32.0 % | 0 (0.9) | 2.4 % | 0 (0.1) |
| Wood open | 1,634 | 30.4 % | 0 (0.8) | 2.1 % | 0 (0.1) |
| Another species of the same group | 1,634 | 15.2 % | 1 (0.5) | 2.0 % | 0 (0.1) |
| Species of another group | 1,634 | 5.0 % | 5 (0.2) | 1.5 % | 0 (0.1) |
| Absent rings overlooked, count stated as verified | 1,634 | 33.1 % | 5 (1.0) | 3.2 % | 0 (0.2) |
| Search of 150 years | 1,634 | 40.8 % | 0 (1.3) | 3.2 % | 0 (0.2) |
| Search of 150 years without the true year | 1,634 | 0.0 % | 0 (0.0) | 0.0 % | 0 (0.0) |
| Wrong direction | 1,634 | 0.0 % | 0 (0.0) | 0.1 % | 1 (0.0) |
| One of the last ten rings missed | 1,634 | 12.2 % | 199 (0.9) | 14.0 % | 1 (0.9) |
| One of the last ten rings counted twice | 1,634 | 9.5 % | 153 (0.8) | 14.8 % | 0 (0.9) |

**Nobody can see a counting error near the bark in the result.** In the last two rows, one of the last ten rings was missed or counted twice. Then 352 of 354 exact years were wrong, nearly always by one year. Of 469 claims within two years, one was wrong. The stated probability holds only if such errors are as rare as the [ring count](../../network-engine.md#the-ring-count-decides-the-exact-year) says.

## Wood from elsewhere

1,616 samples from 168 sites in other parts of the world were dated as wood from Walpole, New Hampshire, each with 11 different descriptions. One of them got a wrong date in at least one attempt.

## Compared with the classic engine

Both engines dated the [1,634 samples of the external study](../external-v2/README.md):

| Engine | References | Best year is right | Exact year claimed | Wrong | Within two years claimed | Wrong |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Classic | 151 sites | 51.3 % | 102 (6.2 %) | 0 | – | – |
| Network | 144 sites | 60.4 % | 447 (27.4 %) | 0 | 21 (1.3 %) | 0 |
| Network | 411 sites | 64.2 % | 544 (33.3 %) | 0 | 32 (2.0 %) | 0 |

The second row uses only references that the classic engine also has.

## What these tests cannot show

- **Your ring count.** The counting errors here are simulated. How often a person misses a ring on your wood is unknown.
- **Your timber.** Archive samples were chosen and measured by professionals, and most come from living trees. Expect fewer dates from house timbers.
- **The archive itself.** A sample whose archive date is wrong counts against the engine, or for it. [The errors found](../../archive-errors.md) are listed.
- **99 % for each site.** Samples of one site share their references. A wrong claim for one of them makes others more likely.

## Files

Each CSV file holds one row for each sample and test.

- [`pieces.csv`](pieces.csv): pieces of 50 to 150 rings from every open site
- [`external.csv`](external.csv): the 1,634 whole samples of the external study
- [`historic.csv`](historic.csv): old wood and old buildings
- [`buildings.csv`](buildings.csv): simulated buildings
- [`building-pairs.csv`](building-pairs.csv): the years between two timbers of these buildings
- [`radii.csv`](radii.csv): one core and two cores of the same tree
- [`distance.csv`](distance.csv): New England pieces with nearby references left out
- [`stress.csv`](stress.csv): wrong descriptions and wrong counts
- [`elsewhere.csv`](elsewhere.csv): wood from other parts of the world
- [`classic.csv`](classic.csv): both engines on the same samples
- [`sealed.csv`](sealed.csv): the blind test, samples
- [`sealed-buildings.csv`](sealed-buildings.csv): the blind test, buildings
- [`sealed-dates.csv`](sealed-dates.csv): the blind test, check of the archive dates
- [`sealed-sites.csv`](sealed-sites.csv): the blind test, sites
- [`sealed-notes.csv`](sealed-notes.csv): the blind test, what was left out
- [`results.json`](results.json): all summaries

[The page of the reference network](../../../data/network/README.md#tests) gives the commands. `plot_network_results.py` draws the figures.
