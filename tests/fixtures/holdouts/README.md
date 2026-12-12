# Offline regression measurements

These CSVs preserve RWL widths in the source's native integer scale. The `width` field is a relative measurement used for log conditioning. It should never be interpreted as a physical millimeter measurement. The original NH001 and BP7S examples outside this directory also use native numbers, despite the historical CSV header.

The [holdout manifest](../holdouts_v1.json) identifies the source sites, species and expected years. Filenames of the six new full-length measurements contain the state, source stem and series ID. Source files come from the [NOAA ITRDB measurement archive](https://www.ncei.noaa.gov/pub/data/paleo/treering/measurements/northamerica/usa/). Their SHA-256 hashes appear in the [reference snapshot](../../../data/reference/.dendro-reference-manifest.json). BP7S is also represented by a shuffled negative control using seed 421.

The three challenge files preserve 50, 100 and 50 terminal widths respectively from MA002 series 037021, NY049 series EHP08BA1 and NY050 series SAG11B. These are development regressions for the [unrestricted recommendation check](../../../docs/species-validation.md). Withhold the source family for every case. No file here is a scanner image.
