# Files of the ring detection study

**25 December 2026 | Dendro 0.4**

[Ring detection on real wood](../../imaging-validation.md) gives the results, the rules and the limits. This folder holds the files behind it.

| File | Content |
| --- | --- |
| `heldout-*.json`, `external-*.json`, `dev-*.json` | Scores by source, wood and species, with 95 % intervals, calibration and the effect of a review |
| `*-images.csv` | Scores for each image and resolution |
| `whole-cores-*.csv` | 14 spruce cores with dated ring widths, three lines on each |
| `counted-cores-*.csv` | 11 cores with a dated number of rings, three lines on each |
| `oblique-*.json` | Ring widths on paths at 25° to 45° to the radius, raw and corrected |
| `large-scan.json` | Time and memory on 20,000 x 8,000 pixels |
| `sources.json` | Image sources with licence, size and checksums |
| `split.csv` | The split of the trees into development, held-out and external |
| `core-radii.csv` | Where each core piece runs from bark to pith, in pixels of the stored image |

In the file names, `baseline` is the released detector, `classical` is the best method without a network, and `current` is the new detector. `dpi` is `stored` for the full resolution of the image.

[validate_imaging.py](../../../scripts/validate_imaging.py) wrote the scores, and [benchmark_imaging.py](../../../scripts/benchmark_imaging.py) measured time and memory. `split.csv` was fixed before any tuning. The study is closed: a run with other images, rules or a changed detector belongs in a new folder.
