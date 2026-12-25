# The workbench

`dendro workbench` opens a page in your browser for the complete job: open a scan, set its scale, draw a measuring path, find and correct the rings, date the sample and print a report. It runs on your computer only and works without the internet.

## Start

```sh
dendro workbench                 # the project in this folder, or ./dendro-project
dendro workbench walpole-house   # another project folder
```

The program creates the folder when it does not exist. The browser opens by itself. If it does not, open the address that the terminal prints. This address holds a key for the present run, so copy all of it.

To stop, press Ctrl+C in the terminal or use **Stop the workbench** at the end of the project page.

| Option | Meaning |
| --- | --- |
| `--port N` | Use exactly this port. Without it, the program takes 8733 or any free port. |
| `--no-browser` | Print the address and open no browser. |
| `--reference DIR` | Folder with the reference chronologies. The default is `data/reference` in the folder where you start the command. |

## The project folder

One folder holds everything. Copy it to make a backup.

| Place | Contents |
| --- | --- |
| `project.json` | Name, place, possible years and the list of scans |
| `scans/` | Copies of the scans that you added to the page |
| `sessions/` | One file with all measurements for each sample, and its last dating result |
| `sessions/history/` | Earlier versions of each sample |
| `sessions/removed/` | Samples that you took out of the project |
| `measurements/` | Ring widths and sessions that you exported |
| `reports/` | Reports |

The program never changes a scan. To keep a large scan where it is, choose **Use a scan without a copy**. The project then stores its location and its SHA-256 fingerprint. If you move the file later, the page asks for the new location and accepts only the same file.

Set the place and the possible years under **Project settings**. New projects start with Walpole, New Hampshire, and the years 1600 to 1900.

## From scan to report

Each sample has seven steps. You can go back to a step at any time.

1. **Scale.** The page shows the DPI value of the scan file. Confirm it, enter another one, or click on two points with a known distance. A warning appears when your value and the file disagree by more than 1%.
2. **Path.** Click at the pith, which is the center of the tree, then at the bark. More clicks on the way make a path with bends. Press Enter to finish. You can drag points, add points between them and delete them. Draw a second path, because two paths with the same ring count are the best protection against a missed ring.
3. **Rings.** **Find the rings** places a mark at the outer edge of each ring. The program misses some rings and sets some false marks, so go along the whole strip. **Go to the first place** takes you to the marks that the program is not sure about, to places where it may have missed an edge, and to rings of unusual width.
4. **Outer edge.** Record what is at the bark end, whether the last ring is complete, and whether rings lie outside the last mark. These answers decide what the date means.
5. **Compare.** With two or more paths, this step shows their ring widths on one chart. It names the stretch of rings where one path has a ring more than the other.
6. **Date.** The program compares the widths with the reference chronologies. The verdict comes first, then the evidence.
7. **Report.** Creates one HTML file that you can print, and files for other programs.

### Correct the marks

The strip shows the path laid out straight. Drag a mark to move it. Double-click on a ring edge to add one. Click on the strip once, then use the keyboard:

| Key | Action |
| --- | --- |
| Left, Right | Go to the previous or the next mark |
| Shift + Left, Right | Move the mark by one pixel, with Option or Alt by ten |
| N, Shift + N | Go to the next or the previous place to check |
| Enter | This mark looks right, go to the next place |
| B, Delete | Add or delete a mark |
| U | Note that you are not sure about this mark |
| A, Shift + A | One absent ring more or less |
| G | Mark a gap |
| S | Sapwood starts at this mark |
| Home, End | Go to the first or the last mark |
| +, −, 0 | Zoom in, zoom out, show the whole path |
| Ctrl or Cmd + Z | Undo, with Shift do it again |

Press **?** for the complete list and for an explanation of the technical words.

- A **gap** is a crack or a damaged zone. Its rings have no width. If you know how many rings it touches, enter the number and the count continues. If you do not, the two sides become separate series.
- An **absent ring** did not grow at this place of the trunk, although it grew elsewhere. It counts as one year with the width 0.
- The dots above the strip mark every 10th ring (one dot), 50th ring (two dots) and 100th ring (three dots).

Brightness and contrast change only the picture. The measurement uses the original pixel values.

## What a date means

| Label | Meaning |
| --- | --- |
| Dated | The year of the last dated ring is reliable. |
| Dated to within two years | The position is certain, but a ring near the bark may be missed or false. Check the listed rings or measure a second path. |
| Not confirmed | One year fits best, but it can be wrong. Do not use it as a date. |
| No date | No year is reliable. |

The date belongs to the last ring on the sample. It is a cutting date only when you confirmed the bark edge. In every other case the page and the report say "not cut before". A waney edge, the rounded outer surface without bark, gives a "not cut before" date that is probably close to the cutting year.

The table in the report and the exported files give each ring a calendar year only when the label is "Dated". In every other case they give ring numbers.

The present engine gives no probabilities and never returns "Dated to within two years". **Date all timbers together** waits for the new engine.

## Saving and recovery

- Each change is saved at once. The top of the page shows the state.
- The program writes a new file, flushes it to the disk and then replaces the old one. A crash leaves the last complete version.
- If the program does not answer, the browser keeps your changes and sends them when it runs again. This also works when you closed the page in between, if the next run uses the same port.
- **Earlier versions** holds the newest 40 versions, then one for each ten minutes of the last day, then one for each day.
- If the same sample is open in two windows, both show a warning. A save never overwrites a newer version from the other window. The page asks you which one to keep.
- A session belongs to one scan, identified by its SHA-256 fingerprint. If the file changes, the marks are not shown on it. Sessions from the old viewer have no fingerprint. They open as "not verified" until you confirm that the marks match.

## Files for other programs

| File | Contents |
| --- | --- |
| `reports/<sample>.html` | The report with scan, path, measurements, date, evidence, warnings and settings |
| `measurements/<sample>-<path>.csv` | One row for each ring, oldest first. `dendro date` reads this file. |
| `measurements/<sample>.rwl` | Tucson file with calendar years, only for a reliable date |
| `measurements/<sample>-ring-numbers.rwl` | Tucson file of an undated sample. Ring 1 has the year 1. |
| `measurements/<sample>.session.json` | All measurements and settings |

These files do not change when you correct the sample later. Create them again after a correction.

The Tucson format has no sign for a ring without a width. A series with a gap is therefore written as two series with the correct years.

## Limits

- Large scans need memory. A scan of 20,000 × 8,000 pixels with 16-bit color used 3.0 GB while it opened and 4.0 GB while the rings were found. On an M1 Max, opening took 5.8 seconds and finding the rings 4.8 seconds.
- **Compare** finds most errors, but its place is only a range. In a test with 90 pairs of cores, two merged rings were noticed in at least 97% of the pairs. The named range was 11 to 18 rings long on average. It held the right place in 91% of the pairs when the error was 45 rings from the bark, in 56% at 15 rings and in 10% at 3 rings. Look at the last 15 rings with special care.
- In the same test, **Compare** reported a difference in 8% of the correct pairs.
- The pages were tested in Chromium and WebKit, the engines of Chrome and Safari.

## For developers

The server uses only the Python standard library. The pages in `src/dendro/workbench/static/` are plain HTML, CSS and JavaScript modules without a build step.

| Module | Task |
| --- | --- |
| `cli.py`, `server.py` | The command, the local server and its interface |
| `project.py` | The project folder, saving, history and recovery |
| `scans.py` | Scans, picture tiles, the straightened strip and ring detection |
| `series.py`, `compare.py`, `meaning.py`, `summary.py` | Ring series, comparison of paths, meaning of the outer edge, open points |
| `contract.py`, `dating.py`, `species.py` | The shape of a dating result, the adapter that fills it, and the names of species |
| `charts.py`, `report.py`, `exports.py` | Charts, the report and the other files |
| `../imaging/session.py` | The session format, shared with `dendro measure` |

**Replace the dating engine** in `dating.py`. The functions `date_sample` and `date_building` return the shape that `contract.py` describes. `describe_references` returns the number of references, their years and their species. Nothing else knows which engine runs.

**The ring detector** is `detect_rings` in `ring_detector.py`. Only `find_rings` in `scans.py` calls it. If its result has a `review_list`, the page takes the doubtful marks and the stretches with a possible missed edge from there. Without it, a mark with a confidence below 0.5 is doubtful.

**Access.** The server listens on 127.0.0.1. Each call needs the random key of the run in the header `X-Dendro-Token`. The server also checks the headers `Host`, `Origin` and `Sec-Fetch-Site`, so another web page cannot use it. Files outside the project can be read only after the user entered their location, and only when they are images.

**Session format.** Version 3 holds several paths, gaps, absent rings, the outer edge, the scale with its source, the scan fingerprint and a log. Points and marks run from pith to bark, and positions are pixels along the path. `upgrade_session` in `session.py` reads versions 1 and 2. `dendro measure` still writes version 2.

```sh
MPLBACKEND=Agg uv run --locked --extra dev python -m pytest -q tests/test_session.py tests/test_viewer.py tests/test_workbench_*.py
```

The tests make a synthetic scan from a real ring series and follow it from the scan to the report. To make such a scan for your own trials:

```sh
uv run --locked --extra dev python -m tests.workbench_scan timber.tif --dpi 1200 --last-year 1787
```
