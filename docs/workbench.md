# The workbench

`dendro workbench` opens a page in your browser for the complete job: open a scan, set its scale, draw a measuring path, find and correct the rings, date the sample and print a report. It runs on your computer only and works without the internet.

## Start

```sh
dendro workbench                 # the project in this folder, or ./dendro-project
dendro workbench walpole-house   # another project folder
```

The program creates the folder when it does not exist. The browser opens by itself. If it does not, open the address that the terminal prints. This address holds a key for the present run, so copy all of it.

To stop, press Ctrl+C in the terminal or use **Stop the workbench** at the end of the project page. A calculation that still runs then ends without a result.

| Option | Meaning |
| --- | --- |
| `--port N` | Use exactly this port. Without it, the program takes 8733 or any free port. |
| `--no-browser` | Print the address and open no browser. |
| `--bank FILE` | Use this file with reference sites. The default is the reference bank that comes with the program. |

Without a reference bank you can measure but not date. The pages then say so.

## The project folder

One folder holds everything. Copy it to make a backup.

| Place | Contents |
| --- | --- |
| `project.json` | Name, place, possible years and the list of scans |
| `building-date.json` | The last result for all timbers together |
| `scans/` | Copies of the scans that you added to the page |
| `sessions/` | One file with all measurements for each sample, and its last dating result |
| `sessions/history/` | Earlier versions of each sample |
| `sessions/removed/`, `scans/removed/` | Samples and scans that you took out of the project |
| `measurements/` | Ring widths and sessions that you exported |
| `reports/` | Reports |

The program never changes a scan. To keep a large scan where it is, choose **Use a scan without a copy**. The project then stores its location and its SHA-256 fingerprint. If you move the file later, the page asks for the new location and accepts only the same file.

Set the place and the possible years under **Project settings**. New projects start with Walpole, New Hampshire, and the years 1600 to 1900.

## From scan to report

Each sample has seven steps. You can go back to a step at any time.

1. **Scale.** The page shows the DPI value of the scan file. Confirm it, enter another one, or click on two points with a known distance. A warning appears when your value and the file disagree by more than 1%, and when the scan has less than 600 DPI. If the file says 72 or 96 DPI and you measured two points, there is no warning, because many programs write these numbers when they do not know the real one. A file with different values across and down starts without a scale.
2. **Path.** Click at the pith, which is the center of the tree, then at the bark. More clicks on the way make a path with bends. Press Enter to finish, then confirm the two ends. You can drag points, add points between them and delete them. A path must not cross the center, because its rings would then count twice. If the wood has rings on both sides of the center, draw one path to each side. Draw a second path, because two paths with the same ring count are the best protection against a missed ring. Let it end far from the first one, at least 20 mm.
3. **Rings.** **Find the rings** places a mark at the outer edge of each ring and says how many wrong or missed marks to expect. Then [check the marks](#check-the-marks). If the rings look as if the two ends of the path are swapped, the program asks you to look at them again.
4. **Outer edge.** Record what is at the bark end, whether the last ring is complete, and whether rings lie outside the last mark. These answers decide what the date means. If the path goes on after the last mark, the page asks you to look at that piece. Wood there is a ring that still needs a mark. Bark is not a ring. Until you decide, the page names no cutting date.
5. **Compare.** With two or more paths, this step shows their ring widths on one chart and says whether they have the same ring count. If not, it names the rings where one path has a ring more, or the path that ends earlier.
6. **Date.** Choose the kind of wood if you know it: a species, a group such as oak, or only softwood or hardwood. The program compares the widths with all reference sites together. It dates the average of all paths that fit together, because random differences cancel out in the average. The verdict comes first, then the evidence.
7. **Report.** Creates one HTML file that you can print, and files for other programs.

### Check the marks

A count that nobody checked is rarely right. The step **Rings** leads you through three checks:

1. **Go to the first place** takes you to the marks that the program is not sure about, to places where it may have missed an edge, and to rings of unusual width.
2. **Show the first part** starts a walk along the whole strip, about 20 rings at a time. The program can miss a ring without a sign. Confirm at the end that you checked every ring.
3. **Show the last 15 rings** shows the rings at the bark side in high zoom. Check them one by one and confirm it. An error there moves the year of the last ring, and the comparison with the references cannot show it.

Look from the pith side to the bark side. A ring ends where dark wood suddenly turns light. In oak, ash and chestnut, it ends where a row of large pores begins. A dark line that fades on both sides is not a ring edge.

A path is reviewed only after both confirmations. A new search or another line takes them back.

If very many marks are doubtful, the page advises to mark the rings by hand and offers **Remove all marks**. If the doubtful marks lie only near the pith, it advises to let the path start after them.

### Correct the marks

The strip shows the path laid out straight. The thin line in the middle is the path itself. If rings run at a slant, a mark must meet the ring edge on this line. Drag a mark to move it. Double-click on a ring edge to add one. Click on the strip once, then use the keyboard:

| Key | Action |
| --- | --- |
| Left, Right | Go to the previous or the next mark |
| Shift + Left, Right | Move the mark by one pixel, with Option or Alt by ten |
| N, Shift + N | Go to the next or the previous place to check |
| Enter | This mark looks right, go to the next place |
| P, Shift + P | Show the next or the previous part of the walk along the strip |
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
- The bars below the wood show the ring widths. The line below them shows the brightness of the wood along the path. It falls in dark wood and jumps up at a ring edge.

Brightness and contrast change only the picture. The measurement uses the original pixel values.

## What a date means

| Label | Meaning |
| --- | --- |
| Dated | The exact year of the last dated ring is at least 99% certain. |
| Dated to within two years | The year is at least 99% certain within two years. A ring near the bark may be missed or false. Check the listed rings or measure a second path. |
| Not confirmed | One position is more likely than all others together, but it can be wrong. Do not use it as a date. |
| No date | No year is reliable, so the page names none. |

[How the engine dates a sample](network-engine.md) explains the method and its limits.

The date belongs to the last ring on the sample. It is a cutting date only when you confirmed the bark edge. In every other case the page and the report say "not cut before". A waney edge, the rounded outer surface without bark, gives a "not cut before" date that is probably close to the cutting year.

Three kinds of rings outside the last dated one count for the cutting year: rings that you counted without measuring them, rings in a gap with a known number, and a last ring that is not complete. If two paths disagree whether the last ring is complete, the page says so and gives the wider statement.

**The exact year needs a safe ring count.** The page fills in how well the count is known. You can change the answer.

| Ring count | When |
| --- | --- |
| Confirmed on two paths | All used paths are reviewed and have the same count. Two of them reach the last ring, and there they are at least 20 mm apart. |
| Reviewed once | All used paths are reviewed. |
| Automatic, not reviewed | The review of a path is not finished. The program then allows for 2 to 42 errors in 100 rings and almost never gives an exact year. |

The distance matters because a ring can fail to grow on one side of a trunk. Two paths on that side then give the same wrong count. If the paths are on two cores from different sides of the tree, choose "Confirmed on two paths" yourself.

If a ring is probably missing or counted twice, the page names the place. Click on it to see these rings on the strip. If a year outside your possible years fits better, the page says so and offers to search there.

The table in the report and the exported files give each ring a calendar year only when the label is "Dated" and no ring count is in doubt. In every other case they give ring numbers.

## All timbers of a building

**Date all timbers together** on the project page compares the timbers with the references and with each other. A timber without a date of its own can get one this way. The table shows the result together, the result alone and the timbers that support it.

- Relative dates, for example "Plate ends 2 years after Sill", also hold when no calendar year is known.
- Two timbers can come from one tree. If their rings match that closely, the program dates their average, and the page says so. They count as one witness, because their agreement says nothing about the year.
- A timber with fewer than 20 measured rings gets no date. It does not disturb the others.
- The result also becomes the date of each sample. If you date a sample alone later, that result replaces it, and the table says so.

Eight timbers with 82 to 220 rings took about 15 seconds in a test, and 20 timbers took about two minutes. You can keep working during that time.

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
| `measurements/<sample>-average.csv` | The average of all paths that fit together. This is the series that the program dates. |
| `measurements/<sample>.rwl` | Tucson file with calendar years, only for a reliable date |
| `measurements/<sample>-ring-numbers.rwl` | Tucson file of an undated sample. Ring 1 has the year 1. |
| `measurements/<sample>.session.json` | All measurements and settings |

These files do not change when you correct the sample later. Create them again after a correction. New files replace the old ones, and a Tucson file or an average that no longer applies is removed.

The Tucson format has no sign for a ring without a width. A series with a gap is therefore written as two series with the correct years. A series name has eight characters in this format. The first five stand for the sample, such as NOBE1 for "north-beam-1", and the others for the path. Look at the names before you join the files of several samples.

## Limits

- **Ring detection** was not tested on flatbed scans or building timber, and not on hemlock, red spruce or white pine. The [imaging validation](imaging-validation.md) lists the errors on other wood. All scans in the tests of the workbench are synthetic. In a trial by hand with eight images of real wood, five had enough rings for a date. The program gave none, which is right, because these trees did not grow in the Northeast. For a photo of a hardwood disc it advised to mark the rings by hand.
- **Compare** can confirm a ring count but not prove it. This table shows what it said about 1,166 pairs of cores from 98 archive sites. Each pair comes from one tree and has 80 shared rings. For the lower rows, one ring edge was removed on one core. Pairs of paths on one section were not measured.

  | Ring count | Same count | Not certain | Counts or ends differ | No match |
  | --- | ---: | ---: | ---: | ---: |
  | Right | 68% | 14% | 7% | 11% |
  | One edge missed, 30 rings from the bark | 0.1% | 3% | 72% | 25% |
  | One edge missed, 10 rings from the bark | 0% | 17% | 57% | 26% |
  | One edge missed, 2 rings from the bark | 0% | 27% | 51% | 22% |

  When it names a range of rings, the range is about 10 rings long. It held the missed edge in 91% of these pairs at 30 rings from the bark, in 82% at 10 rings and in 47% at 2 rings.
- **A ring that is absent on every path** leaves no trace in the comparison. The limit of 20 mm between two paths is a judgment, because the archive does not record how far such places extend around a trunk.
- **A gap with an unknown number of rings** splits a path into two series. The program dates the longest series and does not use the other side of the gap.
- **Large scans need memory.** A scan of 20,000 × 8,000 pixels with 16-bit color used 3.0 GB while it opened and 4.0 GB while the rings were found. On an M1 Max, opening took 5 seconds and finding the rings 4 to 5 seconds.
- **Browsers.** The pages were tested in Chromium and WebKit, the engines of Chrome and Safari. The printed report was tested in Chromium only.

## For developers

The server uses only the Python standard library. The pages in `src/dendro/workbench/static/` are plain HTML, CSS and JavaScript modules without a build step.

| Module | Task |
| --- | --- |
| `cli.py`, `server.py` | The command, the local server and its interface |
| `project.py` | The project folder, saving, history and recovery |
| `scans.py` | Scans, picture tiles, the straightened strip and ring detection |
| `series.py`, `compare.py`, `meaning.py`, `summary.py` | Ring series, comparison and average of paths, meaning of the outer edge, open points |
| `dating.py`, `results.py`, `jobs.py` | The adapter of the dating engine, the words of a stored result, and the queue of long calculations |
| `charts.py`, `report.py`, `exports.py` | Charts, the report and the other files |
| `../imaging/session.py` | The session format, shared with `dendro measure` |

**The dating engine** is `dendro.dating`. `DatingEngine` in `dating.py` loads the reference bank and the model once for each server and dates one sample (`date`) or a building (`date_together`). `compare.py` matches the paths with `combine_radii`. The engine counts the rings of the average series. The adapter turns each ring number into the number on a path, so the pages and the report never see the other one.

**The ring detector** is `detect_rings` in `ring_detector.py`. Only `find_rings` in `scans.py` calls it. The session keeps its confidence values, the stretches with a possible missed edge, the number of errors that it expects, and its opinion about the direction of the path.

**Access.** The server listens on 127.0.0.1. Each call needs the random key of the run in the header `X-Dendro-Token`. The server also checks the headers `Host`, `Origin` and `Sec-Fetch-Site`, so another web page cannot use it. Files outside the project can be read only after the user entered their location, and only when they are images.

**Session format.** Version 3 holds several paths, gaps, absent rings, the outer edge, the scale with its source, the scan fingerprint and a log. Points and marks run from pith to bark, and positions are pixels along the path. `upgrade_session` in `session.py` reads versions 1 and 2. `dendro measure` still writes version 2.

```sh
MPLBACKEND=Agg uv run --locked --extra dev python -m pytest -q tests/test_session.py tests/test_viewer.py tests/test_workbench_*.py
```

The tests make a synthetic scan from a real ring series and follow it from the scan to the report. To make such a scan for your own trials:

```sh
uv run --locked --extra dev python -m tests.workbench_scan timber.tif --dpi 1200 --last-year 1787
```
