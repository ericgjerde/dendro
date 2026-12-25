# Rules of the blind test

The network engine was developed with open data, so its results on those data can be too good. This test uses sites that nobody had looked at. The rules were written before any of their files was opened. `scripts/blind_test.py` applies them. This file and [`sealed.json`](sealed.json) do not change once `protocol.json` exists.

## What the test can show

It can reveal an error rate of a few percent. It covers what the sealed files hold: mostly living trees, mostly from eastern Canada and the Midwest, measured by professionals. By the catalog, only one of the 73 ring-width files comes from New England.

It cannot show:

- 99 % per site or per family of sites. That would take 299 families without a single error; there are 36.
- how well the engine dates old buildings in New England. The studies on open data cover that.
- how often a user miscounts rings. The versions `miscounted` and `automatic` only show what counting errors do.

## Sealed sites

On 24 December 2026 a search of the NOAA archive found sites that this project did not hold yet. Sites closer than 15 km, or with the same name within 100 km, form a family. A family is sealed if the SHA-256 of `dendro-blind-2026-12:` plus its site codes, in lower case, sorted and joined with `|`, is divisible by 4. The choice used names and places only. It gave 36 families with 115 files, which were stored and hashed, but not opened. `sealed_families()` repeats the choice.

## References

The bank for the test holds no sealed site and no site of the external study. For each sample, references with the same name, within 15 km or with some of the same trees are left out too.

## Which files and series count

The rules of the bank build apply. Left out are files with another channel than total ring width, files that the reader cannot read, series with fewer than 20 rings or with years outside 900 to 2025, series that repeat 30 rings of an open, external or earlier sealed series, and sites with fewer than 3 usable series. Nothing else is removed. The report names everything that was left out.

## Samples

1. Every series is cut into pieces of 50 to 150 rings, from the bark inwards, with random lengths. No ring is used twice. A rest of fewer than 50 rings is dropped.
2. Every piece is dated in four versions. The species and the place are given, the direction of measurement is not.

   | Version | Rings | Stated ring count |
   | --- | --- | --- |
   | `archive` | absent rings stand in their places | verified |
   | `counted` | absent rings are removed, as if nobody had noticed them | reviewed |
   | `miscounted` | the same, plus counting errors as often as the engine assumes for `reviewed`: in 3 of 10 pieces, 1 ring in 100 | reviewed |
   | `automatic` | the same, plus errors as the engine assumes for `automatic` | automatic |

3. Every piece is also dated back to front with the wrong direction stated. This is a control. Every claim about it is wrong.
4. Every series is dated whole as well, in the first two versions.
5. Each site gives one simulated building if it can: six trees, cut within 30 years, with 50 to 80 rings each, in the versions `archive`, `counted` and `miscounted`. The version `counted` is repeated with a search of 150 years that holds all true years, and with one that misses them by 10 to 50 years. In all other cases the search runs from 1400 to 2026. The report names the sites that give no building, with the reason.

## Claims

`recommended` claims the exact year of the last ring. `placed` claims the year within two years. Each status is counted alone. `candidate` and `undated` claim nothing.

The dates in the archive count as true, also where the engine disagrees.

## Main result

**The main result is the share of right claims about the pieces in the version `counted`.** It comes closest to a sample that a careful person measures. The goal is 99 % for each of the two claims.

The report gives the share, the exact one-sided 95 % bound if every claim is independent, and the same bound for whole families, in which one wrong claim makes a family wrong. It uses one of these sentences for each claim:

| Outcome | Sentence |
| --- | --- |
| The 95 % bound is at least 99 % | Shown: with 95 % confidence, at least 99 % are right. |
| The share is at least 99 %, the bound is not | Met, but not proven: the test is too small to prove 99 %. |
| The share is below 99 % | Missed: less than the goal of 99 %. If the share reaches 99 % with the corrected archive dates, the sentence adds that. |

## Second result, with corrected archive dates

The archive holds wrong dates. Among the open sites, 1 in 100 is wrong as a whole. Before the engine dates any sealed sample, two checks look for such errors:

- **Site.** The references put all trees of the site together at another year with a probability of 99 %, and two halves of the references, split by investigator, both prefer that year.
- **Series or piece.** The other trees of the same site, without any reference, put it at another year with a probability of 99 %.

The second result repeats all counts with these corrected years as the truth. No sample is removed. The report lists every correction.

## Controls

At most 1 % of the controls may get a claim of either kind. The report also gives the share of right claims for the case that half of all samples were controls.

## Other results

These have no goal: the other versions, whole series, buildings, and the main result by species, number of rings, century of the last ring and distance to the nearest reference of the same kind of wood.

## One run

1. `blind_test.py freeze` writes `protocol.json`: the SHA-256 of all code, rules and lists, the fingerprint of the bank, the versions of Python and its packages, and the commit. It works once, and only without uncommitted changes. The file is committed and pushed before the run.
2. `blind_test.py run` stops if anything differs from the protocol. It writes the time, the commit and the hash of the protocol to a tracked log before it opens a sealed file. Each stage is saved at once. After a crash, the run goes on with the missing stages. The log shows that too.
3. A sample that makes the program fail is reported and counts as a sample without a claim.
4. No threshold or setting changes because of the result. After the run is finished, `run` only compares new predictions with the published ones. It ends with an error if they differ.
