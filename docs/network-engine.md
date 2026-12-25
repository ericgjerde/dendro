# How the network engine dates a sample

`dendro date` and `dendro date-building` compare a sample with several hundred dated sites at once. The result is a probability for every possible year. A date is reported only if its probability is at least 99 %.

The [validation results](validation/network-1/README.md) show how often that claim holds. The [reference network](../data/network/README.md) page lists the sources of the references.

## What a result means

| Status | Claim | What to do |
| --- | --- | --- |
| ● `recommended` | The outermost measured ring grew in this exact year, with a probability of at least 99 %. | Count the last ten rings once more on the wood, unless two radii already agree. |
| ◐ `placed` | The year is right within two years, with a probability of at least 99 %. A ring may be missing or counted twice. | Check the listed rings or measure a second radius. |
| ○ `candidate` | One position is more likely than all others together. That is not a date. | Add a second radius, more timbers or a longer sample. |
| – `undated` | The rings do not match the references well enough. | The same, or accept that this timber cannot be dated. |

The year is always that of the **outermost measured ring**. It is the cutting year only if the bark edge is present. A building can be younger than its timber, and timber can be reused.

## How it works

**1. Signal.** Ring widths become a year-to-year signal in five steps: logarithm, removal of the growth trend with a 32-year spline, removal of persistence with an AR(1) model, equal variance along the series, and compression of extreme values. References and samples pass through the same code ([`series.py`](../src/dendro/dating/series.py)).

**2. Expected signal.** Sites share more of their signal when they are close to each other and have related species. The covariance between two sites is `B[species, species] × exp(−(distance / 700 km)^0.8)`. `B` comes from the references themselves. Kriging then predicts, for each year, the signal at the place and species of the sample. It also gives the share of the variance that it can explain. Years with many close references count more than years with few distant ones ([`model.py`](../src/dendro/dating/model.py)).

**3. Alignment.** A person or a detector can miss a ring or count one twice. Each ring before that error then has the wrong year. A hidden Markov model sums over all such errors, for each possible year of the last ring. Missing rings are more likely in years with poor growth, and they come in runs. Both rates come from 2.3 million archive rings ([`alignment.py`](../src/dendro/dating/alignment.py)).

**4. Probability.** Before the comparison, the chance that the sample cannot be dated at all is set to 50 %. The other half is spread evenly over the searched years, and 2 % of it covers years outside the search. Without limits from you, the search runs from 1400 to today. Bayes' rule combines this with the evidence. If the rings fit a year outside your search much better, the result says so ([`single.py`](../src/dendro/dating/single.py)).

**5. Several timbers.** Timbers of one building usually grew near each other. A dated timber therefore sharpens the expected signal for the next one. The engine tries many placements of the whole building, and the probability of a year counts all the likely ones. Each timber can stay undated, so a board from another region does not disturb the rest ([`building.py`](../src/dendro/dating/building.py)).

Timbers that match each other share their date, right or wrong. Two rules keep such a group from supporting itself:

- **A group moves as a whole.** The engine first compares all timbers with each other, without references. It then moves every matching group through all years, and it weighs the best year against the chance that the group follows no reference at all. A group without a clear year gets relative dates only.
- **One tree is one witness.** Two boards of one log agree better than two trees do, and that says nothing about their year. For each tree, the engine uses only the timber that fits the references best, or its average with timbers that have the same ring count. The other timbers of the tree get their year from it. The result names them.

**6. Relative dates.** The years between the last rings of two timbers come from the direct comparison of both, or from their calendar dates if these are more certain. The limits are the same: an exact relative date needs a probability of 99 %, and so does one within two years.

## The ring count decides the exact year

The engine can place a sample and still not know whether you counted each ring once. `--ring-count` states how far the count can be trusted.

| Value | Use it when | Errors that the engine expects |
| --- | --- | --- |
| `verified` | two radii give the same count, or an expert has crossdated them | in 5 of 100 samples, then 6 in 1,000 rings |
| `reviewed` | one person counted one radius carefully (default) | in 30 of 100 samples, then 1 in 100 rings |
| `automatic` | nobody checked the detector's boundaries | in every sample, 2 to 42 in 100 rings, as [measured](imaging-validation.md) |

An `automatic` count almost never gives an exact year. Check the marks first.

A wrong count in the inner rings leaves a trace, because the rings before the error no longer fit. A wrong count in the last ten rings leaves almost none. The date then moves by a year without a warning.

A careful count is not always enough, because a tree does not form a ring everywhere in every year. In the tests with carefully counted samples, all 6 wrong exact years came from one ring that was absent on the core, 5 to 27 rings before the end.

**So an exact year is only as good as the count of the last ten rings.** The 99 % allow for errors as rare as the table says. If one of these rings is in fact missing or counted twice, nearly every `recommended` year is wrong by one. Only a second look at the wood or a second radius can find such an error. `dendro compare-radii` compares two radii and shows where they differ. Both radii can lack the same ring, but that is rare.

### Rings without a width

- **0** marks a ring that is known to be absent on this radius. The engine reads it as a very narrow ring. A 0 at either end of a series is left out, because nobody can see an absent ring there.
- **An empty value** marks a ring that is there but was not measured. It counts as a ring. If such rings stand at the bark end, the result names the last measured ring and its year, because no reference can check the count after it.

## Limits

- **Region.** The references cover the northeastern US and eastern Canada from 1300 on. Wood from elsewhere should get no date. In a test, 1 of 1,616 samples from other parts of the world got a wrong date, although each was tried with 11 descriptions.
- **Species.** Tuliptree, black, white and bur oak and hemlock work best: 4 to 5 of 10 test samples with 50 to 150 rings got a date alone. Chestnut oak, post oak, red oak, red cedar and shagbark hickory reached 2 of 10, and red spruce, white pine and pitch pine 1 of 10. Sugar maple, white and black spruce, red pine, white cedar, beech, black ash and balsam fir seldom or never got a date alone ([all kinds of wood](validation/network-1/README.md#the-kind-of-wood)).
- **Length.** Of 100 samples with 50 to 64 rings, about 6 got a date alone. With 80 to 99 rings it was 24, with 100 to 129 rings 35, and with 130 to 150 rings 44. More timbers from the same building help more than anything else.
- **Description.** A wrong place or a wrong species of the same kind of wood costs evidence but seldom gives a wrong date. If you do not know them, leave them out.
- **The archive.** A date can only be as good as the dates of the references. Every site was compared with the others, and [the errors found](archive-errors.md) were corrected or left out.

## Settings

| Setting | Value | Why |
| --- | --- | --- |
| Spline | 32 years, 50 % variance | the usual choice for crossdating |
| Distance function | 700 km, power 0.8 | fitted to the references; 400 or 900 km change the share of right years by less than one percentage point |
| References per year | the 60 most informative; 150 for one sample whose species or place is open | 40 or 120 instead of 60 give the same results |
| How closely a tree follows its site | average over correlations from 0.30 to 0.84 | the spread among the archive trees |
| Rings that follow a local disturbance | 10 % | gives the most honest probabilities among 2, 5 and 10 % |
| Years between the fellings of one building | 45 % within 25 years, 35 % within 75 years, 20 % any time | assumption |
| Chance that a sample cannot be dated | 50 % | assumption |
| Chance that timbers which match each other do not follow the references | 50 % | assumption |
| Chance that two timbers come from one tree | 15 % before the comparison | assumption |
| How well two timbers match | two levels of correlation: two trees of a site, two cores of a tree | the spread among 24,600 and 770 archive pairs |

These values were chosen with open sites. [The blind test](validation/network-1/README.md#the-blind-test) used other sites and a frozen engine.

## The classic engine

`dendro date-classic` keeps the earlier method: it compares the sample with one site chronology at a time and reports the best correlation. The earlier documents in this directory describe it. Use it to repeat those results or to compare two independent methods.
