# Dendro

Dendro dates old timber from the northeastern United States by its tree rings. You scan a core or a slice, and the program helps you measure the rings. It then compares them with 523 dated sites and names the year of the last ring with a probability. If no year is reliable, it says so.

It was made to date the timbers of a house from the late 1700s in Walpole, New Hampshire.

![The page "All timbers together" of the workbench: eight timbers, the years that their rings cover, and their dates](docs/images/workbench-house.png)

*The page for a whole building. The timbers of this example are drawn, not real.*

## Start

You need macOS or Linux and [uv](https://docs.astral.sh/uv/). After the installation, everything runs on your computer and works without the internet.

```sh
git clone https://github.com/ericgjerde/dendro.git
cd dendro
uv sync --locked
uv run dendro workbench data/samples/my-house
```

The workbench opens in your browser. It leads from the scan to a printed report ([guide](docs/workbench.md)). Git ignores `data/samples/`, so your scans stay private. If you have ring widths already, use the command line:

```sh
uv run dendro date beam.csv --species hemlock --location 43.08,-72.43
uv run dendro date-building *.csv --species hemlock --location 43.08,-72.43
```

## What to do for a good date

1. **Take 10 to 20 timbers** with a bark edge and at least 80 rings. Hemlock works best, then red spruce and oak.
2. **Sand and scan them** at 1,200 DPI.
3. **Check every ring mark**, and look at the last 15 rings twice.
4. **Measure a second radius** of each timber.
5. **Date all timbers together.**

[Dating a house from its timbers](docs/dating-a-house.md) explains each step.

## What a result means

| Result | Meaning |
| --- | --- |
| ● Dated (`recommended`) | The last measured ring grew in this exact year, with a probability of at least 99 %. |
| ◐ Dated to within two years (`placed`) | The position is right with at least 99 %. A ring near the bark may be missing or counted twice. |
| ○ Not confirmed (`candidate`) | One year fits best. This is not a date. |
| – No date (`undated`) | The rings do not match well enough. |

The year is that of the last ring on the sample. It is the cutting year only if the bark edge is there. A house can be younger than its timbers.

## How reliable it is

The program gives a date only if it is at least 99 % sure. In these tests, a date is an exact year or a year within two years:

| Test | Samples | Dates | Right |
| --- | ---: | ---: | ---: |
| [Blind test](docs/validation/network-1/README.md#the-blind-test): sites that nobody had looked at | 3,284 | 524 | 524 (100.0 %) |
| Timbers of 34 old buildings, each building dated as a group | 495 | 387 | 387 (100.0 %) |
| Samples with 50 to 150 rings from open sites | 22,418 | 4,769 | 4,762 (99.9 %) |

**Two mistakes can lead to a wrong date, and the program cannot see them:**

- **A wrong ring count near the bark.** If one of the last ten rings is missed or counted twice, the year is wrong by one.
- **A wrong kind of wood.** 5 of 106 dates were wrong when a conifer was called an oak or the reverse. If you do not know the wood, leave it open.

Expect many samples without a date. Alone, 21 of 100 samples with 50 to 150 rings got one. The timbers of a building do better together: 78 of 100 were dated. [All results](docs/validation/network-1/README.md)

## What it cannot do

- It dates wood from the northeastern quarter of the US and from eastern Canada only. The references reach west to Wisconsin and south to northern Tennessee and North Carolina.
- New England pine, maple, ash and fir got no date alone in the tests.
- The program finds rings, but it makes 9 to 44 errors per 100 rings on pine, spruce and common hardwoods. A person must check every ring.
- It does not tell the kind of wood from a scan.

## Commands

| Command | Task |
| --- | --- |
| `dendro workbench` | Scan, measure, date and report in the browser |
| `dendro date` | Date ring widths, each sample on its own |
| `dendro date-building` | Date all timbers of one building together |
| `dendro compare-radii` | Check that two radii of a timber have the same ring count |
| `dendro bank` | See which kinds of wood have good references near you, check and add your own dated site |

`dendro --help` lists all commands, also those of the [earlier method](docs/classic-engine.md).

## Documents

| Question | Document |
| --- | --- |
| How do I get from a timber to a date? | [Dating a house](docs/dating-a-house.md) |
| How does the program work? | [Workbench](docs/workbench.md), [network engine](docs/network-engine.md), [ring detection](docs/imaging-validation.md) |
| How was it tested? | [Results](docs/validation/network-1/README.md), [rules of the blind test](data/network/blind-test.md) |
| Where do the references come from? | [Reference network](data/network/README.md), [errors in the archive](docs/archive-errors.md) |
| What came before? | [Classic engine](docs/classic-engine.md), [assessment](docs/codebase-assessment.md), [version 0.3 results](docs/validation-results.md), [external test](docs/external-validation.md), [resources](docs/resources.md) |

## Development

```sh
uv sync --locked --extra dev
uv run ruff check src scripts tests
MPLBACKEND=Agg uv run python -m pytest -q -n 4 --dist loadfile
```

The [release checklist](docs/release-checklist.md) holds the remaining checks. [CLAUDE.md](CLAUDE.md) says where each kind of file belongs.

## Credit

The ring widths come from the [International Tree-Ring Data Bank](https://www.ncei.noaa.gov/products/paleoclimatology/tree-ring) and the [Harvard Forest Data Archive](https://harvardforest.fas.harvard.edu/harvard-forest-data-archive). `data/network/catalog.json` names the investigators of each site. Cite them when you publish a date. The ring detector was trained with [public images](docs/validation/imaging-v1/sources.json). Dendro itself has the MIT license.
