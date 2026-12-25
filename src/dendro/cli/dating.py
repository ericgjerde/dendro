"""Commands of the network engine: date samples, buildings and radii, and manage the bank."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import click
import numpy as np

from ..dating import (
    NetworkModel,
    ReferenceBank,
    ReferenceSite,
    Timber,
    check_site,
    combine_radii,
    date_building,
    date_series,
    default_bank,
)
from ..dating.alignment import RING_COUNT
from ..dating.bank import FIRST_YEAR, distance_km
from ..dating.report import building_to_dict, describe_radii, percent, radii_to_dict, to_dict
from ..dating.single import resolve_species
from ..dating.species import species_codes, species_name
from ..reference.measurements import load_measurement_values
from ..reference.tucson_parser import parse_rwl_file

# Centres of states and provinces, for users who only know that much.
REGIONS = {
    "CT": (41.6, -72.7), "DE": (39.0, -75.5), "IL": (40.0, -89.2), "IN": (39.9, -86.3), "KY": (37.5, -85.3),
    "MA": (42.3, -71.8), "MD": (39.0, -76.8), "ME": (45.4, -69.2), "MI": (44.3, -85.4), "NB": (46.5, -66.3),
    "NC": (35.5, -79.4), "NH": (43.7, -71.6), "NJ": (40.2, -74.7), "NL": (53.1, -57.7), "NS": (45.0, -63.0),
    "NY": (42.9, -75.6), "OH": (40.3, -82.8), "ON": (46.0, -80.0), "PA": (40.9, -77.8), "PE": (46.4, -63.2),
    "QC": (47.5, -72.0), "RI": (41.7, -71.6), "TN": (35.9, -86.4), "VA": (37.5, -78.9), "VT": (44.1, -72.7),
    "WI": (44.6, -89.7), "WV": (38.6, -80.6),
}  # fmt: skip
MARKS = {"recommended": "●", "placed": "◐", "candidate": "○", "undated": "–"}
ORIENTATIONS = {"auto": "auto", "oldest_to_newest": "pith_to_bark", "bark_to_pith": "bark_to_pith"}
FILE = click.Path(exists=True, dir_okay=False, path_type=Path)
IMAGES = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff"}
COLUMNS = ("file", "name", "species", "ring_count", "bark_edge")  # of the table of timbers


class Location(click.ParamType):
    name = "LAT,LON or state"

    def convert(self, value, param, ctx):
        if isinstance(value, tuple):
            return value
        if value.strip().upper() in REGIONS:
            return REGIONS[value.strip().upper()]
        try:
            latitude, longitude = (float(part) for part in value.split(","))
        except ValueError:
            self.fail(
                f"{value!r} is neither LAT,LON (for example 43.08,-72.43) nor a state or province code.",
                param,
                ctx,
            )
        if not (-90 <= latitude <= 90 and -180 <= longitude <= 180):
            self.fail("Latitude must be within ±90 and longitude within ±180 degrees.", param, ctx)
        return latitude, longitude


def _options(*options):
    def decorate(command):
        for option in reversed(options):
            command = option(command)
        return command

    return decorate


SPECIES = click.option(
    "--species", "-p", default=None,
    help="Kind of wood: hemlock, white oak, spruce, a code such as TSCA, or conifer, ring-porous or "
    "diffuse-porous. Separate several with commas. Leave it out if the wood is unknown.",
)  # fmt: skip
LOCATION = click.option(
    "--location", "-l", type=Location(), help="Where the tree grew: LAT,LON or a state such as NH."
)
SEARCH = _options(
    click.option(
        "--era-start",
        type=int,
        default=None,
        help="Earliest possible year of the outermost ring. Default: 1400.",
    ),
    click.option(
        "--era-end",
        type=int,
        default=None,
        help="Latest possible year of the outermost ring. Default: this year.",
    ),
    click.option(
        "--bank",
        "bank_path",
        type=FILE,
        default=None,
        help="Use this reference bank instead of the built-in one.",
    ),
)
OUTPUT = _options(
    click.option("--json", "json_output", is_flag=True, help="Print the full result as JSON."),
    click.option(
        "--output",
        "-o",
        type=click.Path(dir_okay=False, path_type=Path),
        help="Write the full result to this JSON file.",
    ),
)
PLOT = click.option(
    "--plot",
    type=click.Path(dir_okay=False, path_type=Path),
    help="Draw the result to this PNG, SVG or PDF file.",
)
RING_COUNT_OPTION = click.option(
    "--ring-count", type=click.Choice(list(RING_COUNT)), default="reviewed", show_default=True,
    help="verified: two radii agree or an expert crossdated them. reviewed: one careful count. "
    "automatic: detector output that nobody checked.",
)  # fmt: skip


def _bank(path: Path | None) -> ReferenceBank:
    return ReferenceBank.load(path) if path else default_bank()


def _codes(species: str | None) -> list[str] | None:
    codes = [code.strip() for code in (species or "").split(",") if code.strip()]
    if species is not None and not codes:
        raise click.BadParameter("Give at least one species.", param_hint="--species")
    return codes or None


def _tucson(path: Path) -> dict[str, tuple[int, np.ndarray]]:
    """First year and widths of each series. Doubts of the reader go to the terminal."""
    rwl = parse_rwl_file(path)
    for warning in rwl.warnings:
        click.echo(f"{path.name}: {warning}", err=True)
    return {
        name: (item.start_year, np.asarray(item.values, dtype=float)) for name, item in rwl.series.items()
    }


def _read(path: Path) -> list[tuple[str, np.ndarray]]:
    """All series of a file. A Tucson file can hold several."""
    if path.suffix.lower() in IMAGES:
        raise ValueError(
            f"{path.name} is an image. Measure its rings first with dendro workbench or dendro measure."
        )
    try:
        if path.suffix.lower() == ".rwl":
            return [(name, widths) for name, (_, widths) in _tucson(path).items()]
        widths = load_measurement_values(path)
    except UnicodeDecodeError:
        raise ValueError(f"{path.name} is not a text file.") from None
    name = path.name
    for ending in (".session.json", ".json", ".csv", ".txt"):
        name = name.removesuffix(ending)
    return [(name.removesuffix(".measurements"), widths)]


def _emit(record: dict, output: Path | None, json_output: bool) -> bool:
    text = json.dumps(record, indent=2, ensure_ascii=False, allow_nan=False)
    if output:
        output.write_text(text + "\n", encoding="utf-8")
    if json_output:
        click.echo(text)
    return json_output


def _draw(kind: str, result, path: Path) -> None:
    from ..dating import plot  # Matplotlib is slow to load

    plot.save(getattr(plot, kind)(result), path)
    click.echo(f"Saved {path}", err=True)


def _show(record: dict) -> None:
    sample, status = record["sample"], record["status"]
    year = record["outer_ring_year"]
    dated = {"recommended": f" {year}", "placed": f" {year} ± 2"}.get(status, "")
    click.echo(f"{MARKS[status]} {sample['name']} ({sample['rings']} rings): {status.upper()}{dated}")
    click.echo(f"  {record['summary']}")
    if record["felling"]:
        click.echo(f"  {record['felling']}")
    if record["next_step"]:
        click.echo(f"  Next: {record['next_step']}")
    if status == "candidate":
        others = ", ".join(
            f"{item['year']} ({percent(item['probability'])})" for item in record["alternatives"][:3]
        )
        if others:
            click.echo(f"  Other years: {others}")
    if record["year_range"] and record["year_range"][0] != record["year_range"][1]:
        click.echo(f"  95 % range: {record['year_range'][0]}–{record['year_range'][1]}")
    if record.get("supported_by"):
        click.echo(f"  Agrees with: {', '.join(record['supported_by'])}")
    for item in record["evidence"][:5]:
        away = "" if item["distance_km"] is None else f", {item['distance_km']} km"
        click.echo(
            f"  Reference {item['reference']} {item['name']} ({item['species_name']}{away}): "
            f"r = {item['correlation']:.2f}, t = {item['t']:.1f}, {item['overlap']} rings"
        )
    for warning in record["warnings"]:
        click.echo(f"  Note: {warning}")


@click.command("date")
@click.argument("measurements", type=FILE, nargs=-1, required=True)
@SPECIES
@LOCATION
@SEARCH
@RING_COUNT_OPTION
@click.option(
    "--orientation",
    type=click.Choice(list(ORIENTATIONS)),
    default="auto",
    show_default=True,
    help="Order of the rings in the file.",
)
@click.option(
    "--bark-edge/--no-bark-edge",
    default=None,
    help="Whether the outermost ring is the last one under the bark.",
)
@PLOT
@OUTPUT
def date(
    measurements,
    species,
    location,
    era_start,
    era_end,
    bank_path,
    ring_count,
    orientation,
    bark_edge,
    plot,
    json_output,
    output,
):
    """Date ring-width series, each on its own.

    MEASUREMENTS are CSV files, saved sessions or Tucson files (.rwl). The
    result is a date only if its probability is at least 99 %. For timbers from
    one building, date-building is much stronger.
    """
    try:
        model = NetworkModel(_bank(bank_path))
        results = [
            date_series(
                widths,
                model=model,
                species=_codes(species),
                location=location,
                year_range=(era_start, era_end),
                ring_count=ring_count,
                orientation=ORIENTATIONS[orientation],
                bark_edge=bark_edge,
                name=name,
            )
            for path in measurements
            for name, widths in _read(path)
        ]
        for number, result in enumerate(results if plot else (), start=1):
            path = plot if len(results) == 1 else plot.with_stem(f"{plot.stem}-{number}")
            _draw("plot_series", result, path)
    except (ValueError, OSError) as exc:
        raise click.ClickException(str(exc)) from exc
    records = [to_dict(result) for result in results]
    if _emit(records[0] if len(records) == 1 else {"reports": records}, output, json_output):
        return
    for record in records:
        _show(record)
    if len(records) > 1:
        click.echo("If these samples come from one building, use date-building. Together they date better.")


def _from_table(table: Path, species: str | None, ring_count: str, bank: ReferenceBank) -> list[Timber]:
    """The timbers of a table. Each message names the line, so that a mistake is easy to find."""
    try:
        with table.open(newline="", encoding="utf-8-sig") as stream:
            reader = csv.reader(stream)
            rows = [(reader.line_num, [value.strip() for value in row]) for row in reader]
    except UnicodeDecodeError:
        raise ValueError(
            f"{table.name} is not a CSV file in UTF-8. If it comes from a spreadsheet, save it as CSV UTF-8."
        ) from None
    rows = [(number, row) for number, row in rows if any(row)]
    heading = ["_".join(name.lower().replace("-", " ").split()) for name in rows[0][1]] if rows else []
    if "file" not in heading:
        raise ValueError(
            f'{table.name} needs a column named "file". It can also have {", ".join(COLUMNS[1:])}.'
        )
    if twice := [name for name in COLUMNS if heading.count(name) > 1]:
        raise ValueError(f"{table.name} has the column {twice[0]} more than once.")
    if other := [name for name in heading if name and name not in COLUMNS]:
        click.echo(
            f"{table.name}: not used: {', '.join(other)}. The known columns are {', '.join(COLUMNS)}.",
            err=True,
        )
    timbers = []
    for number, values in rows[1:]:
        where = f"{table.name}, line {number}"
        if any(values[len(heading) :]):
            raise ValueError(f"{where} has more values than the table has columns.")
        row = dict(zip(heading, values, strict=False))
        edge, count = row.get("bark_edge", "").lower(), row.get("ring_count", "").lower()
        if not row["file"]:
            raise ValueError(f"{where}: the column file is empty.")
        if not (table.parent / row["file"]).is_file():
            raise ValueError(f"{where}: there is no file {table.parent / row['file']}.")
        if edge not in ("", "yes", "no"):
            raise ValueError(f"{where}: bark_edge must be yes, no or empty.")
        if count not in ("", *RING_COUNT):
            raise ValueError(f"{where}: ring_count must be {', '.join(RING_COUNT)} or empty.")
        codes = _codes(row.get("species") or species)
        try:
            resolve_species(codes, bank)
        except ValueError as exc:
            raise ValueError(f"{where}: {exc}") from None
        series = _read(table.parent / row["file"])
        for name, widths in series:
            timbers.append(
                Timber(
                    row.get("name") or name if len(series) == 1 else name,
                    widths,
                    codes,
                    count or ring_count,
                    bark_edge={"yes": True, "no": False}.get(edge),
                )
            )
    if not timbers:
        raise ValueError(f"{table.name} lists no timber.")
    return timbers


@click.command("date-building")
@click.argument("measurements", type=FILE, nargs=-1)
@click.option(
    "--location",
    "-l",
    type=Location(),
    required=True,
    help="Where the building stands: LAT,LON or a state such as NH.",
)
@click.option(
    "--table",
    type=FILE,
    help="CSV with the columns file, name, species, ring_count and bark_edge (yes or no).",
)
@SPECIES
@SEARCH
@RING_COUNT_OPTION
@PLOT
@OUTPUT
def date_building_command(
    measurements,
    location,
    table,
    species,
    era_start,
    era_end,
    bank_path,
    ring_count,
    plot,
    json_output,
    output,
):
    """Date all timbers of one building together.

    The timbers support each other, so short samples can get a date that they
    would not get alone. A stray timber does not disturb the others. Rings must
    run from pith to bark.
    """
    if not measurements and table is None:
        raise click.UsageError("Give measurement files or a --table.")
    try:
        bank = _bank(bank_path)
        timbers = [
            Timber(name, widths, _codes(species), ring_count)
            for path in measurements
            for name, widths in _read(path)
        ]
        if table:
            timbers += _from_table(table, species, ring_count, bank)
        result = date_building(timbers, location=location, bank=bank, year_range=(era_start, era_end))
        if plot:
            _draw("plot_building", result, plot)
    except (ValueError, OSError) as exc:
        raise click.ClickException(str(exc)) from exc
    record = building_to_dict(result)
    if _emit(record, output, json_output):
        return
    for timber in record["timbers"]:
        _show(timber)
    for match in record["matches"]:
        later = match["offset"]
        relation = (
            "ends in the same year as"
            if not later
            else f"ends {abs(later)} {'year' if abs(later) == 1 else 'years'} {'after' if later > 0 else 'before'}"
        )
        click.echo(
            f"{match['second']} {relation} {match['first']} "
            f"(probability {percent(match['probability'])}, t = {match['t']:.1f}, {match['overlap']} rings)"
        )
    for warning in record["warnings"]:
        click.echo(f"Note: {warning}")


@click.command("compare-radii")
@click.argument("measurements", type=FILE, nargs=-1, required=True)
@click.option(
    "--output",
    "-o",
    type=click.Path(dir_okay=False, path_type=Path),
    help="Write the combined series to this CSV file.",
)
@click.option("--json", "json_output", is_flag=True, help="Print the full result as JSON.")
def compare_radii_command(measurements, output, json_output):
    """Check that several radii of one timber have the same ring count, and combine them."""
    from ..imaging.path_sampler import widths_to_csv

    try:
        series = [item for path in measurements for item in _read(path)]
        if len(series) < 2 or len({name for name, _ in series}) != len(series):
            raise ValueError("Give at least two radii with different names.")
        combined = combine_radii(dict(series))
        if output:
            widths_to_csv(combined.widths, orientation="oldest_to_newest", output_path=output)
    except (ValueError, OSError) as exc:
        raise click.ClickException(str(exc)) from exc
    if json_output:
        click.echo(json.dumps(radii_to_dict(combined), indent=2, ensure_ascii=False, allow_nan=False))
        return
    for comparison in combined.comparisons:
        click.echo(describe_radii(comparison))
    if combined.ring_count == "verified":
        click.echo("The ring count is confirmed. Date the combined series with --ring-count verified.")
    else:
        click.echo("The ring count is not confirmed.")
    if output:
        click.echo(f"Saved the combined series ({len(combined.widths)} rings) to {output}")


@click.group("bank")
def bank_group():
    """Look into the reference bank, check your own dated sites and add them."""


BANK_OPTION = click.option(
    "--bank", "bank_path", type=FILE, default=None, help="Use this bank instead of the built-in one."
)


def _predicted(bank: ReferenceBank, location: tuple[float, float], codes: set[str]) -> list[dict]:
    """The share of the common signal that the references predict for each kind of wood at a place."""
    kinds = sorted(codes)
    explained = NetworkModel(bank).predict([(code, *location) for code in kinds]).explained
    rows = []
    for code, share in zip(kinds, explained, strict=True):
        centuries = {
            str(year): round(float(share[year - FIRST_YEAR :][:100].mean()), 2)
            for year in (1600, 1700, 1800, 1900)
        }
        rows.append({"species": code, "name": species_name(code), "predicted": centuries})
    return sorted(rows, key=lambda row: -sum(row["predicted"].values()))


@bank_group.command("info")
@BANK_OPTION
@SPECIES
@LOCATION
@click.option("--json", "json_output", is_flag=True, help="Print the list as JSON.")
def bank_info(bank_path, species, location, json_output):
    """List species and sites.

    With --location, show how well the references fit each kind of wood from
    there, and the nearest sites. Use it to choose which timbers to sample.
    """
    try:
        bank = _bank(bank_path)
        wanted = set(resolve_species(_codes(species), bank)[0]) if species else set()
    except (ValueError, OSError) as exc:
        raise click.ClickException(str(exc)) from exc
    sites = [site for site in bank.sites if not wanted or site.species in wanted]
    away = {}
    if location:
        away = {site.site_id: float(distance_km(site.latitude, site.longitude, *location)) for site in sites}
        sites.sort(key=lambda site: away[site.site_id])
    kinds = _predicted(bank, location, wanted or set(bank.species)) if location else []
    if json_output:
        fields = (
            "site_id",
            "name",
            "species",
            "latitude",
            "longitude",
            "first_year",
            "last_year",
            "series",
            "confirmed",
            "source",
        )
        rows = [
            {key: getattr(site, key) for key in fields} | {"distance_km": away.get(site.site_id)}
            for site in sites
        ]
        click.echo(
            json.dumps(
                {"version": bank.version, "fingerprint": bank.fingerprint, "kinds": kinds, "sites": rows},
                indent=2,
                ensure_ascii=False,
            )
        )
        return
    click.echo(f"Bank {bank.version}: {len(bank)} sites, {sum(site.series for site in bank.sites)} series")
    if not wanted and not location:
        codes, counts = np.unique(bank.species, return_counts=True)
        for index in np.argsort(-counts, kind="stable"):
            of_species = [site for site in bank.sites if site.species == codes[index]]
            first, last = (
                min(site.first_year for site in of_species),
                max(site.last_year for site in of_species),
            )
            name = species_name(codes[index])
            click.echo(f"  {codes[index]}  {counts[index]:3d} sites, {first}–{last}  {name}")
        return
    if kinds:
        click.echo("\nHow much of the common growth signal the references predict at this place:\n")
        click.echo(f"  {'':34}" + "".join(f"{year}s".rjust(8) for year in kinds[0]["predicted"]))
        for kind in kinds:
            shares = "".join(
                f"{share:.0%}".replace("%", " %").rjust(8) for share in kind["predicted"].values()
            )
            click.echo(f"  {kind['species']}  {kind['name']:28}{shares}")
        click.echo(
            "\nWith 60 % or more, over half of the timbers with 100 rings get a date alone."
            "\nWith less than 30 %, almost none does.\n\nNearest sites:\n"
        )
    for site in sites[:25]:
        distance = f"{away[site.site_id]:5.0f} km  " if location else ""
        mark = "" if site.confirmed else "  (dates not confirmed by other sites)"
        click.echo(
            f"  {distance}{site.site_id:12s} {site.species}  {site.first_year}–{site.last_year}  {site.series:3d} series  {site.name}{mark}"
        )


def _dated(path: Path) -> dict[str, tuple[int, np.ndarray]]:
    if path.suffix.lower() != ".rwl":
        raise ValueError("Give a Tucson file (.rwl) with calendar years.")
    return _tucson(path)


def _verdict(check) -> str:
    if check.verdict == "confirmed":
        return "confirmed"
    if check.verdict == "misdated":
        return f"fits {abs(check.shift)} {'year' if abs(check.shift) == 1 else 'years'} {'later' if check.shift > 0 else 'earlier'}"
    return "not confirmed"


def _one_species(name: str) -> str:
    codes = species_codes(name)
    if len(codes) > 1:
        raise ValueError(f"{name} stands for several species. Name one, such as {species_name(codes[0])}.")
    return codes[0]


SITE_OPTIONS = _options(
    click.option("--species", "-p", required=True, help="Species of the site, such as hemlock or TSCA."),
    click.option(
        "--location", "-l", type=Location(), required=True, help="Where the trees grew: LAT,LON or a state."
    ),
    BANK_OPTION,
)


def _check(path, species, location, bank, name):
    series = _dated(path)
    model = NetworkModel(bank, ~bank.related(name, *location))
    whole, segments, checks = check_site(model, _one_species(species), *location, series)
    click.echo(f"{path.name} {whole.first_year}–{whole.last_year}: {_verdict(whole)}")
    for part in segments:
        if part.shift:
            click.echo(f"  {part.first_year}–{part.last_year}: {_verdict(part)}")
    for check in checks:
        if check.verdict != "confirmed":
            click.echo(f"  {check.name} {check.first_year}–{check.last_year}: {_verdict(check)}")
    click.echo(f"  {sum(check.verdict == 'confirmed' for check in checks)} of {len(checks)} series confirmed")
    return series, whole, checks


@bank_group.command("check")
@click.argument("site_file", type=FILE)
@SITE_OPTIONS
@click.option(
    "--name", default="", help="Name of the site. Sites with the same name are left out of the comparison."
)
def bank_check(site_file, species, location, bank_path, name):
    """Compare a dated site with the bank and list series with wrong years."""
    try:
        _check(site_file, species, location, _bank(bank_path), name)
    except (ValueError, OSError) as exc:
        raise click.ClickException(str(exc)) from exc


@bank_group.command("add")
@click.argument("site_file", type=FILE)
@SITE_OPTIONS
@click.option("--id", "site_id", required=True, help="Short name of the site, such as WALPOLE1.")
@click.option("--name", required=True, help="Full name of the site.")
@click.option(
    "--output",
    "-o",
    type=click.Path(dir_okay=False, path_type=Path),
    required=True,
    help="Bank file to write.",
)
def bank_add(site_file, species, location, bank_path, site_id, name, output):
    """Write a bank that also holds your own dated site.

    Series that fit another date are left out. A site that fits another date as
    a whole is refused.
    """
    try:
        bank = _bank(bank_path)
        series, whole, checks = _check(site_file, species, location, bank, name)
        if whole.verdict == "misdated":
            raise ValueError("The whole site fits other years. Correct its dates first.")
        wrong = {check.name for check in checks if check.verdict == "misdated"}
        site = ReferenceSite(
            site_id, name, _one_species(species), *location, 0, 0, 0, confirmed=whole.verdict == "confirmed"
        )
        larger = bank.with_site(site, [item for key, item in series.items() if key not in wrong])
        larger.save(output)
    except (ValueError, OSError) as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(f"Saved {output} with {len(larger)} sites. Use it with --bank {output}")
