"""
Public CLI for Northeast-first assisted dendrochronology workflows.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import click
import numpy as np

from .. import __version__
from ..analysis import analyze_materials, analyze_sample
from ..crossdating.correlator import sliding_correlation
from ..crossdating.matcher import (
    CrossdateMatcher,
    DatingReport,
    condition_sample,
    scored_reference,
)
from ..materials.catalog import (
    SUPPORTED_MATERIAL_GROUPS,
    material_group_display_name,
    normalize_material_group,
)
from ..materials.inference import MaterialInferenceContext, parse_built_year_range
from ..reference.chronology_index import ChronologyIndex
from ..reference.curated import parse_curated_chronology_file
from ..reference.downloader import download_chronologies
from ..reference.measurements import load_measurement_values, resolve_scan_measurement_artifact
from ..reference.tucson_parser import (
    load_measurement_session,
    load_measurements_csv,
    parse_crn_file,
    parse_rwl_file,
)
from ..validation.intake import (
    DEFAULT_LOCAL_VALIDATION_BUILT_YEAR_RANGE,
    EXPECTED_POLICY_OUTCOMES,
    SAMPLE_ORIGINS,
    add_local_validation_case,
    init_local_validation_suite,
    summarize_local_validation_suite,
)
from ..workbench.cli import workbench
from .audit import audit_date
from .coeval import date_coeval
from .dating import bank_group, compare_radii_command, date, date_building_command
from .validation import validate_suite

DEFAULT_DATA_DIR = Path.cwd() / "data"
ORIENTATION_CHOICES = click.Choice(["auto", "oldest_to_newest", "bark_to_pith"], case_sensitive=False)
MEASUREMENT_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
EXPECTED_POLICY_OUTCOME_CHOICES = click.Choice(list(EXPECTED_POLICY_OUTCOMES), case_sensitive=False)
SAMPLE_ORIGIN_CHOICES = click.Choice(list(SAMPLE_ORIGINS), case_sensitive=False)


SECTIONS = {
    "Date timbers": {
        "workbench": "From a scan to a printed report, in your browser",
        "date": "Date samples, each on its own",
        "date-building": "Date all timbers of one building together",
        "compare-radii": "Compare the ring counts of two radii of a timber",
        "bank": "List the references, check or add a dated site",
    },
    "Measure without the workbench": {
        "measure": "Mark the rings of a scan in a simple window",
        "parse": "Summarize a file with ring widths",
    },
    "Earlier method, for comparison": {
        "date-classic": "Rank years by the correlation with single sites",
        "date-coeval": "Rank years for the average of aligned radii",
        "audit-date": "Print a date with all diagnostics as JSON",
        "infer-materials": "List kinds of wood by their best match",
        "info": "List the downloaded references",
        "download": "Download references from the NOAA archive",
    },
    "Test with scans of known date": {
        "init-validation-suite": "Start a list of test scans",
        "add-validation-case": "Add a scan to the list",
        "validation-info": "Show what the list still lacks",
        "validate-suite": "Date all test scans and compare with the known years",
    },
}


class Sections(click.Group):
    """Lists the commands by task."""

    def format_commands(self, ctx, formatter):
        for title, commands in SECTIONS.items():
            with formatter.section(title):
                formatter.write_dl(list(commands.items()))


@click.group(cls=Sections)
@click.version_option(version=__version__)
def cli():
    """
    Date timbers from northeastern North America by their tree rings.

    Start with workbench: it leads from a scan to a printed report in your
    browser. If you already have ring widths, use date for single samples and
    date-building for all timbers of one building. A year is reported as a date
    only if its probability is at least 99 %.
    """


@cli.command()
@click.option(
    "--states",
    "-s",
    default=None,
    help="Codes of US states to download, or canada. Default: me,nh,vt,ma,ct,ri,ny. With --near: all.",
)
@click.option("--species", "-p", default=None, help="Species codes to download.")
@click.option(
    "--near",
    type=(click.FloatRange(-90, 90), click.FloatRange(-180, 180)),
    default=None,
    metavar="LATITUDE LONGITUDE",
    help="Download the sites around this point, in degrees. West is negative.",
)
@click.option(
    "--radius",
    type=click.FloatRange(0, 2000, min_open=True),
    default=None,
    help="Distance from this point in km. Default: 100.",
)
@click.option("--output", "-o", type=click.Path(), default=None, help="Output directory.")
@click.option(
    "--file-types",
    default="rwl,crn",
    help="Comma-separated file types to fetch. Supported values: rwl, crn.",
)
@click.option("--overwrite/--no-overwrite", default=False, help="Overwrite existing files.")
@click.option("--workers", type=click.IntRange(1, 8), default=4, show_default=True, help="Requests at the same time.")
def download(
    states: str | None,
    species: str | None,
    near: tuple[float, float] | None,
    radius: float | None,
    output: str | None,
    file_types: str,
    overwrite: bool,
    workers: int,
):
    """Download ITRDB references and NOAA sidecar metadata."""
    output_dir = Path(output) if output else DEFAULT_DATA_DIR / "reference"
    state_list = _parse_code_filter(states)
    species_list = _parse_code_filter(species)
    requested_file_types = [value.strip().lower() for value in file_types.split(",") if value.strip()]

    if not requested_file_types:
        raise click.UsageError("Choose at least one file type (rwl or crn).")
    if radius and not near:
        raise click.UsageError("--radius needs --near.")
    try:
        downloaded = download_chronologies(
            output_dir=output_dir,
            states=state_list,
            species=species_list,
            file_types=requested_file_types,
            overwrite=overwrite,
            near=(*near, radius or 100) if near else None,
            workers=workers,
        )
        index = ChronologyIndex(output_dir)
    except Exception as exc:
        click.echo(f"Error: {exc}", err=True)
        raise SystemExit(1)

    if not downloaded.requested:
        raise click.ClickException("No artifacts matched the download filters.")
    click.echo(
        f"New {len(downloaded)}, cached {len(downloaded.cached)}, "
        f"failed {len(downloaded.failed)}, skipped by index {len(index.skipped_files)}"
    )
    click.echo(f"Indexed {len(index)} reference chronologies")
    if downloaded.outdated:
        click.echo(
            f"Kept {len(downloaded.outdated)} cached files that differ from NOAA's current files. "
            "To replace all files, use --overwrite"
        )
    floating = sum(reason.startswith("floating") for reason in index.excluded_channels.values())
    if channels := len(index.excluded_channels) - floating:
        click.echo(f"Excluded {channels} alternate measurement channels")
    if floating:
        click.echo(f"Excluded {floating} floating chronologies, which have no calendar years")
    if index.get_species():
        click.echo("Species: " + ", ".join(index.get_species()))
    if index.get_states():
        click.echo("States: " + ", ".join(index.get_states()))
    if downloaded.failed or index.skipped_files:
        for name in index.skipped_files:
            click.echo(f"Skipped unparseable reference {name}", err=True)
        raise click.ClickException("Reference update incomplete. Check the reported artifacts.")


@cli.command()
@click.argument("image", type=click.Path(exists=True))
@click.option(
    "--dpi", "-d", type=int, default=None,
    help="Scanner resolution in DPI. Default: the value stored in the image, or 1200 if it states none.",
)
@click.option("--output", "-o", type=click.Path(), default=None, help="Output CSV path.")
@click.option("--session-output", type=click.Path(), default=None, help="Session JSON path.")
def measure(image: str, dpi: int | None, output: str | None, session_output: str | None):
    """Measure ring widths from a scan and persist a reviewable session."""
    from ..imaging.path_sampler import widths_to_csv
    from ..imaging.scan_checks import choose_dpi
    from ..imaging.viewer import MeasurementViewer

    image_path = Path(image)
    output_path = Path(output) if output else image_path.with_suffix(".measurements.csv")
    session_path = Path(session_output) if session_output else output_path.with_suffix(".session.json")

    measured_widths: list[np.ndarray] = []

    def on_complete(widths: np.ndarray):
        measured_widths.append(widths)

    click.echo("Opening interactive measurement workflow...")
    click.echo("Measurement export orientation: oldest_to_newest")
    click.echo(f"CSV output: {output_path}")
    click.echo(f"Session output: {session_path}")

    try:
        resolution = choose_dpi(image_path, dpi)
        click.echo(f"Resolution: {resolution.requested:g} DPI")
        if resolution.message:
            click.echo(f"Warning: {resolution.message}", err=True)
        viewer = MeasurementViewer(
            image_path=image_path,
            dpi=round(resolution.requested),
            on_complete=on_complete,
            session_output=session_path,
        )
        viewer.show()
    except Exception as exc:
        click.echo(f"Error: {exc}", err=True)
        raise SystemExit(1)

    if not measured_widths:
        click.echo("No measurements were exported.")
        return

    widths_to_csv(
        measured_widths[0],
        orientation="oldest_to_newest",
        output_path=output_path,
    )

    warnings = []
    try:
        payload = json.loads(session_path.read_text())
        warnings = payload.get("warnings", [])
    except Exception:
        pass

    click.echo(f"Saved measurements to {output_path}")
    click.echo(f"Saved session to {session_path}")
    if warnings:
        click.echo("QC warnings:")
        for warning in warnings:
            click.echo(f"  - {warning}")


@cli.command("date-classic")
@click.argument("measurements", type=click.Path(exists=True), nargs=-1, required=True)
@click.option("--reference", "-r", type=click.Path(exists=True), default=None, help="Reference directory.")
@click.option("--era-start", type=int, default=None, help="Earliest plausible outer-ring year.")
@click.option("--era-end", type=int, default=None, help="Latest plausible outer-ring year.")
@click.option(
    "--species", "-p", default=None,
    help="Prioritize NOAA species codes (ACSH sugar maple, ACSA silver maple). "
    "Sparse coverage enables labeled fallbacks and disables recommendations.",
)
@click.option("--states", "-s", default=None, help="Restrict ranking to state codes.")
@click.option("--material-group", default=None, help="Restrict ranking to a Walpole material group.")
@click.option("--auto-material", is_flag=True, default=False, help="Infer a Walpole material group first, then date only that group if recommended.")
@click.option("--town", default=None, help="Context town for material inference.")
@click.option("--state", "context_state", default=None, help="Context state for material inference.")
@click.option("--built-year-range", default=None, help="Context built-year range as START:END.")
@click.option("--member-type", default="unknown", help="House-member type for Walpole inference.")
@click.option("--context-profile", default=None, help="Explicit context profile id. Walpole mode currently supports walpole_nh_late_1700s_house.")
@click.option("--bark-edge/--no-bark-edge", default=False, help="Sample includes the bark edge and may support a felling-year interpretation.")
@click.option("--orientation", type=ORIENTATION_CHOICES, default="auto", help="Input measurement orientation.")
@click.option("--output", "-o", type=click.Path(), default=None, help="Write JSON report to this path.")
@click.option("--json", "json_output", is_flag=True, default=False, help="Print JSON report to stdout.")
@click.option("--top", "-n", type=int, default=10, help="Maximum ranked candidates to return.")
@click.option("--plot", is_flag=True, default=False, help="Save diagnostic plots alongside the JSON report.")
@click.option("--cross-verify", is_flag=True, default=False, help="Aggregate multiple sample reports.")
def date_classic(
    measurements: tuple[str, ...],
    reference: str | None,
    era_start: int | None,
    era_end: int | None,
    species: str | None,
    states: str | None,
    material_group: str | None,
    auto_material: bool,
    town: str | None,
    context_state: str | None,
    built_year_range: str | None,
    member_type: str,
    context_profile: str | None,
    bark_edge: bool,
    orientation: str,
    output: str | None,
    json_output: bool,
    top: int,
    plot: bool,
    cross_verify: bool,
):
    """Rank years with the earlier method, against downloaded reference files."""
    if cross_verify and len(measurements) < 2:
        raise click.UsageError("--cross-verify requires at least two measurement inputs.")
    if (era_start is None) != (era_end is None):
        raise click.UsageError("--era-start and --era-end must be supplied together.")
    if era_start is not None and era_end is not None and era_end < era_start:
        raise click.UsageError("--era-end must be greater than or equal to --era-start.")
    if top < 1:
        raise click.UsageError("--top must be at least 1.")

    reference_dir = Path(reference) if reference else DEFAULT_DATA_DIR / "reference"
    species_filter = _parse_code_filter(species)
    state_filter = _parse_code_filter(states)
    built_year_range_value = _parse_built_year_range_or_exit(built_year_range)
    selected_material_group = normalize_material_group(material_group) if material_group is not None else None
    if selected_material_group == "":
        raise click.BadParameter("Specify a material group.", param_hint="--material-group")
    if auto_material and selected_material_group:
        raise click.UsageError("Choose either --auto-material or --material-group.")
    if (auto_material or selected_material_group) and species:
        raise click.UsageError("--species cannot be combined with --auto-material or --material-group.")
    if selected_material_group and selected_material_group not in SUPPORTED_MATERIAL_GROUPS:
        valid_groups = ", ".join(SUPPORTED_MATERIAL_GROUPS)
        raise click.BadParameter(
            f"Unknown material group '{material_group}'. Choose from: {valid_groups}.",
            param_hint="--material-group",
        )
    if auto_material and not (
        context_profile or (town is not None and context_state is not None and built_year_range_value is not None)
    ):
        raise click.UsageError(
            "--auto-material requires --context-profile or all of --town, --state, and --built-year-range."
        )

    try:
        matcher = CrossdateMatcher(reference_dir=reference_dir, allow_remote_metadata=False)
    except Exception as exc:
        click.echo(f"Error loading references: {exc}", err=True)
        raise SystemExit(1)

    if len(matcher.index) == 0:
        click.echo("No reference chronologies found. Run 'dendro download' first.", err=True)
        raise SystemExit(1)

    reports: list[DatingReport] = []
    loaded_samples: list[np.ndarray] = []
    inference_requested = bool(
        auto_material
        or town
        or context_state
        or built_year_range_value
        or context_profile
        or member_type != "unknown"
    )
    inference_context = (
        MaterialInferenceContext(
            town=town,
            state=context_state,
            built_year_range=built_year_range_value,
            member_type=member_type,
            profile_id=context_profile,
        )
        if inference_requested
        else None
    )

    for measurement_path in measurements:
        path = Path(measurement_path)
        try:
            values = _load_measurements(path)
        except Exception as exc:
            click.echo(f"Error loading {path}: {exc}", err=True)
            raise SystemExit(1)

        try:
            report = analyze_sample(
                matcher,
                values,
                sample_name=path.stem,
                has_bark_edge=bark_edge,
                orientation=orientation,
                species_filter=species_filter,
                state_filter=state_filter,
                era_start=era_start,
                era_end=era_end,
                material_group=selected_material_group,
                auto_material=auto_material,
                context=inference_context,
                top_n=top,
            )
        except ValueError as exc:
            raise click.BadParameter(str(exc), param_hint="measurement or dating options") from exc
        reports.append(report)
        loaded_samples.append(values)

    if cross_verify:
        payload = _cross_verify_payload(reports)
    elif len(reports) > 1:
        payload = {
            "reports": [report.to_dict() for report in reports],
            "summary": {
                "count": len(reports),
                "statuses": [report.status for report in reports],
                "outer_ring_years": [
                    report.best_candidate.outer_ring_year if report.best_candidate else None
                    for report in reports
                ],
            },
        }
    else:
        payload = reports[0].to_dict()

    if output:
        output_path = Path(output)
        output_path.write_text(_json_dumps(payload))
    if plot:
        for path, values, report in zip(measurements, loaded_samples, reports, strict=True):
            sample_path = Path(path)
            if output and len(reports) == 1:
                plot_path = output_path.with_suffix(".png")
            elif output:
                plot_path = output_path.with_name(
                    f"{output_path.stem}.{sample_path.stem}.png"
                )
            else:
                plot_path = sample_path.with_suffix(".diagnostic.png")
            _generate_plots(report, matcher, values, plot_path)

    if json_output:
        click.echo(_json_dumps(payload))
        return

    if len(reports) == 1 and not cross_verify:
        _print_report(reports[0])
    elif cross_verify:
        _print_cross_verify(payload)
    else:
        for report in reports:
            _print_report(report)
            click.echo()


@cli.command("infer-materials")
@click.argument("sample", type=click.Path(exists=True))
@click.option("--reference", "-r", type=click.Path(exists=True), default=None, help="Reference directory.")
@click.option("--era-start", type=int, default=None, help="Earliest plausible outer-ring year.")
@click.option("--era-end", type=int, default=None, help="Latest plausible outer-ring year.")
@click.option("--states", "-s", default=None, help="Restrict reference states within the supported region.")
@click.option("--town", default=None, help="Context town for material inference.")
@click.option("--state", "context_state", default=None, help="Context state for material inference.")
@click.option("--built-year-range", default=None, help="Context built-year range as START:END.")
@click.option("--member-type", default="unknown", help="House-member type for Walpole inference.")
@click.option("--context-profile", default=None, help="Explicit context profile id. Walpole mode currently supports walpole_nh_late_1700s_house.")
@click.option("--bark-edge/--no-bark-edge", default=False, help="Sample includes the bark edge and may support a felling-year interpretation.")
@click.option("--orientation", type=ORIENTATION_CHOICES, default="auto", help="Input measurement orientation.")
@click.option("--output", "-o", type=click.Path(), default=None, help="Write JSON report to this path.")
@click.option("--json", "json_output", is_flag=True, default=False, help="Print JSON report to stdout.")
@click.option("--top", "-n", type=int, default=5, help="Maximum ranked material candidates to return.")
def infer_materials(
    sample: str,
    reference: str | None,
    era_start: int | None,
    era_end: int | None,
    states: str | None,
    town: str | None,
    context_state: str | None,
    built_year_range: str | None,
    member_type: str,
    context_profile: str | None,
    bark_edge: bool,
    orientation: str,
    output: str | None,
    json_output: bool,
    top: int,
):
    """List kinds of wood by their best match.

    This is an experiment for a late-1700s house in Walpole. In tests it did
    not identify the wood reliably, so it never confirms a kind of wood.
    """
    reference_dir = Path(reference) if reference else DEFAULT_DATA_DIR / "reference"
    built_year_range_value = _parse_built_year_range_or_exit(built_year_range)
    if (era_start is None) != (era_end is None):
        raise click.UsageError("--era-start and --era-end must be supplied together.")
    if era_start is not None and era_end is not None and era_end < era_start:
        raise click.UsageError("--era-end must be greater than or equal to --era-start.")
    if top < 1:
        raise click.UsageError("--top must be at least 1.")
    if not (
        context_profile
        or (town is not None and context_state is not None and built_year_range_value is not None)
    ):
        raise click.UsageError(
            "Material inference requires --context-profile or all of --town, --state, and --built-year-range."
        )

    try:
        matcher = CrossdateMatcher(reference_dir=reference_dir, allow_remote_metadata=False)
    except Exception as exc:
        click.echo(f"Error loading references: {exc}", err=True)
        raise SystemExit(1)

    if len(matcher.index) == 0:
        click.echo("No reference chronologies found. Run 'dendro download' first.", err=True)
        raise SystemExit(1)

    sample_path = Path(sample)
    try:
        values = _load_measurements(sample_path)
    except Exception as exc:
        click.echo(f"Error loading {sample_path}: {exc}", err=True)
        raise SystemExit(1)

    try:
        report = analyze_materials(
            matcher,
            values,
            sample_name=sample_path.stem,
            context=MaterialInferenceContext(
                town=town,
                state=context_state,
                built_year_range=built_year_range_value,
                member_type=member_type,
                profile_id=context_profile,
            ),
            has_bark_edge=bark_edge,
            orientation=orientation,
            era_start=era_start,
            era_end=era_end,
            state_filter=_parse_code_filter(states),
            top_n=top,
        )
    except ValueError as exc:
        raise click.BadParameter(str(exc), param_hint="measurement or inference options") from exc
    payload = report.to_dict()

    if output:
        Path(output).write_text(_json_dumps(payload))
    if json_output:
        click.echo(_json_dumps(payload))
        return

    _print_material_inference(report)


@cli.command("init-validation-suite")
@click.argument("suite_dir", type=click.Path())
@click.option("--suite-id", default=None, help="Stable suite identifier.")
@click.option("--name", default=None, help="Human-readable suite name.")
@click.option("--scope", default="walpole_nh_late_1700s_house", help="Context scope id.")
@click.option("--town", default="Walpole", help="Default town for new cases.")
@click.option("--state", "context_state", default="NH", help="Default state for new cases.")
@click.option("--built-year-range", default="1760:1800", help="Default built-year range as START:END.")
@click.option("--force/--no-force", default=False, help="Overwrite the suite manifest if it already exists.")
def init_validation_suite(
    suite_dir: str,
    suite_id: str | None,
    name: str | None,
    scope: str,
    town: str,
    context_state: str,
    built_year_range: str,
    force: bool,
):
    """Create a local known-date scan validation suite scaffold."""
    built_year_range_value = _parse_built_year_range_or_exit(built_year_range) or DEFAULT_LOCAL_VALIDATION_BUILT_YEAR_RANGE
    try:
        suite_file = init_local_validation_suite(
            suite_dir,
            suite_id=suite_id,
            name=name,
            scope=scope,
            town=town,
            state=context_state,
            built_year_range=built_year_range_value,
            force=force,
        )
    except Exception as exc:
        click.echo(f"Error: {exc}", err=True)
        raise SystemExit(1)

    click.echo(f"Created validation suite at {suite_file}")
    click.echo(f"Add cases with: dendro add-validation-case {Path(suite_dir)} <case-id> ...")


@cli.command("add-validation-case")
@click.argument("suite_dir", type=click.Path(exists=True))
@click.argument("case_id")
@click.option("--label", default=None, help="Human-readable case label.")
@click.option("--species-name", required=True, help="Trusted species or wood name.")
@click.option("--species-code", default=None, help="Optional species code such as TSCA.")
@click.option("--material-group", default=None, help="Known supported material group when applicable.")
@click.option("--expected-policy-outcome", type=EXPECTED_POLICY_OUTCOME_CHOICES, default="supported_dateable", help="Expected policy behavior for this case.")
@click.option("--sample-origin", type=SAMPLE_ORIGIN_CHOICES, default="firewood", help="Where the sample came from.")
@click.option("--member-type", default="unknown", help="House-member type or unknown.")
@click.option("--true-outer-ring-year", type=int, required=True, help="Trusted outer-ring year for the sample.")
@click.option("--cut-date", default=None, help="Optional full cut date for provenance.")
@click.option("--town", default=None, help="Override town for this case.")
@click.option("--state", "context_state", default=None, help="Override state for this case.")
@click.option("--built-year-range", default=None, help="Override built-year range as START:END.")
@click.option("--bark-edge/--no-bark-edge", default=False, help="Confirm a visible bark edge on this sample.")
@click.option("--scan-dpi", type=int, default=None, help="Known scan DPI if already planned.")
@click.option("--scale-included/--no-scale-included", default=False, help="Scale or ruler will appear in the scan.")
@click.option("--note", "notes", multiple=True, help="Additional case note. Repeat to add more.")
@click.option("--force/--no-force", default=False, help="Overwrite an existing case scaffold.")
def add_validation_case(
    suite_dir: str,
    case_id: str,
    label: str | None,
    species_name: str,
    species_code: str | None,
    material_group: str | None,
    expected_policy_outcome: str,
    sample_origin: str,
    member_type: str,
    true_outer_ring_year: int,
    cut_date: str | None,
    town: str | None,
    context_state: str | None,
    built_year_range: str | None,
    bark_edge: bool,
    scan_dpi: int | None,
    scale_included: bool,
    notes: tuple[str, ...],
    force: bool,
):
    """Add a local known-date scan case scaffold."""
    built_year_range_value = _parse_built_year_range_or_exit(built_year_range) if built_year_range else None
    try:
        case_file = add_local_validation_case(
            suite_dir,
            case_id=case_id,
            label=label,
            sample_origin=sample_origin,
            expected_policy_outcome=expected_policy_outcome,
            known_species_name=species_name,
            known_species_code=species_code,
            known_material_group=material_group,
            member_type=member_type,
            true_outer_ring_year=true_outer_ring_year,
            cut_date=cut_date,
            town=town,
            state=context_state,
            built_year_range=built_year_range_value,
            has_bark_edge=bark_edge,
            scan_dpi=scan_dpi,
            scale_included=scale_included,
            notes=tuple(notes),
            force=force,
        )
    except Exception as exc:
        click.echo(f"Error: {exc}", err=True)
        raise SystemExit(1)

    click.echo(f"Created validation case at {case_file}")
    click.echo(f"Drop artifacts under {Path(case_file).parent / 'artifacts'}")


@cli.command("validation-info")
@click.argument("suite_path", type=click.Path(exists=True))
@click.option("--json", "json_output", is_flag=True, default=False, help="Print suite readiness as JSON.")
def validation_info(suite_path: str, json_output: bool):
    """Summarize local known-date scan validation readiness."""
    try:
        payload = summarize_local_validation_suite(suite_path)
    except Exception as exc:
        click.echo(f"Error: {exc}", err=True)
        raise SystemExit(1)

    if json_output:
        click.echo(_json_dumps(payload))
        return

    suite = payload["suite"]
    summary = payload["summary"]
    click.echo(f"Validation suite: {suite['name']}")
    click.echo(f"Root: {Path(suite_path).resolve()}")
    click.echo(f"Scope: {suite['scope']}")
    click.echo(f"Cases: {summary['case_count']}")
    click.echo("Expected policy outcomes:")
    for key, count in summary["expected_policy_outcomes"].items():
        click.echo(f"  {key}: {count}")
    click.echo("Readiness:")
    for key in (
        "metadata_ready",
        "measurement_track_ready",
        "scan_session_track_ready",
        "ready_for_full_validation",
        "ready_for_measurement_validation",
        "awaiting_artifacts",
        "metadata_incomplete",
    ):
        click.echo(f"  {key}: {summary['readiness'].get(key, 0)}")
    click.echo("Cases:")
    for case in payload["cases"]:
        missing = ", ".join(case["missing_artifacts"]) if case["missing_artifacts"] else "none"
        click.echo(
            f"  {case['case_id']}: {case['status']} "
            f"[species={case['known_species_name']}; material={case['known_material_group'] or 'none'}; missing={missing}]"
        )
        if case["missing_metadata"]:
            click.echo("    missing metadata: " + ", ".join(case["missing_metadata"]))
        if case["warnings"]:
            click.echo("    warnings: " + " | ".join(case["warnings"]))


@cli.command()
@click.option("--reference", "-r", type=click.Path(exists=True), default=None, help="Reference directory.")
@click.option("--json", "json_output", is_flag=True, default=False, help="Print manifest summary as JSON.")
def info(reference: str | None, json_output: bool):
    """Show the indexed reference inventory and metadata coverage."""
    reference_dir = Path(reference) if reference else DEFAULT_DATA_DIR / "reference"
    if not reference_dir.exists():
        click.echo(f"Reference directory not found: {reference_dir}", err=True)
        raise SystemExit(1)

    index = ChronologyIndex(reference_dir, allow_remote_metadata=False)
    payload = {
        "reference_dir": str(reference_dir),
        "entries": len(index),
        "reference_fingerprint": index.fingerprint,
        "skipped_files": list(index.skipped_files),
        "excluded_channels": index.excluded_channels,
        "species": {species: len([entry for entry in index.entries if entry.species == species]) for species in index.get_species()},
        "material_groups": {group: len([entry for entry in index.entries if entry.material_group == group]) for group in index.get_material_groups()},
        "states": {state: len([entry for entry in index.entries if entry.state == state]) for state in index.get_states()},
        "file_types": {
            file_type: len([entry for entry in index.entries if entry.file_type == file_type])
            for file_type in sorted({entry.file_type for entry in index.entries})
        },
        "missing_species": len([entry for entry in index.entries if not entry.species]),
    }

    if json_output:
        click.echo(json.dumps(payload, indent=2))
        return

    click.echo(f"Reference directory: {reference_dir}")
    click.echo(f"Reference fingerprint: {index.fingerprint}")
    for name in index.skipped_files:
        click.echo(f"Skipped unparseable reference {name}", err=True)
    for name, channel in index.excluded_channels.items():
        click.echo(f"Excluded {name} ({channel})")
    click.echo(f"Indexed entries: {payload['entries']}")
    click.echo("File types:")
    for file_type, count in payload["file_types"].items():
        click.echo(f"  {file_type}: {count}")
    click.echo("Species:")
    if payload["species"]:
        for species_name, count in payload["species"].items():
            click.echo(f"  {species_name}: {count}")
    else:
        click.echo("  (none indexed)")
    click.echo("Material groups:")
    if payload["material_groups"]:
        for material_group, count in payload["material_groups"].items():
            click.echo(f"  {material_group}: {count}")
    else:
        click.echo("  (none indexed)")
    click.echo("States:")
    for state_name, count in payload["states"].items():
        click.echo(f"  {state_name}: {count}")
    click.echo(f"Entries missing species metadata: {payload['missing_species']}")


@cli.command()
@click.argument("reference_file", type=click.Path(exists=True))
def parse(reference_file: str):
    """Parse a Tucson or measurement file and print a concise summary."""
    filepath = Path(reference_file)
    try:
        if filepath.suffix.lower() == ".crn":
            chronology = parse_crn_file(filepath)
            if chronology is None:
                click.echo("Could not parse chronology file.", err=True)
                raise SystemExit(1)
            click.echo(f"Site: {chronology.site_id}")
            click.echo(f"Species: {chronology.species or '(unknown)'}")
            click.echo(f"Years: {chronology.start_year}-{chronology.end_year}")
            click.echo(f"Depth entries: {len(chronology.sample_depth)}")
            return

        if filepath.suffix.lower() == ".rwl":
            rwl = parse_rwl_file(filepath)
            click.echo(f"File: {filepath.name}")
            click.echo(f"Series: {len(rwl.series)}")
            for series_id, series in list(rwl.series.items())[:10]:
                click.echo(f"  {series_id}: {series.start_year}-{series.end_year} ({series.length} rings)")
            if len(rwl.series) > 10:
                click.echo(f"  ... and {len(rwl.series) - 10} more series")
            for warning in rwl.warnings:
                click.echo(f"Warning: {warning}", err=True)
            return

        if filepath.name.lower().endswith(".curated.json") or filepath.name.lower().endswith(".chronology.json"):
            chronology = parse_curated_chronology_file(filepath)
            if chronology is None:
                click.echo("Could not parse curated chronology file.", err=True)
                raise SystemExit(1)
            click.echo(f"Site: {chronology.site_id}")
            click.echo(f"Species: {chronology.species or '(unknown)'}")
            click.echo(f"Material group: {chronology.material_group or '(unknown)'}")
            click.echo(f"Years: {chronology.start_year}-{chronology.end_year}")
            click.echo(f"Length: {chronology.length}")
            return

        if filepath.suffix.lower() == ".json":
            df = load_measurement_session(filepath)
        else:
            df = load_measurements_csv(filepath)
        click.echo(f"Rows: {len(df)}")
        click.echo(f"Columns: {', '.join(df.columns)}")
        click.echo(df.head(5).to_string(index=False))
    except Exception as exc:
        click.echo(f"Error parsing file: {exc}", err=True)
        raise SystemExit(1)


def _load_measurements(filepath: Path) -> np.ndarray:
    if filepath.suffix.lower() in MEASUREMENT_IMAGE_SUFFIXES:
        resolved = resolve_scan_measurement_artifact(filepath)
        if resolved is None:
            raise ValueError(
                "Scan input requires a matching .measurements.csv or measurement session exported from 'dendro measure'."
            )
        filepath = resolved
    return load_measurement_values(filepath)


def _parse_built_year_range_or_exit(raw_value: str | None) -> tuple[int, int] | None:
    try:
        return parse_built_year_range(raw_value)
    except ValueError as exc:
        click.echo(f"Error: {exc}", err=True)
        raise SystemExit(1)


def _parse_code_filter(raw_value: str | None) -> list[str] | None:
    if raw_value is None:
        return None
    codes = list(dict.fromkeys(code.strip().upper() for code in raw_value.split(",") if code.strip()))
    if not codes:
        raise click.UsageError("Supply at least one filter code.")
    return codes


def _print_report(report: DatingReport):
    click.echo("=" * 60)
    click.echo("ASSISTED DATING REPORT")
    click.echo("=" * 60)
    click.echo(f"Sample: {report.sample_name}")
    click.echo(f"Rings: {report.sample_length}")
    click.echo(f"Status: {report.status.upper()}")
    click.echo(f"Chosen input orientation: {report.chosen_orientation}")
    click.echo(f"Policy: {report.policy_version}")
    click.echo()

    if report.material_inference:
        material_inference = report.material_inference
        click.echo("Material inference:")
        click.echo(f"  Status: {material_inference['status'].upper()}")
        click.echo(f"  Support: {material_inference['support_status']}")
        if material_inference.get("recommended_material"):
            click.echo(
                "  Recommended: "
                + material_group_display_name(material_inference["recommended_material"])
            )
        top_materials = material_inference.get("material_candidates", [])[:3]
        for index, candidate in enumerate(top_materials, start=1):
            click.echo(
                f"  {index}. {candidate['display_name']} "
                f"score={candidate['score']:.3f} "
                f"support={candidate['support_status']}"
            )
        click.echo()

    if report.best_candidate is None:
        click.echo("No candidate alignments were produced.")
    else:
        best = report.best_candidate
        if report.status == "recommended":
            label = "Recommended possible felling year" if report.bark_edge else "Recommended outer-ring year"
        else:
            label = "Top candidate outer-ring year"
        click.echo(f"{label}: {best.outer_ring_year}")
        click.echo(
            f"Reference: {best.reference_name} "
            f"({best.reference_species or 'unknown species'}, {best.reference_state or 'unknown state'})"
        )
        click.echo(f"Correlation: {best.correlation:.3f}")
        click.echo(f"T-value: {best.t_value:.2f}")
        click.echo(f"Composite score: {best.composite_score:.3f}")
        click.echo()

    if report.warnings:
        click.echo("Warnings:")
        for warning in report.warnings:
            click.echo(f"  - {warning}")
        click.echo()

    if report.candidates:
        click.echo("Ranked candidates:")
        for index, candidate in enumerate(report.candidates, 1):
            click.echo(
                f"{index}. {candidate.reference_name} "
                f"[{candidate.reference_species or 'unknown'} {candidate.reference_state or '??'} {candidate.reference_material_group or 'unknown'}] "
                f"outer={candidate.outer_ring_year} "
                f"score={candidate.composite_score:.3f} "
                f"r={candidate.correlation:.3f} "
                f"t={candidate.t_value:.2f}"
            )


def _print_material_inference(report):
    click.echo("=" * 60)
    click.echo("MATERIAL INFERENCE REPORT")
    click.echo("=" * 60)
    click.echo(f"Status: {report.status.upper()}")
    if report.context_profile is not None:
        click.echo(f"Profile: {report.context_profile.profile_id} v{report.context_profile.version}")
    if report.recommended_material:
        click.echo("Recommended material: " + material_group_display_name(report.recommended_material))
    click.echo(f"Support status: {report.support_status}")
    click.echo()

    if report.warnings:
        click.echo("Warnings:")
        for warning in report.warnings:
            click.echo(f"  - {warning}")
        click.echo()

    if report.candidates:
        click.echo("Ranked material groups:")
        for index, candidate in enumerate(report.candidates, start=1):
            click.echo(
                f"{index}. {candidate.display_name} "
                f"score={candidate.score:.3f} "
                f"support={candidate.support_status} "
                f"best_outer={candidate.best_outer_ring_year or 'n/a'}"
            )


def _cross_verify_payload(reports: list[DatingReport]) -> dict:
    best_years = [
        report.best_candidate.outer_ring_year
        if report.status == "recommended" and report.best_candidate is not None
        else None
        for report in reports
    ]
    comparable = [year for year in best_years if year is not None]
    agreement = bool(
        len(reports) >= 2
        and len(comparable) == len(reports)
        and len(set(comparable)) == 1
    )
    return {
        "policy_version": reports[0].policy_version if reports else "",
        "samples": [report.to_dict() for report in reports],
        "summary": {
            "statuses": [report.status for report in reports],
            "best_outer_ring_years": best_years,
            "agreement": agreement,
            "comparison_count": len(comparable),
            "comparison_complete": bool(len(reports) >= 2 and len(comparable) == len(reports)),
            "agreement_basis": "all samples are recommended for the same outer-ring year",
        },
    }


def _print_cross_verify(payload: dict):
    click.echo("=" * 60)
    click.echo("CROSS-VERIFICATION SUMMARY")
    click.echo("=" * 60)
    for sample in payload["samples"]:
        best = sample.get("best_candidate")
        top_year = best["outer_ring_year"] if best else "n/a"
        click.echo(f"{sample['sample']['name']}: {sample['status']} (top outer-ring year: {top_year})")
    summary = payload["summary"]
    click.echo(
        f"Comparable recommended results: {summary['comparison_count']}/{len(payload['samples'])}"
    )
    click.echo(f"Agreement: {summary['agreement']}")


def _generate_plots(report: DatingReport, matcher: CrossdateMatcher, sample_values: np.ndarray, output_path: Path):
    from ..crossdating.detrend import DetrendMethod
    from ..visualization.plots import save_diagnostic_plots

    best = report.best_candidate
    if best is None:
        return

    entry = next((entry for entry in matcher.index.entries if entry.site_id == best.reference_id and entry.file_type == best.reference_file_type), None)
    if entry is None or entry.master is None:
        return

    if report.chosen_orientation == "bark_to_pith":
        sample_values = sample_values[::-1]

    # Plot the conditioned sample and reference the matcher correlated, so the
    # overlay agrees with the statistics reported beside it.
    detrend_method = DetrendMethod(report.detrend_method)
    sample_std = condition_sample(sample_values, detrend_method)
    min_overlap = int(report.diagnostics.get("min_overlap", 30))
    era_start = report.diagnostics.get("era_start")
    era_end = report.diagnostics.get("era_end")
    min_position = (
        int(era_start) - len(sample_std) + 1
        if era_start is not None
        else None
    )
    max_position = (
        int(era_end) - len(sample_std) + 1
        if era_end is not None
        else None
    )
    correlations = sliding_correlation(
        sample_std,
        scored_reference(entry, detrend_method),
        entry.master_start_year,
        min_overlap=min_overlap,
        min_position=min_position,
        max_position=max_position,
    )

    save_diagnostic_plots(
        report=report,
        sample=sample_std,
        reference=scored_reference(entry, detrend_method),
        reference_start_year=entry.master_start_year,
        output_path=output_path,
        all_correlations=correlations,
    )


def _json_safe(value):
    """Replace non-finite floating point values with JSON null recursively."""
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (float, np.floating)):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, np.integer):
        return int(value)
    return value


def _json_dumps(payload: object) -> str:
    return json.dumps(_json_safe(payload), indent=2, allow_nan=False)


cli.add_command(date)
cli.add_command(date_building_command)
cli.add_command(compare_radii_command)
cli.add_command(bank_group)
cli.add_command(audit_date)
cli.add_command(date_coeval)
cli.add_command(validate_suite)
cli.add_command(workbench)


def main():
    cli()


if __name__ == "__main__":
    main()
