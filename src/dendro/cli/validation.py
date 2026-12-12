"""Commands for running local known-date validation suites."""

from __future__ import annotations

import json
from pathlib import Path

import click

from ..validation.runner import (
    DEFAULT_ERA_END,
    DEFAULT_ERA_START,
    VALID_TRACKS,
    run_local_validation_suite,
)


@click.command("validate-suite")
@click.argument("suite_path", type=click.Path(exists=True, path_type=Path))
@click.option(
    "--reference",
    "reference_dir",
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    default=Path("data/reference"),
    show_default=True,
    help="Directory containing indexed reference chronologies.",
)
@click.option(
    "--output",
    type=click.Path(path_type=Path),
    default=None,
    help="Write the complete JSON report to this path.",
)
@click.option("--json", "json_output", is_flag=True, help="Print the complete JSON report.")
@click.option(
    "--measurement-only",
    is_flag=True,
    help="Run only the exported measurement CSV track. This does not validate the scan or saved session.",
)
@click.option(
    "--era-start",
    type=int,
    default=DEFAULT_ERA_START,
    show_default=True,
    help="Fixed earliest candidate year for every case.",
)
@click.option(
    "--era-end",
    type=int,
    default=DEFAULT_ERA_END,
    show_default=True,
    help="Fixed latest candidate year for every case.",
)
@click.option(
    "--top",
    "top_n",
    type=click.IntRange(min=1),
    default=10,
    show_default=True,
    help="Maximum dating candidates to retain.",
)
def validate_suite(
    suite_path: Path,
    reference_dir: Path,
    output: Path | None,
    json_output: bool,
    measurement_only: bool,
    era_start: int,
    era_end: int,
    top_n: int,
) -> None:
    """Run every required case in a local known-date validation suite."""
    tracks = ("csv",) if measurement_only else VALID_TRACKS
    try:
        payload = run_local_validation_suite(
            suite_path,
            reference_dir,
            era_start=era_start,
            era_end=era_end,
            tracks=tracks,
            top_n=top_n,
        )
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        raise click.ClickException(str(exc)) from exc

    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    if json_output:
        click.echo(json.dumps(payload, indent=2, allow_nan=False))
    else:
        summary = payload["summary"]
        click.echo(f"Validation suite: {payload['suite']['name']}")
        click.echo(f"Cases passed: {summary['passed']}/{summary['case_count']}")
        click.echo(f"Fixed search era: {era_start}–{era_end}")
        click.echo(f"Tracks: {', '.join(tracks)}")
        for case in payload["cases"]:
            click.echo(f"  [{case['status'].upper()}] {case['label']}")
            for error in case["errors"]:
                click.echo(f"    {error}")
            for track, result in case["tracks"].items():
                if "evaluation" in result:
                    evaluation = result["evaluation"]
                    year = evaluation.get("candidate_outer_ring_year")
                    click.echo(
                        f"    {track}: {result['status']} (outer ring {year if year is not None else 'n/a'})"
                    )
                elif result.get("error"):
                    click.echo(f"    {track}: {result['error']}")
        if output is not None:
            click.echo(f"JSON report: {output}")

    if payload["summary"]["failed"]:
        raise click.exceptions.Exit(1)
