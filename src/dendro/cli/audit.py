"""Diagnostic command for experimental, search-wide checks."""

import json
from pathlib import Path

import click

from ..crossdating.audit import audit_date as run_audit
from ..crossdating.matcher import CrossdateMatcher
from ..reference.measurements import load_measurement_values


@click.command("audit-date")
@click.argument("measurement", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option(
    "--reference",
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    default=Path("data/reference"),
    show_default=True,
)
@click.option("--era-start", type=int, default=1600, show_default=True)
@click.option("--era-end", type=int, default=1900, show_default=True)
@click.option("--species", help="Comma-separated species codes. Uses the dating fallback policy.")
@click.option("--states", help="Comma-separated reference states.")
@click.option(
    "--orientation",
    type=click.Choice(["auto", "oldest_to_newest", "bark_to_pith"]),
    default="auto",
    show_default=True,
)
@click.option(
    "--trials",
    type=click.IntRange(0, 9999),
    default=99,
    show_default=True,
    help="Number of repeated searches. Zero skips shuffling.",
)
@click.option("--block-size", type=click.IntRange(min=1), default=5, show_default=True)
@click.option("--seed", type=click.IntRange(min=0), default=421, show_default=True)
def audit_date(
    measurement: Path,
    reference: Path,
    species: str | None,
    states: str | None,
    **kwargs,
):
    """Emit a date and experimental diagnostics as JSON. Accepts CSV, session or text widths."""

    def codes(raw: str | None) -> list[str] | None:
        if raw is None:
            return None
        result = [value.strip().upper() for value in raw.split(",") if value.strip()]
        if not result:
            raise click.UsageError("A filter must include at least one code.")
        return result

    try:
        matcher = CrossdateMatcher(reference_dir=reference)
        if not len(matcher.index):
            raise ValueError("No reference chronologies found.")
        payload = run_audit(
            matcher,
            load_measurement_values(measurement),
            sample_name=measurement.stem,
            species_filter=codes(species),
            state_filter=codes(states),
            **kwargs,
        )
        click.echo(json.dumps(payload, indent=2, allow_nan=False))
    except (ValueError, OSError) as exc:
        raise click.ClickException(str(exc)) from exc
