"""Opt-in pooling of measurements from an independently aligned interval."""

import json
from pathlib import Path

import click

from ..analysis import analyze_sample
from ..crossdating.coeval import pool_coeval
from ..crossdating.matcher import CrossdateMatcher
from ..reference.measurements import load_measurement_values


@click.command("date-coeval")
@click.argument(
    "measurements",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    required=True,
    nargs=-1,
)
@click.option(
    "--aligned",
    is_flag=True,
    required=True,
    help="Confirm each row represents the same annual ring across all series.",
)
@click.option(
    "--reference",
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    default=Path("data/reference"),
    show_default=True,
)
@click.option("--species", required=True, help="One independently identified species code.")
@click.option("--era-start", type=int, default=1600, show_default=True)
@click.option("--era-end", type=int, default=1900, show_default=True)
def date_coeval(
    measurements: tuple[Path, ...],
    aligned: bool,
    reference: Path,
    species: str,
    era_start: int,
    era_end: int,
) -> None:
    """Experimentally date aligned replicates. Use complete, oldest-first measurements."""
    if not aligned:
        raise click.UsageError("Only use this command with independently aligned measurements.")
    if len({path.resolve() for path in measurements}) != len(measurements):
        raise click.UsageError("Repeated files cannot serve as replicate measurements.")
    code = species.strip().upper()
    if not code or "," in code:
        raise click.UsageError("Supply one known species code for all replicates.")
    try:
        rows = [load_measurement_values(path) for path in measurements]
        pooled = pool_coeval(rows)
        if len({row.tobytes() for row in rows}) != len(rows):
            raise ValueError("Duplicate widths cannot serve as independent replicate measurements.")
        matcher = CrossdateMatcher(reference_dir=reference)
        if not len(matcher.index):
            raise ValueError("No reference chronologies found.")
        report = analyze_sample(
            matcher,
            pooled,
            sample_name="aligned_replicates",
            orientation="oldest_to_newest",
            species_filter=[code],
            era_start=era_start,
            era_end=era_end,
        )
    except (ValueError, OSError) as exc:
        raise click.ClickException(str(exc)) from exc
    payload = {
        "experimental": True,
        "method": "aligned_geometric_mean_v1",
        "inputs": [path.name for path in measurements],
        "series_count": len(rows),
        "rings_per_series": len(pooled),
        "interpretation": (
            "The search assumes independently verified alignment across every row. "
            "Its recommendation policy was developed for individual series. "
            "Review the pooled date and each series separately."
        ),
        "dating": report.to_dict(),
    }
    click.echo(json.dumps(payload, indent=2, allow_nan=False))
