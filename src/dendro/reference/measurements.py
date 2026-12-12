"""Validation and loading for user-provided ring-width measurements."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .tucson_parser import load_measurement_session, load_measurements_csv


def _validated_widths(values: object, *, allow_gaps: bool, source: Path) -> np.ndarray:
    """Convert a width sequence to floats while keeping explicit CSV gaps."""
    try:
        widths = np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid ring widths in {source}: expected numeric values") from exc

    if widths.ndim != 1 or widths.size == 0:
        raise ValueError(f"Invalid ring widths in {source}: expected a non-empty one-dimensional series")

    missing = np.isnan(widths)
    if np.isinf(widths).any():
        raise ValueError(f"Invalid ring widths in {source}: values must be finite")
    if (widths[~missing] < 0).any():
        bad_index = int(np.flatnonzero((widths < 0) & ~missing)[0])
        raise ValueError(
            f"Invalid ring width at position {bad_index + 1} in {source}: widths cannot be negative"
        )
    if not allow_gaps and missing.any():
        bad_index = int(np.flatnonzero(missing)[0])
        raise ValueError(
            f"Invalid ring width at position {bad_index + 1} in {source}: session widths must be complete"
        )
    if allow_gaps:
        if missing.all():
            raise ValueError(f"Invalid ring widths in {source}: no measured widths were supplied")
        if missing[0] or missing[-1]:
            bad_index = 0 if missing[0] else widths.size - 1
            raise ValueError(
                f"Invalid ring width at position {bad_index + 1} in {source}: "
                "leading or trailing gaps make sample boundaries uncertain"
            )
    elif not np.isfinite(widths).all():
        raise ValueError(f"Invalid ring widths in {source}: values must be finite")

    return widths


def load_measurement_values(filepath: str | Path) -> np.ndarray:
    """Load oldest-to-newest widths and validate their positions and values.

    CSV rows with an explicit ring index and empty interior width preserve a
    missing ring as ``NaN``. Coordinates must stay ordered and consecutive.
    Saved measurement sessions are expected to contain complete, canonical
    oldest-to-newest widths.
    """
    path = Path(filepath)
    suffix = path.suffix.lower()
    if suffix == ".json":
        frame = load_measurement_session(path)
        return _validated_widths(frame["width"].to_numpy(), allow_gaps=False, source=path)
    if suffix != ".csv":
        try:
            values = np.loadtxt(path, dtype=np.float64, ndmin=1)
        except (OSError, ValueError) as exc:
            raise ValueError(f"Could not load measurement series from {path}: {exc}") from exc
        return _validated_widths(values, allow_gaps=False, source=path)

    frame = load_measurements_csv(path)
    return _validated_widths(frame["width"].to_numpy(), allow_gaps=True, source=path)


def _session_image_matches(session_path: Path, scan_path: Path) -> bool:
    """Check the source image recorded by a session when it provides one."""
    try:
        payload = json.loads(session_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Could not read measurement session {session_path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"Invalid measurement session {session_path}: expected a JSON object")

    recorded = payload.get("image_path")
    if recorded:
        recorded_name = Path(str(recorded)).name
        if recorded_name != scan_path.name:
            raise ValueError(
                f"Measurement session {session_path} belongs to {recorded_name}, not scan {scan_path.name}"
            )
    return True


def resolve_scan_measurement_artifact(filepath: str | Path) -> Path | None:
    """Find a matching saved session or CSV beside a scan.

    The default ``dendro measure scan.tif`` output is
    ``scan.measurements.csv`` plus ``scan.measurements.session.json``. The
    shorter ``scan.session.json`` name remains supported for older sessions.
    If both representations exist, their widths must agree.
    """
    scan_path = Path(filepath)
    stem = scan_path.with_suffix("")
    candidates = [
        stem.with_name(f"{stem.name}.measurements.session.json"),
        stem.with_name(f"{stem.name}.session.json"),
        stem.with_name(f"{stem.name}.measurements.csv"),
    ]
    existing = [candidate for candidate in candidates if candidate.is_file()]
    if not existing:
        return None

    valid: list[tuple[Path, np.ndarray]] = []
    for candidate in existing:
        if candidate.suffix.lower() == ".json":
            _session_image_matches(candidate, scan_path)
        widths = load_measurement_values(candidate)
        valid.append((candidate, widths))

    baseline_path, baseline = valid[0]
    for candidate, widths in valid[1:]:
        same_gaps = widths.shape == baseline.shape and np.array_equal(np.isnan(widths), np.isnan(baseline))
        same_widths = same_gaps and np.allclose(
            widths,
            baseline,
            rtol=0.0,
            atol=0.00051,
            equal_nan=True,
        )
        if not same_widths:
            raise ValueError(
                f"Conflicting measurement artifacts for {scan_path.name}: "
                f"{baseline_path.name} and {candidate.name} contain different widths"
            )
    return valid[0][0]
