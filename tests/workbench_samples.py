"""Small measured samples for the tests of the workbench."""

from __future__ import annotations

import numpy as np

from dendro.imaging.session import new_path, new_session, validate_session


def session_with(*paths: dict, dpi: float | None = 254.0, name: str = "Beam", wood: str = "") -> dict:
    """A session on a scan of 2000 x 1000 pixels. At 254 DPI ten pixels are one millimeter."""
    session = new_session(
        sample_id="beam",
        name=name,
        scan={"file_name": "beam.tif", "sha256": "a" * 64, "width": 2000, "height": 1000, "bits": 16, "channels": 1},
        metadata_dpi=dpi,
    )
    session["sample"]["wood"] = wood
    return validate_session({**session, "paths": list(paths)})


def path_with(positions, *, path_id="a", gaps=(), reviewed=True, **values) -> dict:
    """A straight path with a mark at each position. Each path has its own row of the scan."""
    marks = [item if isinstance(item, dict) else {"position_px": item} for item in positions]
    row = 100 + 50 * (ord(path_id) - ord("a"))
    path = new_path(path_id, path_id.upper(), [[0, row], [1900, row]])
    review = {"reviewed": reviewed, "last_rings_checked": reviewed}
    return {**path, "boundaries": marks, "gaps": list(gaps), **review, **values}


def positions_of(widths_mm: np.ndarray, start: float = 5.0) -> list[float]:
    """Marks for rings of these widths, on a scan with 254 DPI."""
    return [round(float(value), 3) for value in start + np.concatenate([[0], np.cumsum(widths_mm * 10)])]


def pattern(count: int, seed: int = 1) -> np.ndarray:
    """Ring widths without any climate signal."""
    return np.round(np.random.default_rng(seed).uniform(0.4, 1.6, count), 2)
