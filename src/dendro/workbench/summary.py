"""What the pages and the report say about a sample."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from .contract import STATUS_LABELS
from .meaning import outer_ring_meaning
from .series import (
    Series,
    compare_paths,
    count_kinds,
    find_series,
    mean_width,
    path_series,
    ring_count_status,
    sample_series,
    sapwood_rings,
)


def describe_sample(
    session: Mapping[str, Any], stored_dating: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    """Rings, edge meaning and open points, computed from a saved session."""
    comparisons = compare_paths(session)
    paths = {}
    for path in session["paths"]:
        paths[path["id"]] = {
            "ring_count": ring_count_status(session, path["id"], comparisons),
            "series": [_describe_series(path, series) for series in path_series(session, path)],
        }
    default = default_series(session, comparisons)
    return {
        "paths": paths,
        "comparisons": comparisons,
        "default_series": default.key if default else None,
        "open_points": open_points(session, comparisons),
        "dating": view_dating(session, stored_dating, comparisons),
    }


def _describe_series(path: Mapping[str, Any], series: Series) -> dict[str, Any]:
    return {
        "key": series.key,
        "name": series.name,
        "rings": len(series.rings),
        **count_kinds(series),
        "mean_width_mm": mean_width(series),
        "sapwood_rings": sapwood_rings(path, series),
        "unfinished_ring": series.unfinished_ring is not None,
        "meaning": outer_ring_meaning(path, series),
    }


def default_series(
    session: Mapping[str, Any], comparisons: Sequence[Mapping[str, Any]] | None = None
) -> Series | None:
    """The best series to date: a checked count first, then the most rings."""
    rank = {"verified": 2, "reviewed": 1, "automatic": 0}
    return max(
        sample_series(session),
        key=lambda item: (rank[ring_count_status(session, item.path_id, comparisons)], len(item.rings)),
        default=None,
    )


def view_dating(
    session: Mapping[str, Any],
    stored: Mapping[str, Any] | None,
    comparisons: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any] | None:
    """A stored dating result with its meaning for the present state of the sample."""
    if not stored:
        return None
    series = find_series(session, stored["series"])
    result = stored["result"]
    view = {
        **stored,
        "label": STATUS_LABELS.get(result["status"], "No date"),
        "stale": series is None or series.digest != stored["digest"],
        "series_name": series.name if series else None,
        "meaning": None,
        "ring_count_now": None,
    }
    if series:
        path = next(item for item in session["paths"] if item["id"] == series.path_id)
        view["meaning"] = outer_ring_meaning(path, series, result["outer_ring_year"], result["status"])
        view["ring_count_now"] = ring_count_status(session, path["id"], comparisons)
    return view


def scale_text(scale: Mapping[str, Any]) -> str:
    if scale["dpi"] is None:
        return "Not set"
    source = {
        "metadata": "read from the scan file",
        "entered": "entered by hand",
        "imported": "taken from an older session",
        "unknown": "source not known",
    }.get(scale["source"])
    if scale["source"] == "calibrated" and scale["calibration"]:
        source = f"calibrated from two points {scale['calibration']['distance_mm']:g} mm apart"
    return f"{scale['dpi']:g} DPI, {source or 'calibrated'}, {'confirmed' if scale['confirmed'] else 'not confirmed'}"


def scale_disagreement(scale: Mapping[str, Any]) -> str:
    dpi, stated = scale["dpi"], scale["metadata_dpi"]
    if not dpi or not stated or abs(dpi / stated - 1) <= 0.01:
        return ""
    return (
        f"The scan file says {stated:g} DPI, but {dpi:g} DPI is used. "
        f"If the file is right, every width is wrong by a factor of {max(dpi, stated) / min(dpi, stated):.2f}."
    )


def open_points(session: Mapping[str, Any], comparisons: Sequence[Mapping[str, Any]]) -> list[dict[str, str]]:
    """Everything a careful reader should know before trusting the widths."""
    points = []

    def add(step: str, text: str, path_id: str = "") -> None:
        points.append({"step": step, "text": text, "path": path_id})

    if session["scan"]["binding"] == "unverified":
        add(
            "scale",
            "The marks come from an older session that did not identify its scan. Check that they match.",
        )
    scale = session["scale"]
    if scale["dpi"] is None:
        add("scale", "The scale is not set, so there are no widths yet.")
    elif not scale["confirmed"]:
        add("scale", "The scale is not confirmed. Every width depends on it.")
    if disagreement := scale_disagreement(scale):
        add("scale", disagreement)
    if not session["paths"]:
        add("path", "There is no measuring path yet.")
    for path in session["paths"]:
        name, path_id = path["name"], path["id"]
        if not path["direction_confirmed"]:
            add("path", f"Path {name}: nobody confirmed which end is the pith side.", path_id)
        if len(path["boundaries"]) < 2:
            add("rings", f"Path {name} has no measured rings yet.", path_id)
            continue
        if not path["reviewed"]:
            add("rings", f"Path {name}: nobody confirmed that every ring was checked.", path_id)
        uncertain = sum(mark["uncertain"] for mark in path["boundaries"])
        if uncertain:
            marks = "one ring mark is" if uncertain == 1 else f"{uncertain} ring marks are"
            add("rings", f"Path {name}: {marks} uncertain.", path_id)
        if any(gap["rings"] is None for gap in path["gaps"]):
            add(
                "rings",
                f"Path {name} has a gap with an unknown number of rings. The rings on its two sides are "
                "separate series.",
                path_id,
            )
        if path["edge"]["outer_edge"] == "unknown":
            add("edge", f"Path {name}: the outer edge is not recorded.", path_id)
    names = {path["id"]: path["name"] for path in session["paths"]}
    for item in comparisons:
        if not item["agrees"]:
            add("compare", f"Paths {names[item['a']]} and {names[item['b']]}: {item['text']}")
    return points
