"""What the pages and the report say about a sample."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from ..dating import RadiusComparison
from ..dating.report import describe_radii
from .compare import SAME_PLACE_MM, Combination, combine, measured_rings, path_title, shift_table
from .dating import page_words
from .meaning import common_edge_meaning, outer_ring_meaning
from .results import UNREADABLE, listed, view_dating
from .series import (
    Series,
    count_kinds,
    is_reviewed,
    mean_width,
    mm_per_px,
    path_series,
    sapwood_rings,
    unmarked_wood_px,
    unmeasured_outside,
)

# Many programs write these values when they do not know the real one.
UNKNOWN_DPI = (72, 96)
# Below this resolution, narrow rings of old trees cannot be seen. A ring needs about 5 pixels.
COARSE_DPI = 600
PIXELS_PER_RING = 5

ROLES = {
    "reference": "",
    "agree": "Same ring count as path {reference}",
    "unclear": "Fits path {reference}, but the ring count is not certain",
    "differ": "Fits path {reference}, with another ring count",
    "unmatched": "Does not fit path {reference}, so it is not used",
    "gap": "Not used, because a gap with an unknown number of rings separates it from path {reference}",
    "short": "Not used, because it has fewer than 20 measured rings",
    "flat": "Not used, because all its rings have the same width",
    "off": "",
}


def describe_sample(
    session: Mapping[str, Any], stored_dating: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    """Rings, edge meaning and open points, computed from a saved session."""
    combination = combine(session)
    comparisons = describe_comparisons(session, combination)
    dating = view_dating(session, stored_dating)
    return {
        "paths": {
            path["id"]: {"series": [_describe_series(path, series) for series in path_series(session, path)]}
            for path in session["paths"]
        },
        "combined": describe_combination(session, combination),
        "comparisons": comparisons,
        "open_points": open_points(session, combination, comparisons),
        "dating": dating,
        "dating_problem": f"{UNREADABLE} Date the sample again." if stored_dating and not dating else "",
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


def describe_combination(
    session: Mapping[str, Any], combination: Combination | None
) -> dict[str, Any] | None:
    """What a date would rest on: the paths, their common ring count and the outer edge."""
    if combination is None:
        return None
    reviewed = {path["id"] for path in session["paths"] if is_reviewed(path)}
    longest = combination.reference.series
    problems = {
        "": "",
        "short": "Dating needs at least 20 measured rings. "
        f"The longest path has {measured_rings(longest.widths_mm)}.",
        "flat": "All rings have the same width, so they show no pattern to compare.",
    }
    return {
        "series": [
            {
                "key": item.series.key,
                "path": item.series.path_id,
                "name": item.series.name,
                "rings": len(item.series.rings),
                "role": item.role,
                "used": item.used,
                "note": ROLES[item.role].format(reference=longest.name),
                "reviewed": item.series.path_id in reviewed,
            }
            for item in combination.members
        ],
        "rings": len(combination.widths),
        "ring_count": combination.ring_count,
        "ring_count_note": _same_place(combination),
        "problem": problems[combination.problem],
        "meaning": common_edge_meaning(session, [(item.series, item.offset) for item in combination.used]),
    }


def _same_place(combination: Combination) -> str:
    """Why paths with the same rings do not confirm the ring count, or an empty text."""
    if not combination.same_place:
        return ""
    names = [item.series.name for item in combination.at_the_last_ring]
    return (
        f"Paths {listed(names)} show the same rings, but they end only {combination.ends_apart_mm:.0f} mm apart. "
        f"A ring that did not grow at this place is absent on {'both' if len(names) == 2 else 'all of them'}. "
        f"Draw a path to another part of the outer edge, at least {SAME_PLACE_MM:.0f} mm away. If these are cores "
        "from different sides of the tree, choose “Confirmed on two paths” in the step Date."
    )


def describe_comparisons(session: Mapping[str, Any], combination: Combination | None) -> list[dict[str, Any]]:
    """Each path against the longest one, with the sentence of the engine.

    ``open`` says that a person should look at the two paths.
    """
    if combination is None:
        return []
    series = {path_title(item.series): item.series for item in combination.members}
    keys = {name: item.key for name, item in series.items()}
    found = []
    for item in combination.comparisons:
        first, second = series[item.first], series[item.second]
        found.append(
            {
                "first": first.key,
                "second": second.key,
                "status": item.status,
                "open": item.status != "agree" or _different_ends(session, first, second, item),
                "text": page_words(describe_radii(item)),
                "offset": item.offset,
                "overlap": item.overlap,
                "correlation": None if item.correlation is None else round(item.correlation, 3),
                "t": None if item.t is None else round(item.t, 1),
                "differences": [
                    {
                        "longer": keys[place.longer],
                        "longer_rings": list(place.longer_rings),
                        "shorter": keys[place.shorter],
                        "shorter_rings": list(place.shorter_rings),
                    }
                    for place in item.differences
                ],
                "shifts": shift_table(first, second, item.offset or 0),
            }
        )
    return found


def _different_ends(
    session: Mapping[str, Any], first: Series, second: Series, item: RadiusComparison
) -> bool:
    """Whether one path ends earlier and nothing in the record of its outer edge explains it."""
    if not item.offset:
        return False
    early = second if item.offset < 0 else first
    path = next(path for path in session["paths"] if path["id"] == early.path_id)
    unmeasured = unmeasured_outside(path)
    if path["edge"]["outer_edge"] == "none" or unmeasured is None:
        return False
    return early.is_outermost and early.absent_outside + unmeasured < abs(item.offset)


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
    """What to say when the file names another resolution. The step Scale uses the same rule."""
    dpi, stated = scale["dpi"], scale["metadata_dpi"]
    if not dpi or not stated or abs(dpi / stated - 1) <= 0.01:
        return ""
    if scale["source"] == "calibrated" and any(abs(stated - usual) < 1 for usual in UNKNOWN_DPI):
        return ""
    return (
        f"The scan file says {stated:g} DPI, but {dpi:g} DPI is used. "
        f"If the file is right, every width is wrong by a factor of {max(dpi, stated) / min(dpi, stated):.2f}."
    )


def coarse_scan(scale: Mapping[str, Any]) -> str:
    """What a scan of few pixels cannot show. The step Scale uses the same rule."""
    if not scale["dpi"] or scale["dpi"] >= COARSE_DPI:
        return ""
    width = PIXELS_PER_RING * 25.4 / scale["dpi"]
    return f"The scan is coarse. Rings narrower than {width:.1f} mm are easily missed on it."


def expected_errors(path: Mapping[str, Any]) -> str:
    """The errors that the ring detector expects in its own marks, in words. They are calibrated."""
    detection = path["detection"] or {}
    expected = detection.get("expected_errors")
    if expected is None or detection.get("swapped"):  # The number belongs to the other direction.
        return ""
    if expected < 1:
        return "less than one wrong or missed mark"
    count = int(expected + 0.5)
    return f"about {count} wrong or missed {'mark' if count == 1 else 'marks'}"


def open_points(
    session: Mapping[str, Any],
    combination: Combination | None,
    comparisons: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Everything a careful reader should know before trusting the widths."""
    points = []

    def add(step: str, text: str, path_id: str = "", **values: Any) -> None:
        points.append({"step": step, "text": text, "path": path_id, **values})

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
    if coarse := coarse_scan(scale):
        add("scale", coarse)
    if not session["paths"]:
        add("path", "There is no measuring path yet.")
    for path in session["paths"]:
        name, path_id = path["name"], path["id"]
        if not path["direction_confirmed"]:
            detection = path["detection"] or {}
            doubt = detection.get("direction_agrees") is False and not detection.get("swapped")
            add(
                "path",
                f"Path {name}: the rings look as if the pith side and the bark side are swapped. Check both ends."
                if doubt
                else f"Path {name}: nobody confirmed which end is the pith side.",
                path_id,
            )
        if len(path["boundaries"]) < 2:
            add("rings", f"Path {name} has no measured rings yet.", path_id)
            continue
        if not path["reviewed"]:
            errors = expected_errors(path)
            add(
                "rings",
                f"Path {name}: nobody confirmed that every ring was checked."
                f"{f' The program expects {errors} on this path.' if errors else ''}",
                path_id,
            )
        elif not path["last_rings_checked"]:
            add(
                "rings",
                f"Path {name}: nobody confirmed the last rings one by one. An error there moves the date, and the "
                "comparison with the references cannot show it.",
                path_id,
            )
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
        if scale["dpi"] and (rest := unmarked_wood_px(path)):
            add(
                "edge",
                f"Path {name} goes on for {rest * mm_per_px(session):.2f} mm after the last mark. If wood is there, "
                "the last ring is not counted yet, and the date will be one year too early. If only bark is there, "
                "end the path at the last mark.",
                path_id,
                last_ring=True,
            )
    for item in combination.members if combination else ():
        if item.role == "short" or (item.role == "reference" and combination.problem == "short"):
            add(
                "rings",
                f"Path {item.series.name} has fewer than 20 measured rings. That is too few to compare or date it.",
                item.series.path_id,
            )
    for item in comparisons:
        if item["open"]:
            add("compare", item["text"])
    return points
