"""What the outermost ring says about the year in which the tree was cut.

Only a confirmed bark edge gives a cutting date. Every other edge gives a year
before which the tree was not cut.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from .series import Series, sapwood_rings, unmarked_wood_px, unmeasured_outside

BUILDING_NOTE = (
    "A cutting date is not a building date. "
    "Builders often used fresh timber, but they also stored and reused it."
)

OPEN_END = (
    "There is wood between the last mark and the end of the path, and it can be one more ring. "
    "Until this is clear, the date is not a cutting date."
)


def outer_ring_meaning(
    path: Mapping[str, Any], series: Series, year: int | None = None, status: str = "undated"
) -> dict[str, Any]:
    """Explain a date for the last ring of ``series``.

    ``year`` is the year of that ring and ``status`` comes from the dating
    result. ``kind`` is ``cutting_date`` or ``not_before``. ``beyond`` counts
    the rings that are known to have grown later, and ``year`` in the result is
    the year of the last one of them.
    """
    edge = path["edge"]
    unmeasured = unmeasured_outside(path)
    beyond, reasons = 0, []
    if not series.is_outermost:
        # The gap itself holds at least one ring.
        beyond = series.rings_outside + 1
        reasons.append(
            f"This part ends at a gap with an unknown number of rings. At least {_rings(beyond)} grew after it."
        )
    else:
        if absent := series.absent_outside:
            beyond += absent
            reasons.append(
                "One absent ring at the outer end has no width, but its year counts."
                if absent == 1
                else f"{absent} absent rings at the outer end have no width, but their years count."
            )
        if series.unfinished_ring:
            beyond += 1
            reasons.append(
                "The last ring is not complete. It is not measured for the date, but its year counts."
            )
        if unmeasured is None:
            reasons.append(
                "There are more rings outside the last measured ring, and their number is not known."
            )
        elif unmeasured:
            beyond += unmeasured
            reasons.append(
                f"{_rings(unmeasured).capitalize()} outside the last measured ring {_are(unmeasured)} counted."
            )
    count_known = series.is_outermost and unmeasured is not None
    # Wood between the last mark and the bark can be one more ring.
    cutting = edge["outer_edge"] == "bark" and count_known and unmarked_wood_px(path) is None
    sapwood = sapwood_rings(path, series)
    if sapwood and not cutting:
        reasons.append(
            f"The sample still has {_rings(sapwood)} of sapwood, the living outer wood of the tree."
        )

    last = None if year is None or status == "undated" else year + beyond
    if last is None:
        headline, text = _undated(edge, cutting, count_known)
    else:
        headline, text = _dated(edge, cutting, count_known, last)
        if status == "placed":
            headline = f"Cut within two years of {last}" if cutting else f"Not cut before about {last}"
            text = f"The position is certain to within two years. If {year} is the exact year of the last dated ring: {text}"
        elif status != "recommended":
            headline = f"Possible date: {headline[0].lower()}{headline[1:]}"
            text = f"The year {year} is not confirmed. If it is correct: {text}"
    return {
        "kind": "cutting_date" if cutting else "not_before",
        "beyond": beyond,
        "year": last,
        "headline": headline,
        "text": text,
        "reasons": reasons,
    }


def common_edge_meaning(
    session: Mapping[str, Any],
    ends: Sequence[tuple[Series, int]],
    year: int | None = None,
    status: str = "undated",
) -> dict[str, Any]:
    """Explain a date for the last ring of all paths together.

    ``ends`` holds each series with its last ring, counted from one common ring,
    and ``year`` is the year of that ring. The path that shows the latest ring
    decides, also when this ring has no width. At the same ring, a path with a
    cutting date goes before the others, and then one that shows whether the
    last ring is complete. If two paths disagree about that, it is not known.
    """
    paths = {path["id"]: path for path in session["paths"]}
    order = ("unknown", "none", "waney", "bark")
    found, says = [], {}
    for series, end in ends:
        path = paths[series.path_id]
        edge = path["edge"]["outer_edge"] if series.is_outermost else "unknown"
        # Rings that nobody can count are at least one.
        uncounted = series.is_outermost and unmeasured_outside(path) is None
        meaning = outer_ring_meaning(path, series, None if year is None else year + end, status)
        cutting, complete = meaning["kind"] == "cutting_date", path["edge"]["last_ring_complete"]
        rank = (end + meaning["beyond"] + uncounted, cutting, order.index(edge), complete != "unknown", end)
        found.append((rank, series, meaning, edge in ("bark", "waney") and not uncounted))
        if cutting:
            says.setdefault((rank[0], complete), series.name)
    ((last, cutting, *_), chosen, meaning, _) = max(found, key=lambda item: item[0])
    if cutting and (last, "yes") in says and (last, "no") in says:
        path = paths[chosen.path_id]
        path = {**path, "edge": {**path["edge"], "last_ring_complete": "unknown"}}
        end = next(end for series, end in ends if series is chosen)
        meaning = outer_ring_meaning(path, chosen, None if year is None else year + end, status)
        meaning["reasons"].append(
            f"On path {says[last, 'yes']} the last ring is recorded as complete, and on path {says[last, 'no']} as not "
            "complete. Look at this ring on both paths."
        )
    for (end, *_), series, _, at_the_surface in found:
        if at_the_surface and end < last:
            meaning["reasons"].append(
                f"Path {series.name} reaches the outer edge too, but it ends {_rings(last - end)} before path "
                f"{chosen.name}. Check the outermost rings of both paths."
            )
    return {**meaning, "path": chosen.path_id}


def _dated(edge: Mapping[str, Any], cutting: bool, count_known: bool, last: int) -> tuple[str, str]:
    if cutting:
        if edge["last_ring_complete"] == "yes":
            return (
                f"Cut between autumn {last} and spring {last + 1}",
                f"The bark edge is confirmed and the last ring is complete. The tree was cut after the growing "
                f"season of {last} and before growth began in {last + 1}.",
            )
        if edge["last_ring_complete"] == "no":
            return (
                f"Cut during the growing season of {last}",
                f"The bark edge is confirmed and the last ring is not complete. The tree was cut in spring or "
                f"summer {last}, while it was growing.",
            )
        return (
            f"Cut in {last} or in the winter after it",
            f"The bark edge is confirmed. The tree was cut in {last}, or before growth began in {last + 1}. "
            "Record whether the last ring is complete to narrow this down.",
        )
    headline = f"Not cut before {last}"
    if not count_known:
        return headline, f"The tree was cut in {last} or later. This sample cannot say how much later."
    if edge["outer_edge"] == "bark":
        return headline, f"The tree was cut in {last} or later. {OPEN_END}"
    if edge["outer_edge"] == "waney":
        return headline, (
            f"The tree was cut in {last} or later. The rounded outer surface is there, so few or no rings are "
            f"missing and the year is probably {last} or soon after. Without bark this is not a proven cutting date."
        )
    if edge["outer_edge"] == "none":
        return headline, (
            f"The tree was cut in {last} or later. Outer wood is missing, so this sample cannot say how much later."
        )
    return headline, (
        f"The tree was cut in {last} or later. The outer edge is not recorded, so this is not a cutting date."
    )


def _undated(edge: Mapping[str, Any], cutting: bool, count_known: bool) -> tuple[str, str]:
    if cutting:
        return "The date will be a cutting date", "The last ring is directly under the bark. " + {
            "yes": "It is complete, so the tree was cut after this ring grew and before growth began in the next year.",
            "no": "It is not complete, so the tree was cut while this ring was growing.",
            "unknown": "The tree was cut in the year of this ring or in the winter after it.",
        }[edge["last_ring_complete"]]
    outer_edge = edge["outer_edge"]
    headline = "The date will be a “not before” date"
    if not count_known:
        return (
            headline,
            "The tree was cut in the year of the last dated ring or later. This sample cannot say how much later.",
        )
    if outer_edge == "bark":
        return headline, f"The bark edge is confirmed. {OPEN_END}"
    if outer_edge == "waney":
        return headline, (
            "The bark is gone, but the rounded outer surface of the tree is there. The tree was cut in the year of "
            "the last ring or later, probably soon after."
        )
    if outer_edge == "none":
        return headline, "Outer wood is missing. The tree was cut in the year of the last ring or later."
    return headline, (
        "The outer edge is not recorded yet. Until it is, a date says only that the tree was cut in the year of the "
        "last ring or later."
    )


def _rings(count: int) -> str:
    return "one ring" if count == 1 else f"{count} rings"


def _are(count: int) -> str:
    return "is" if count == 1 else "are"
