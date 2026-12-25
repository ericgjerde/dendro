"""A dating result as it is stored with its sample, and what it says now.

A stored result keeps the paths behind it, so a later change of the rings shows::

    at           time of the calculation
    used         [{"series", "name", "digest", "role", "offset"}], see ``compare.Member``
    left_out     [{"series", "name", "role"}], paths that are not part of the result
    older_rings  rings of the common series before ring 1 of the reference path
    newer_rings  rings after the last ring of the reference path
    settings     what was asked: rings, species, location, years, ring count, paths left out by the user
    together     {"timbers": number, "matches": [relative dates to the other timbers], "warnings": [text]}
                 for a result of the whole building, or None
    result       the record of ``dendro.dating.report.to_dict``, changed by ``dating.py``
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from typing import Any

from ..dating.bank import FIRST_YEAR, LAST_YEAR
from ..imaging.session import utc_now
from .compare import RING_COUNTS, Combination, combine
from .dating import DatingRequest, percent, wood_name
from .meaning import common_edge_meaning
from .series import sample_series

STATUS_LABELS = {
    "recommended": "Dated",
    "placed": "Dated to within two years",
    "candidate": "Not confirmed",
    "undated": "No date",
}
WIDER = 25  # Years to add on both sides of a better year outside the search.
NAMED = 5  # Up to this many supporting timbers are named. A longer list is hard to read.
LEFT_OUT = {
    "unmatched": "It does not fit path {reference}.",
    "gap": "A gap with an unknown number of rings separates it from path {reference}.",
    "short": "It has fewer than 20 measured rings.",
    "flat": "All its rings have the same width.",
    "off": "You switched it off.",
}


def stored_dating(
    request: DatingRequest,
    result: Mapping[str, Any],
    *,
    place: tuple[float, float] | None,
    years: tuple[int, int],
    by_hand: bool,
    without: Collection[str] = (),
    together: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    rings = request.rings
    return {
        "at": utc_now(),
        "used": [
            {
                "series": item.series.key,
                "name": item.series.name,
                "digest": item.series.digest,
                "role": item.role,
                "offset": item.offset,
            }
            for item in rings.used
        ],
        "left_out": [
            {"series": item.series.key, "name": item.series.name, "role": item.role}
            for item in rings.members
            if not item.used
        ],
        "older_rings": rings.older_rings,
        "newer_rings": rings.newer_rings,
        "settings": {
            "rings": len(rings.widths),
            "species": request.species,
            "location": place and list(place),
            "year_from": years[0],
            "year_to": years[1],
            "ring_count": request.ring_count,
            "by_hand": by_hand,
            "without": sorted(without),
        },
        "together": together,
        "result": result,
    }


def view_dating(session: Mapping[str, Any], stored: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """A stored result with its meaning for the present state of the sample.

    ``stale`` says that a ring behind the result has changed. ``news`` says what
    else the result does not know yet, and ``count_in_doubt`` that the ring count
    was more certain at that time.
    """
    if not stored or "used" not in stored:
        return None
    try:
        return _view(session, stored)
    except LookupError, TypeError, ValueError, AttributeError, StopIteration:
        # Another version of the program wrote this file, or a person changed it. One such file must not
        # close the whole project, and a date can always be calculated again.
        return None


def _view(session: Mapping[str, Any], stored: Mapping[str, Any]) -> dict[str, Any]:
    series = {item.key: item for item in sample_series(session)}
    result = stored["result"]
    names = {key: item.name for key, item in series.items()}
    present = [(series.get(item["series"]), item) for item in stored["used"]]
    stale = any(now is None or now.digest != item["digest"] for now, item in present)
    ends = [(now, item["offset"]) for now, item in present if now is not None]
    rings = None if stale else combine(session, stored["settings"]["without"])
    year = result["outer_ring_year"]
    if year is not None:  # Offsets count from the last ring of the reference path.
        year -= stored["newer_rings"]
    return {
        **stored,
        "label": STATUS_LABELS[result["status"]],
        "year_text": year_text(result),
        "names": names,
        "basis": _basis(stored, names),
        "checks": _checks(stored, names),
        "company": _company(stored),
        "outside": _outside(stored),
        "likely_wood": _likely_wood(result),
        "stale": stale,
        "count_in_doubt": _change_of_count(stored, rings) < 0,
        "news": _news(session, stored, rings),
        "meaning": common_edge_meaning(session, ends, year, result["status"]) if ends else None,
    }


def year_text(result: Mapping[str, Any]) -> str:
    """The year of the last ring in one word. It shows at a glance how certain the year is."""
    year = result["outer_ring_year"]
    if year is None:
        return "No date"
    return {"recommended": f"{year}", "placed": f"{year} ± 2"}.get(result["status"], f"{year}?")


def ring_count_by_hand(dating: Mapping[str, Any] | None) -> str | None:
    """What the user said about the ring count. It holds until a ring changes."""
    if not dating or dating["stale"] or not dating["settings"]["by_hand"]:
        return None
    return dating["settings"]["ring_count"]


def has_count_error(result: Mapping[str, Any]) -> bool:
    """Whether a ring inside the series is probably missing or false.

    The years of the rings before such a place are not those that the count gives.
    """
    first, last, rings = (
        result["sample"]["first_ring_year"],
        result["outer_ring_year"],
        result["sample"]["rings"],
    )
    if last is None or first != last - rings + 1:
        return True
    return any(check["kind"] in ("missing", "extra") for check in result["rings_to_check"])


def confirmed_years(dating: Mapping[str, Any] | None) -> dict[str, int]:
    """Year of the last ring of each series that has a certain year for every ring.

    This needs a recommended date and a ring count without a likely error. A path
    counts when it is the reference or has the same ring count.
    """
    if not dating or dating["stale"] or dating["count_in_doubt"]:
        return {}
    result = dating["result"]
    if result["status"] != "recommended" or has_count_error(result):
        return {}
    last = result["outer_ring_year"] - dating["newer_rings"]
    return {
        item["series"]: last + item["offset"]
        for item in dating["used"]
        if item["role"] in ("reference", "agree")
    }


def relative_date(match: Mapping[str, Any]) -> str:
    """Say how the last measured rings of two timbers lie."""
    first, second, years = match["first"], match["second"], match["offset"]
    perhaps = "" if match["probability"] >= 0.99 else "probably "
    if not years:
        return f"{first} and {second} {perhaps}end in the same year."
    early, late = (first, second) if years > 0 else (second, first)
    distance = "one year" if abs(years) == 1 else f"{abs(years)} years"
    return f"{late} {perhaps}ends {distance} after {early}."


def strongest_matches(matches: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Sort matches and mark the fewest that connect all timbers. The others follow from these."""
    group: dict[str, str] = {}

    def root(name: str) -> str:
        while group.setdefault(name, name) != name:
            name = group[name]
        return name

    ordered = []
    for match in sorted(matches, key=lambda match: (-match["probability"], -match["t"])):
        first, second = root(match["first"]), root(match["second"])
        group[second] = first
        ordered.append({**match, "needed": first != second})
    return ordered


def listed(names: Sequence[str]) -> str:
    return names[0] if len(names) == 1 else f"{', '.join(names[:-1])} and {names[-1]}"


def _checks(stored: Mapping[str, Any], names: Mapping[str, str]) -> list[dict[str, Any]]:
    """The rings to look at again. ``question`` says why, ``why`` is the advice above the strip."""
    earlier = {item["series"]: item["name"] for item in stored["used"]}
    checks = []
    for check in stored["result"]["rings_to_check"]:
        first, last, count = check["from_ring"], check["to_ring"], check["count"]
        rings = f"ring {first}" if first == last else f"rings {first} to {last}"
        if len(earlier) > 1:
            rings += f" of path {names.get(check['series'], earlier[check['series']])}"
        if check["kind"] == "missing":
            what = "A ring" if count == 1 else f"About {count} rings"
            question = f"{what} may be missing near {rings}"
            more = "one more ring" if count == 1 else f"about {count} more rings"
            why = f"The date fits better with {more} here. Look for a ring without a mark, or an absent ring."
        elif check["kind"] == "extra":
            what = "One mark" if count == 1 else f"About {count} marks"
            question = f"{what} may be too many near {rings}"
            fewer = "one ring" if count == 1 else f"about {count} rings"
            why = f"The date fits better with {fewer} less here. Look for a mark that is not a ring boundary."
        else:
            question = f"Count {rings} again"
            why = (
                "The comparison cannot show whether the number of rings here is right. "
                "Count them again on the strip and on the wood."
            )
        checks.append({**check, "question": question, "why": why})
    return checks


def _company(stored: Mapping[str, Any]) -> dict[str, Any] | None:
    """What the other timbers say, when the sample was dated together with them."""
    together, result = stored["together"], stored["result"]
    if not together:
        return None
    others = together["timbers"] - 1
    sentences = [
        f"Dated together with {'one other timber' if others == 1 else f'{others} other timbers'} of the building."
    ]
    if (supporters := result.get("supported_by")) and result["status"] != "undated":
        one = len(supporters) == 1
        who = listed(supporters) if len(supporters) <= NAMED else f"{len(supporters)} of them"
        sentences.append(f"{who} {'supports' if one else 'support'} this date.")
    if alone := result.get("alone"):
        sentences.append(
            f"Alone, this sample gives {alone['year']} with a probability of {percent(alone['probability'])}."
            if alone["probability"] >= 0.5
            else "Alone, this sample has no date."
        )
    matches = [
        {**match, "text": relative_date(match)}
        for match in sorted(together["matches"], key=lambda match: (-match["probability"], -match["t"]))
    ]
    # A timber without a match gets no support from the others, so their warnings do not concern it.
    warnings = together.get("warnings", []) if matches else []
    return {"sentences": sentences, "matches": matches, "warnings": warnings}


def _outside(stored: Mapping[str, Any]) -> dict[str, Any] | None:
    """A better year outside the searched years, and wider years that include it."""
    found, settings = stored["result"]["outside_search"], stored["settings"]
    if not found or found["probability"] < 0.05:
        return None
    year = found["year"]
    return {
        **found,
        "text": f"The last ring may have grown outside the years that were searched "
        f"(probability {percent(found['probability'])}). The best year there is {year}.",
        "year_from": min(settings["year_from"], max(FIRST_YEAR, (year - WIDER) // 10 * 10)),
        "year_to": max(settings["year_to"], min(LAST_YEAR, -((-year - WIDER) // 10) * 10)),
    }


def _likely_wood(result: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The species whose references fit best, when the user did not name a single one."""
    if result["status"] == "undated":
        return []
    return [
        {"name": wood_name(item["species"]), "probability": item["probability"]}
        for item in result["likely_species"]
        if item["probability"] >= 0.05
    ]


def _basis(stored: Mapping[str, Any], names: Mapping[str, str]) -> list[str]:
    """Which paths the result rests on, in sentences."""

    def name(item: Mapping[str, Any]) -> str:
        return names.get(item["series"], item["name"])

    used = [name(item) for item in stored["used"]]
    reference = next(name(item) for item in stored["used"] if item["role"] == "reference")
    rings = stored["settings"]["rings"]
    if len(used) == 1:
        sentences = [f"This result uses path {used[0]} with {rings} rings."]
    else:
        sentences = [
            f"This result uses the average of paths {listed(used)}, {rings} rings in all.",
            f"Ring numbers are those of path {reference}, unless another path is named.",
        ]
    for item in stored["left_out"]:
        reason = LEFT_OUT[item["role"]].format(reference=reference)
        sentences.append(f"Path {name(item)} is left out. {reason}")
    return sentences


def _change_of_count(stored: Mapping[str, Any], now: Combination | None) -> int:
    """Whether the ring count is more certain (above 0) or less certain (below 0) than in the result.

    What the user said about it holds until a ring changes.
    """
    if now is None or stored["settings"]["by_hand"]:
        return 0
    return RING_COUNTS.index(now.ring_count) - RING_COUNTS.index(stored["settings"]["ring_count"])


def _news(session: Mapping[str, Any], stored: Mapping[str, Any], now: Combination | None) -> str:
    if now is None:
        return ""
    before = {item["series"] for item in stored["used"]}
    added = [item.series.name for item in now.used if item.series.key not in before]
    if added:
        one = len(added) == 1
        return (
            f"Path{'' if one else 's'} {listed(added)} {'is' if one else 'are'} not part of this result yet."
        )
    if change := _change_of_count(stored, now):
        return (
            f"The ring count is {'more' if change > 0 else 'less'} certain now than when this result was "
            "calculated."
        )
    if (session["sample"]["wood"] or None) != stored["settings"]["species"]:
        return "The kind of wood has changed since this result was calculated."
    return ""
