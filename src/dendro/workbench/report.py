"""One self-contained HTML page with everything needed to judge a result.

The page has no scripts and loads nothing, so it opens without the workbench
and prints as it stands.
"""

from __future__ import annotations

import base64
from collections.abc import Iterable, Mapping, Sequence
from datetime import datetime
from html import escape
from importlib import resources
from typing import Any

import numpy as np

from ..imaging.session import SOFTWARE
from .charts import Line, line_chart, percent, probability_chart, support_chart
from .meaning import BUILDING_NOTE, outer_ring_meaning
from .references import species_name
from .scans import jpeg
from .series import Series, path_series
from .summary import scale_text

CHART_WIDTH = 720
EDGE_WORDS = {
    "bark": "Bark edge present",
    "waney": "Waney edge: bark gone, rounded outer surface present",
    "none": "Outer wood missing",
    "unknown": "Not recorded",
}
YES_NO = {"yes": "Yes", "no": "No", "unknown": "Not recorded"}
RING_COUNT_WORDS = {
    "verified": "Confirmed on two radii",
    "reviewed": "Reviewed once by a person",
    "automatic": "Automatic, not reviewed",
}

# --------------------------------------------------------------------------
# The page


def build_report(
    *,
    project: Mapping[str, Any],
    session: Mapping[str, Any],
    scan: Mapping[str, Any],
    description: Mapping[str, Any],
    preview: np.ndarray,
) -> str:
    dating = description["dating"]
    series = [(path, item) for path in session["paths"] for item in path_series(session, path)]
    name = session["sample"]["name"]
    now = datetime.now().astimezone()
    place = project["place"]["name"]
    sections = [
        _verdict(dating),
        _edge(session, series, description),
        _scan(session, scan, preview),
        _widths(series, dating),
        _evidence(dating),
        _comparison(session, description["comparisons"]),
        _open_points(description["open_points"], dating),
        _measurements(series, dating),
        _method(session, scan, dating),
    ]
    subject = ", ".join(part for part in (project["name"], place) if part)
    return (
        "<!DOCTYPE html>\n"
        '<html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f"<title>Tree-ring report: {escape(name)}</title><style>{_style()}</style></head><body><main>"
        f"<header><h1>{escape(name)}</h1><p>Tree-ring report. {escape(subject)}. "
        f"Written on {now:%B} {now.day}, {now.year} with {escape(SOFTWARE)}.</p></header>"
        f"{''.join(section for section in sections if section)}</main></body></html>\n"
    )


def _verdict(dating: Mapping[str, Any] | None) -> str:
    if not dating:
        return _section("Result", "<p>This sample is measured. It has not been dated yet.</p>")
    result = dating["result"]
    year = result["outer_ring_year"]
    shown = str(year) if year is not None and result["status"] != "undated" else "No date"
    caption = "year of the last dated ring" if shown != "No date" else "no reliable year"
    facts = []
    if result["probability"] is not None:
        facts.append(f"Probability of exactly this year: {percent(result['probability'])}.")
    if result["placement_probability"] is not None:
        facts.append(f"Probability within two years of it: {percent(result['placement_probability'])}.")
    if result["year_range"]:
        first, last = result["year_range"]
        facts.append(
            f"With 95% probability the year is {first}."
            if first == last
            else f"With 95% probability the year is from {first} to {last}."
        )
    stale = (
        "<p><strong>The rings have changed since this date was calculated. Date the sample again.</strong></p>"
        if dating["stale"]
        else ""
    )
    next_step = (
        f"<p><strong>Next step:</strong> {escape(result['next_step'])}</p>" if result["next_step"] else ""
    )
    body = (
        f'<div class="verdict"><div class="year"><strong>{escape(shown)}</strong><span>{escape(caption)}</span></div>'
        f"<div><h3>{escape(dating['label'])}</h3>{stale}<p>{escape(result['summary'])}</p>"
        f"{f'<p>{escape(" ".join(facts))}</p>' if facts else ''}{next_step}</div></div>"
    )
    return _section("Result", body)


def _edge(
    session: Mapping[str, Any],
    series: Sequence[tuple[Mapping[str, Any], Series]],
    description: Mapping[str, Any],
) -> str:
    meaning = description["dating"]["meaning"] if description["dating"] else None
    lead = ""
    if meaning is None:
        meaning = next(
            (
                outer_ring_meaning(path, item)
                for path, item in series
                if item.key == description["default_series"]
            ),
            None,
        )
    if meaning:
        reasons = " ".join(meaning["reasons"])
        lead = (
            f"<p><strong>{escape(meaning['headline'])}.</strong> {escape(meaning['text'])}</p>"
            f"{f'<p>{escape(reasons)}</p>' if reasons else ''}<p>{escape(BUILDING_NOTE)}</p>"
        )
    rows = []
    for path in session["paths"]:
        edge = path["edge"]
        unmeasured = edge["unmeasured_outer_rings"]
        rows.append(
            [
                path["name"],
                YES_NO[edge["pith"]],
                "Marked" if path["sapwood_px"] is not None else "Not marked",
                EDGE_WORDS[edge["outer_edge"]],
                YES_NO[edge["last_ring_complete"]],
                "Number not known" if unmeasured is None else str(unmeasured),
            ]
        )
    head = [
        "Path",
        "Pith present",
        "Sapwood boundary",
        "Outer edge",
        "Last ring complete",
        "Unmeasured outer rings",
    ]
    return _section("What this says about the tree", lead + (_table(head, rows) if rows else ""))


def _scan(session: Mapping[str, Any], scan: Mapping[str, Any], preview: np.ndarray) -> str:
    width, height = scan["width"], scan["height"]
    size = max(width, height) / 46
    shapes = []
    for path in session["paths"]:
        points = " ".join(f"{x},{y}" for x, y in path["points"])
        shapes.append(
            f'<polyline class="path-edge" points="{points}"/><polyline class="path" points="{points}"/>'
        )
        labels = (
            (path["points"][0], f"{path['name']} pith side"),
            (path["points"][-1], f"{path['name']} bark side"),
        )
        for (x, y), text in labels:
            anchor = "start" if x < width * 0.15 else "end" if x > width * 0.85 else "middle"
            shapes.append(f'<circle class="path-end" cx="{x}" cy="{y}" r="{size / 4:.1f}"/>')
            shapes.append(
                f'<text x="{x}" y="{y - size * 0.6:.1f}" font-size="{size:.1f}" text-anchor="{anchor}">'
                f"{escape(text)}</text>"
            )
    image = base64.b64encode(jpeg(preview)).decode()
    figure = (
        f'<svg class="scan" viewBox="0 0 {width} {height}" role="img" aria-label="Scan with measuring paths">'
        f'<image width="{width}" height="{height}" preserveAspectRatio="none" href="data:image/jpeg;base64,{image}"/>'
        f"{''.join(shapes)}</svg>"
    )
    return _section("Scan and measuring paths", f"<figure>{figure}</figure>")


def _widths(series: Sequence[tuple[Mapping[str, Any], Series]], dating: Mapping[str, Any] | None) -> str:
    parts = []
    for _, item in series:
        last = _last_year(item, dating)
        shift = 0 if last is None else last - len(item.rings)
        points = [
            (ring.number + shift, None if ring.kind == "missing" else ring.width_mm, "")
            for ring in item.rings
        ]
        chart = line_chart(
            [Line(item.name, "s1", points)],
            width=CHART_WIDTH,
            height=190,
            x_name="Ring, counted from the pith side" if last is None else _year_word(dating),
            interactive=False,
        )
        parts.append(f"<figure><figcaption>Path {escape(item.name)}</figcaption>{chart}</figure>")
    if not parts:
        return ""
    note = "<p>Gray bands are rings without a width. Open circles are rings that are absent on this path.</p>"
    return _section("Ring widths", "".join(parts) + note)


def _evidence(dating: Mapping[str, Any] | None) -> str:
    if not dating:
        return ""
    result = dating["result"]
    parts = []
    if result["posterior"]:
        chart = probability_chart(
            result["posterior"],
            width=CHART_WIDTH,
            height=190,
            year_range=result["year_range"],
            best=result["outer_ring_year"],
        )
        parts.append(f"<figure>{chart}</figure>")
    if result["local_support"]:
        chart = support_chart(result["local_support"], width=CHART_WIDTH, height=170)
        parts.append(f"<figure>{chart}</figure>")
    if result["rings_to_check"]:
        rows = [
            [
                f"{item['from_ring']} to {item['to_ring']}",
                "A ring may be missing" if item["kind"] == "missing" else "A ring may be counted twice",
                f"{item['years'][0]} to {item['years'][1]}",
                percent(item["probability"]),
            ]
            for item in result["rings_to_check"]
        ]
        parts.append(_table(["Rings to check", "Question", "Years", "Probability"], rows))
    if result["evidence"]:
        parts.append(
            "<p>Each reference is a set of dated trees from one site. The correlation r shows how well the wide and "
            "narrow rings agree (1 is perfect). The t value also counts the number of shared years. "
            "Values above 3.5 are rarely chance.</p>"
        )
        rows = [
            [
                item["name"],
                species_name(item["species"]),
                "" if item["distance_km"] is None else f"{item['distance_km']:.0f} km",
                f"{item['correlation']:.2f}",
                f"{item['t']:.1f}",
                str(item["overlap"]),
                f"{item['first_year']} to {item['last_year']}",
            ]
            for item in result["evidence"]
        ]
        head = ["Reference site", "Species", "Distance", "r", "t", "Shared rings", "Years compared"]
        parts.append(_table(head, rows, numbers={2, 3, 4, 5}))
    if result["alternatives"]:
        others = ", ".join(
            str(item["year"])
            + (f" ({percent(item['probability'])})" if item["probability"] is not None else "")
            for item in result["alternatives"]
        )
        parts.append(f"<p>Other years that were considered: {escape(others)}.</p>")
    return _section("Evidence", "".join(parts)) if parts else ""


def _comparison(session: Mapping[str, Any], comparisons: Sequence[Mapping[str, Any]]) -> str:
    if not comparisons:
        return ""
    names = {path["id"]: path["name"] for path in session["paths"]}
    rows = [
        [
            f"{names[item['a']]} and {names[item['b']]}",
            "" if item["correlation"] is None else f"{item['correlation']:.2f}",
            "" if item["t"] is None else f"{item['t']:.1f}",
            str(item["overlap"]),
            item["text"],
        ]
        for item in comparisons
    ]
    return _section(
        "Radii compared", _table(["Paths", "r", "t", "Shared rings", "Finding"], rows, numbers={1, 2, 3})
    )


def _open_points(points: Sequence[Mapping[str, str]], dating: Mapping[str, Any] | None) -> str:
    texts = [item["text"] for item in points]
    if dating:
        texts += dating["result"]["warnings"]
    if not texts:
        return ""
    return _section("Points to know", f"<ul>{''.join(f'<li>{escape(text)}</li>' for text in texts)}</ul>")


def _measurements(
    series: Sequence[tuple[Mapping[str, Any], Series]], dating: Mapping[str, Any] | None
) -> str:
    parts = []
    for path, item in series:
        last = _last_year(item, dating)
        shift = 0 if last is None else last - len(item.rings)
        rows: dict[int, list[str]] = {}
        for ring in item.rings:
            number = ring.number + shift
            # Years fill rows 1770 to 1779. Ring numbers fill rows 1 to 10.
            row = number // 10 * 10 if last is not None else (number - 1) // 10 * 10 + 1
            text = {"missing": "no width", "absent": "absent"}.get(ring.kind, f"{ring.width_mm:.2f}")
            rows.setdefault(row, [""] * 10)[number - row] = f"{text}?" if ring.uncertain else text
        head = ["Year" if last is not None else "Ring", *(f"+{index}" for index in range(10))]
        extra = ""
        if item.unfinished_ring:
            width = f"{item.unfinished_ring.width_mm:.2f} mm"
            extra = f"<p>The last ring is not complete. It measures {width} and is not listed.</p>"
        table = _table(head, [[str(row), *cells] for row, cells in rows.items()], numbers=set(range(1, 11)))
        parts.append(f"<h3>Path {escape(item.name)}, {len(item.rings)} rings</h3>{table}{extra}")
    if not parts:
        return ""
    note = (
        "<p>Widths are in millimeters, oldest ring first. "
        "A question mark follows a width with an uncertain mark.</p>"
    )
    return _section("Measurements", note + "".join(parts), css="measurements")


def _method(session: Mapping[str, Any], scan: Mapping[str, Any], dating: Mapping[str, Any] | None) -> str:
    rows = [
        ("Scan file", scan["file_name"]),
        ("Scan fingerprint (SHA-256)", scan["sha256"]),
        (
            "Scan size",
            f"{scan['width']} x {scan['height']} pixels, {scan['bits']} bits, {_channels(scan['channels'])}",
        ),
        ("Scale", scale_text(session["scale"])),
    ]
    for path in session["paths"]:
        points = ", ".join(f"({x:g}, {y:g})" for x, y in path["points"])
        rows.append((f"Path {path['name']}", f"{points} in scan pixels, pith side first"))
        if path["detection"]:
            found = path["detection"]
            rows.append(
                (
                    f"Ring detection on path {path['name']}",
                    f"sensitivity {found['sensitivity']:g}, widths from {found['min_ring_width_mm']:g} to "
                    f"{found['max_ring_width_mm']:g} mm, {found['found']} marks found",
                )
            )
    if dating:
        used = dating["result"]["sample"]
        location = used.get("location")
        rows += [
            ("Dated series", f"Path {dating['series_name'] or dating['series']}, {used.get('rings')} rings"),
            ("Species", species_name(used.get("species"))),
            ("Place", f"{location[0]:g}, {location[1]:g}" if location else "Not given"),
            ("Possible years of the last ring", f"{used.get('year_from')} to {used.get('year_to')}"),
            ("Ring count", RING_COUNT_WORDS.get(used.get("ring_count"), "Not given")),
            ("Dating engine", dating["result"]["engine"]),
        ]
    rows += [
        ("Software", SOFTWARE),
        ("Session", f"revision {session['revision']}, saved {session['saved_at']}"),
        ("Notes", session["sample"]["notes"]),
    ]
    cells = "".join(
        f"<tr><th>{escape(key)}</th><td>{escape(str(value))}</td></tr>" for key, value in rows if value
    )
    return _section("Method and settings", f'<table class="facts"><tbody>{cells}</tbody></table>')


# --------------------------------------------------------------------------
# Parts


def _last_year(series: Series, dating: Mapping[str, Any] | None) -> int | None:
    if not dating or dating["stale"] or dating["series"] != series.key:
        return None
    result = dating["result"]
    return result["outer_ring_year"] if result["status"] != "undated" else None


def _year_word(dating: Mapping[str, Any]) -> str:
    return "Year" if dating["result"]["status"] == "recommended" else "Year, if the date is correct"


def _channels(count: int) -> str:
    return "grayscale" if count == 1 else "color"


def _section(title: str, body: str, css: str = "") -> str:
    return f"<section{f' class={css!r}' if css else ''}><h2>{escape(title)}</h2>{body}</section>"


def _table(head: Sequence[str], rows: Iterable[Sequence[str]], numbers: set[int] = frozenset()) -> str:
    def cells(tag: str, values: Sequence[str]) -> str:
        return "".join(
            f"<{tag}{' class=number' if index in numbers else ''}>{escape(str(value))}</{tag}>"
            for index, value in enumerate(values)
        )

    body = "".join(f"<tr>{cells('td', row)}</tr>" for row in rows)
    return f"<table><thead><tr>{cells('th', head)}</tr></thead><tbody>{body}</tbody></table>"


def _style() -> str:
    charts = (resources.files(__package__) / "static" / "charts.css").read_text(encoding="utf-8")
    return _STYLE + charts


_STYLE = """
:root { --ink: #1c2430; --soft: #55606f; --line: #c9d0d9; --chart-ink: #1c2430; --chart-ink-soft: #55606f;
  --chart-grid: #e1e5ea; --chart-surface: #fff; --chart-1: #1f6fc4; --chart-2: #d9580f; }
* { box-sizing: border-box; }
body { margin: 0; background: #fff; color: var(--ink); font: 16px/1.55 Charter, "Iowan Old Style", "Palatino Linotype",
  Palatino, Cambria, Georgia, serif; }
main { max-width: 46rem; margin: 0 auto; padding: 3rem 1.25rem 4rem; }
h1 { font-size: 2.3rem; line-height: 1.15; margin: 0 0 .4rem; }
header p { margin: 0; color: var(--soft); }
section { margin-top: 2.4rem; }
h2 { font-size: 1.3rem; margin: 0 0 .7rem; padding-top: .8rem; border-top: 2px solid var(--ink); }
h3 { font-size: 1.05rem; margin: 1.2rem 0 .3rem; }
p { margin: 0 0 .7rem; }
.verdict { display: grid; grid-template-columns: auto 1fr; gap: 2rem; align-items: start; }
.verdict h3 { margin-top: .5rem; font-size: 1.2rem; }
.year strong { display: block; font-size: 4rem; line-height: 1.1; font-variant-numeric: lining-nums;
  white-space: nowrap; }
.year span { color: var(--soft); font-size: .9rem; }
figure { margin: 0 0 1rem; }
figcaption { font-weight: 600; margin-bottom: .2rem; }
.scan { display: block; width: 100%; height: auto; max-height: 17cm; border: 1px solid var(--line); }
.scan .path, .scan .path-edge { fill: none; vector-effect: non-scaling-stroke; }
.scan .path { stroke: #1f6fc4; stroke-width: 2px; }
.scan .path-edge { stroke: #fff; stroke-width: 5px; }
.scan .path-end { fill: #1f6fc4; stroke: #fff; vector-effect: non-scaling-stroke; stroke-width: 1.5px; }
.scan text { fill: #10151c; paint-order: stroke; stroke: #fff; stroke-width: .28em; font-weight: 600; }
table { border-collapse: collapse; width: 100%; font-size: .88rem; margin: 0 0 1rem;
  font-variant-numeric: tabular-nums lining-nums; }
th, td { text-align: left; vertical-align: top; padding: .28rem .6rem .28rem 0; border-bottom: 1px solid var(--line); }
thead th { border-bottom-color: var(--ink); }
.number { text-align: right; }
.facts th { width: 14rem; font-weight: 600; }
.facts td { overflow-wrap: anywhere; }
.measurements table { font-size: .8rem; }
.measurements td:first-child, .measurements th:first-child { font-weight: 600; }
ul { margin: 0; padding-left: 1.2rem; }
@page { margin: 16mm 14mm; }
@media print {
  body { font-size: 10.5pt; }
  main { max-width: none; padding: 0; }
  h2, h3, figcaption { break-after: avoid; }
  figure, tr, .verdict { break-inside: avoid; }
  thead { display: table-header-group; }
}
@media (max-width: 40rem) { .verdict { grid-template-columns: 1fr; gap: .5rem; } main { padding-top: 1.5rem; }
  .measurements, section { overflow-x: auto; } }
"""
