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
from .charts import Line, curve_chart, line_chart, probability_chart
from .dating import percent, wood_name
from .meaning import BUILDING_NOTE
from .results import confirmed_years
from .scans import jpeg
from .series import Series, path_series, unmeasured_outside
from .summary import expected_errors, scale_text

CHART_WIDTH = 720
EDGE_WORDS = {
    "bark": "Bark edge present",
    "waney": "Waney edge: bark gone, rounded outer surface present",
    "none": "Outer wood missing",
    "unknown": "Not recorded",
}
YEAR_WORDS = {
    "recommended": "year of the last dated ring",
    "placed": "year of the last dated ring, certain to within two years",
    "candidate": "possible year of the last dated ring, not confirmed",
    "undated": "for the last ring",
}
YES_NO = {"yes": "Yes", "no": "No", "unknown": "Not recorded"}
RING_COUNT_WORDS = {
    "verified": "Confirmed on two paths",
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
    dating, comparisons = description["dating"], description["comparisons"]
    series = [(path, item) for path in session["paths"] for item in path_series(session, path)]
    years = confirmed_years(dating)
    name = session["sample"]["name"]
    place = project["place"]["name"]
    sections = [
        _verdict(dating),
        _edge(session, description),
        _scan(session, scan, preview),
        _widths(series, years),
        _evidence(dating),
        _company(dating),
        _comparison(series, comparisons),
        _open_points(description["open_points"], dating),
        _measurements(series, years),
        _method(session, scan, dating),
    ]
    subject = ", ".join(part for part in (project["name"], place) if part)
    return (
        "<!DOCTYPE html>\n"
        '<html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f"<title>Tree-ring report: {escape(name)}</title><style>{_style()}</style></head><body><main>"
        f"<header><h1>{escape(name)}</h1><p>Tree-ring report. {escape(subject)}. "
        f"Written on {_day(datetime.now())} with {escape(SOFTWARE)}.</p></header>"
        f"{''.join(section for section in sections if section)}</main></body></html>\n"
    )


def _verdict(dating: Mapping[str, Any] | None) -> str:
    if not dating:
        return _section("Result", "<p>This sample is measured. It has not been dated yet.</p>")
    result = dating["result"]
    old = (
        "The rings have changed since this date was calculated. Date the sample again."
        if dating["stale"]
        else dating["news"]
    )
    texts = [result["summary"]]
    if dating["company"]:
        texts += dating["company"]["sentences"]
    texts += dating["basis"]
    year, _, margin = dating["year_text"].partition(" ± ")
    if margin:
        year += f"<small> ± {margin}</small>"
    step = result["next_step"]
    body = (
        f'<div class="verdict"><div class="year"><strong>{year}</strong>'
        f"<span>{escape(YEAR_WORDS[result['status']])}</span></div><div><h3>{escape(dating['label'])}</h3>"
        f"{f'<p><strong>{escape(old)}</strong></p>' if old else ''}<p>{escape(texts[0])}</p>"
        f"{f'<p><strong>Next step:</strong> {escape(step)}</p>' if step else ''}"
        f"<p>{escape(' '.join(texts[1:]))}</p></div></div>"
    )
    return _section("Result", body)


def _edge(session: Mapping[str, Any], description: Mapping[str, Any]) -> str:
    source = description["dating"] or description["combined"]
    meaning = source["meaning"] if source else None
    lead = ""
    if meaning:
        reasons = " ".join(meaning["reasons"])
        lead = (
            f"<p><strong>{escape(meaning['headline'])}.</strong> {escape(meaning['text'])}</p>"
            f"{f'<p>{escape(reasons)}</p>' if reasons else ''}<p>{escape(BUILDING_NOTE)}</p>"
        )
    rows = []
    for path in session["paths"]:
        edge = path["edge"]
        unmeasured = unmeasured_outside(path)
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
    lines, ends, names, used = [], [], [], []
    for path in session["paths"]:
        points = " ".join(f"{x},{y}" for x, y in path["points"])
        lines.append(
            f'<polyline class="path-edge" points="{points}"/><polyline class="path" points="{points}"/>'
        )
        ends.append((path["points"][0], f"{path['name']} pith side"))
        ends.append((path["points"][-1], f"{path['name']} bark side"))
    # From top to bottom: of two ends that are close, the upper one gets the label above it.
    for (x, y), text in sorted(ends, key=lambda end: end[0][1]):
        anchor = "start" if x < width * 0.15 else "end" if x > width * 0.85 else "middle"
        base = _label_base(x, y, 0.56 * size * len(text), size, anchor, height, used)
        lines.append(f'<circle class="path-end" cx="{x}" cy="{y}" r="{size / 4:.1f}"/>')
        names.append(
            f'<text x="{x}" y="{base:.1f}" font-size="{size:.1f}" text-anchor="{anchor}">'
            f"{escape(text)}</text>"
        )
    image = base64.b64encode(jpeg(preview)).decode()
    figure = (
        f'<svg class="scan" viewBox="0 0 {width} {height}" role="img" aria-label="Scan with measuring paths">'
        f'<image width="{width}" height="{height}" preserveAspectRatio="none" href="data:image/jpeg;base64,{image}"/>'
        f"{''.join(lines)}{''.join(names)}</svg>"
    )
    return _section("Scan and measuring paths", f"<figure>{figure}</figure>")


def _label_base(
    x: float, y: float, wide: float, size: float, anchor: str, height: int, used: list[tuple[float, ...]]
) -> float:
    """Base line of a label near a point: above it, below it or farther away, but not on another label."""
    left = x - {"start": 0.0, "middle": 0.5, "end": 1.0}[anchor] * wide
    for shift in (-0.6, 1.4, 2.6, -1.8):
        base = y + shift * size
        box = (left, base - size, left + wide, base + 0.3 * size)
        free = all(
            box[2] <= other[0] or box[0] >= other[2] or box[3] <= other[1] or box[1] >= other[3]
            for other in used
        )
        if free and box[1] >= 0 and box[3] <= height:
            break
    used.append(box)
    return base


def _widths(series: Sequence[tuple[Mapping[str, Any], Series]], years: Mapping[str, int]) -> str:
    parts = []
    for _, item in series:
        last = years.get(item.key)
        shift = 0 if last is None else last - len(item.rings)
        points = [
            (ring.number + shift, None if ring.kind == "missing" else ring.width_mm, "")
            for ring in item.rings
        ]
        chart = line_chart(
            [Line(item.name, "s1", points)],
            width=CHART_WIDTH,
            height=190,
            x_name="Ring, counted from the pith side" if last is None else "Year",
            interactive=False,
        )
        parts.append(f"<figure><figcaption>Path {escape(item.name)}</figcaption>{chart}</figure>")
    if not parts:
        return ""
    note = "<p>Gray bands are rings without a width. Open circles are rings that are absent on this path.</p>"
    return _section("Ring widths", note + "".join(parts))


def _evidence(dating: Mapping[str, Any] | None) -> str:
    """Everything behind the date. An undated sample has no year, so it has no evidence for one."""
    if not dating or dating["result"]["status"] == "undated":
        return f"<p>{escape(dating['outside']['text'])}</p>" if dating and dating["outside"] else ""
    result = dating["result"]
    parts = []
    if chart := curve_chart(result["curve"], result["local_support"], width=CHART_WIDTH, interactive=False):
        weak = any(block["support"] < 0 for block in result["local_support"])
        parts.append(
            "<p>The solid line shows the wide and narrow rings of this sample, with the last ring in "
            f"{result['outer_ring_year']}. The dashed line shows what the reference trees predict for the same years. "
            "The closer both lines rise and fall together, the better the date."
            f"{' Striped stretches marked “weak” do not support this date.' if weak else ''}</p>"
            f"<figure>{chart}</figure>"
        )
    if result["posterior"]:
        chart = probability_chart(
            result["posterior"],
            width=CHART_WIDTH,
            height=190,
            year_range=result["year_range"],
            best=result["outer_ring_year"],
        )
        table = _table(["Probability", ""], _chances(dating), numbers={1})
        parts.append(f'<div class="together"><figure>{chart}</figure>{table}</div>')
    if dating["outside"]:
        parts.append(f"<p>{escape(dating['outside']['text'])}</p>")
    if dating["checks"]:
        rows = [
            [check["question"], f"{check['years'][0]} to {check['years'][1]}", percent(check["probability"])]
            for check in dating["checks"]
        ]
        parts.append(_table(["Rings to check", "Years", "Probability of an error"], rows, numbers={2}))
    if result["evidence"]:
        parts.append(_references(result["evidence"]))
    if result["alternatives"]:
        others = ", ".join(
            f"{item['year']} ({percent(item['probability'])})" for item in result["alternatives"]
        )
        parts.append(f"<p>Other years that were considered: {escape(others)}.</p>")
    if dating["likely_wood"]:
        kinds = ", ".join(
            f"{item['name']} ({percent(item['probability'])})" for item in dating["likely_wood"]
        )
        parts.append(
            f"<p>The rings fit references of these kinds of wood best: {escape(kinds)}. This is a ranking, not an "
            "identification of the wood.</p>"
        )
    return _section("Evidence", "".join(parts), css="evidence") if parts else ""


def _chances(dating: Mapping[str, Any]) -> list[list[str]]:
    result = dating["result"]
    year = result["outer_ring_year"]
    rows = [
        [f"The last dated ring grew in {year}", percent(result["probability"])],
        [f"It grew from {year - 2} to {year + 2}", percent(result["placement_probability"])],
        ["The rings fit no year of the references", percent(result["undatable_probability"])],
    ]
    if result["year_range"]:
        first, last = result["year_range"]
        text = str(first) if first == last else f"{first} to {last}"
        rows.append(["Shortest range that holds 95% of the probability", text])
    return rows


def _references(evidence: Sequence[Mapping[str, Any]]) -> str:
    located = any(item["distance_km"] is not None for item in evidence)
    rows = [
        [
            item["name"] if item["confirmed"] else f"{item['name']} *",
            wood_name(item["species"]),
            *([_kilometers(item["distance_km"])] if located else []),
            f"{item['correlation']:.2f}",
            f"{item['t']:.1f}",
            str(item["overlap"]),
            f"{item['first_year']} to {item['last_year']}",
        ]
        for item in evidence
    ]
    head = [
        "Reference site",
        "Wood",
        *(["Distance"] if located else []),
        "r",
        "t",
        "Shared years",
        "Years covered",
    ]
    doubtful = any(not item["confirmed"] for item in evidence)
    return (
        "<p>The date rests on all reference sites together. These carried the most weight. Each site is a set of "
        "dated trees. The correlation r shows how well its wide and narrow rings agree with the sample (1 is "
        "perfect). The t value also counts the shared years: a higher value is stronger evidence.</p>"
        f"{_table(head, rows, numbers=set(range(2, len(head) - 1)))}"
        f"{'<p>* No other site confirms the dates of this reference.</p>' if doubtful else ''}"
    )


def _company(dating: Mapping[str, Any] | None) -> str:
    """Relative dates to the other timbers. They hold without any calendar year."""
    if not dating or not dating["company"] or not dating["company"]["matches"]:
        return ""
    rows = [
        [
            match["text"],
            percent(match["text_probability"]),
            f"{match['correlation']:.2f}",
            f"{match['t']:.1f}",
            str(match["overlap"]),
        ]
        for match in dating["company"]["matches"]
    ]
    note = (
        "<p>These relative dates come from the rings of the timbers. They also hold when no calendar year is known. "
        "“Ends” means the last measured ring.</p>"
    )
    head = ["Relative date", "Probability", "r", "t", "Shared years"]
    return _section("Other timbers of the building", note + _table(head, rows, numbers={1, 2, 3, 4}))


def _comparison(
    series: Sequence[tuple[Mapping[str, Any], Series]], comparisons: Sequence[Mapping[str, Any]]
) -> str:
    if not comparisons:
        return ""
    names = {item.key: item.name for _, item in series}
    rows = [
        [
            f"{names[item['first']]} and {names[item['second']]}",
            "" if item["correlation"] is None else f"{item['correlation']:.2f}",
            "" if item["t"] is None else f"{item['t']:.1f}",
            str(item["overlap"]),
            item["text"],
        ]
        for item in comparisons
    ]
    table = _table(["Paths", "r", "t", "Shared rings", "Finding"], rows, numbers={1, 2, 3})
    return _section("Paths compared", table, "compared")


def _open_points(points: Sequence[Mapping[str, str]], dating: Mapping[str, Any] | None) -> str:
    texts = [item["text"] for item in points]
    if dating:
        texts += dating["result"]["warnings"]
        if dating["company"]:
            texts += dating["company"]["warnings"]
    if not texts:
        return ""
    return _section("Points to know", f"<ul>{''.join(f'<li>{escape(text)}</li>' for text in texts)}</ul>")


def _measurements(series: Sequence[tuple[Mapping[str, Any], Series]], years: Mapping[str, int]) -> str:
    parts = []
    for path, item in series:
        last = years.get(item.key)
        shift = 0 if last is None else last - len(item.rings)
        rows: dict[int, list[str]] = {}
        for ring in item.rings:
            number = ring.number + shift
            # Years fill rows 1770 to 1779. Ring numbers fill rows 1 to 10.
            row = number // 10 * 10 if last is not None else (number - 1) // 10 * 10 + 1
            text = {"missing": "no width", "absent": "absent"}.get(ring.kind, f"{ring.width_mm:.2f}")
            rows.setdefault(row, [""] * 10)[number - row] = f"{text}?" if ring.uncertain else text
        head = ["Year" if last is not None else "Ring", *(f"+{index}" for index in range(10))]
        notes = []
        if ring := item.unfinished_ring:
            size = "has no width" if ring.kind == "missing" else f"measures {ring.width_mm:.2f} mm"
            notes.append(f"The last ring is not complete. It {size} and is not listed.")
        if absent := item.absent_outside:
            rings = (
                "One absent ring at the outer end is"
                if absent == 1
                else f"{absent} absent rings at the outer end are"
            )
            notes.append(f"{rings} not listed.")
        extra = f"<p>{' '.join(notes)}</p>" if notes else ""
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
            found, errors = path["detection"], expected_errors(path)
            rows.append(
                (
                    f"Ring detection on path {path['name']}",
                    f"sensitivity {found['sensitivity']:g}, widths from {found['min_ring_width_mm']:g} to "
                    f"{found['max_ring_width_mm']:g} mm, {found['found']} marks found"
                    f"{f', {errors} expected before the check' if errors else ''}",
                )
            )
    if dating:
        used, result = dating["settings"], dating["result"]
        location, bank = used["location"], result["reference_bank"]
        paths = ", ".join(dating["names"].get(item["series"], item["name"]) for item in dating["used"])
        rows += [
            (
                "Dated series",
                f"{'Paths' if len(dating['used']) > 1 else 'Path'} {paths}, {used['rings']} rings",
            ),
            ("Kind of wood", wood_name(used["species"])),
            ("Place", f"{location[0]:g}, {location[1]:g}" if location else "Not given"),
            ("Possible years of the last ring", f"{used['year_from']} to {used['year_to']}"),
            (
                "Ring count",
                f"{RING_COUNT_WORDS[used['ring_count']]}{', set by hand' if used['by_hand'] else ''}",
            ),
            ("Dating engine", result["engine"]),
            ("References", f"{bank['version']}, fingerprint {bank['fingerprint']}"),
            ("Date calculated", _moment(dating["at"])),
        ]
    rows += [
        ("Software", SOFTWARE),
        ("Session", f"revision {session['revision']}, saved {_moment(session['saved_at'])}"),
        ("Notes", session["sample"]["notes"]),
    ]
    cells = "".join(
        f"<tr><th>{escape(key)}</th><td>{escape(str(value))}</td></tr>" for key, value in rows if value
    )
    return _section("Method and settings", f'<table class="facts"><tbody>{cells}</tbody></table>')


# --------------------------------------------------------------------------
# Parts


def _day(moment: datetime) -> str:
    return f"{moment:%B} {moment.day}, {moment.year}"


def _moment(text: str) -> str:
    """A stored time in the time zone of this computer."""
    moment = datetime.fromisoformat(text).astimezone()
    return f"{_day(moment)}, {moment:%H:%M %Z}"


def _kilometers(distance: float | None) -> str:
    return "Not known" if distance is None else f"{distance:.0f} km"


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
.year { width: min-content; min-width: 11rem; }
.year strong { display: block; font-size: 4rem; line-height: 1.1; font-variant-numeric: lining-nums;
  white-space: nowrap; }
.year small { font-size: .55em; }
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
.facts th { width: 12.5rem; font-weight: 600; }
.facts td { overflow-wrap: anywhere; }
.evidence td:not(:first-child) { white-space: nowrap; }
.compared td:first-child { min-width: 6rem; }
.measurements table { font-size: .8rem; table-layout: fixed; }
.measurements td:first-child, .measurements th:first-child { font-weight: 600; }
ul { margin: 0; padding-left: 1.2rem; }
@page { margin: 16mm 14mm; }
@media print {
  body { font-size: 10.5pt; }
  main { max-width: none; padding: 0; }
  section { margin-top: 1.5rem; }
  .scan { width: auto; max-width: 100%; max-height: 9.5cm; margin: 0 auto; }
  h2, h3, figcaption { break-after: avoid; }
  p:has(+ figure), p:has(+ h3), p:has(+ table) { break-after: avoid; }
  th, td { padding-top: .2rem; padding-bottom: .2rem; }
  figure, tr, p, .verdict, .together { break-inside: avoid; }
  thead { display: table-header-group; }
}
@media (max-width: 40rem) { .verdict { grid-template-columns: 1fr; gap: .5rem; } main { padding-top: 1.5rem; }
  .measurements, section { overflow-x: auto; } }
"""
