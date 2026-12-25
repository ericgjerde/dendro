"""The measuring model of the page gives the same rings as Python and keeps sessions valid."""

from __future__ import annotations

import json
import math
import random
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from dendro.imaging.session import new_path, new_session, path_length_px, rings_along_path, validate_session
from dendro.workbench import dating

STATIC = Path(__file__).resolve().parents[1] / "src" / "dendro" / "workbench" / "static"
NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(NODE is None, reason="Node is not installed")


def run(script: str, data) -> dict:
    """Run JavaScript that reads ``data`` and assigns ``result``."""
    code = f"""
import {{ readFileSync }} from "node:fs";
import * as model from {json.dumps((STATIC / "model.js").as_uri())};
const data = JSON.parse(readFileSync(0, "utf8"));
let result;
{script}
process.stdout.write(JSON.stringify(result));
"""
    done = subprocess.run(
        [NODE, "--input-type=module", "-e", code], input=json.dumps(data), capture_output=True, text=True, timeout=60
    )
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


def session_with(paths: list[dict]) -> dict:
    session = new_session(
        sample_id="beam",
        name="Beam",
        scan={"file_name": "beam.tif", "sha256": "a" * 64, "width": 3000, "height": 1000, "bits": 8, "channels": 1},
        metadata_dpi=254,
    )
    return validate_session({**session, "paths": paths})


def random_path(rng: random.Random) -> dict:
    points = [[rng.randint(0, 200), rng.randint(0, 999)]]
    for _ in range(rng.randint(1, 4)):
        points.append([points[-1][0] + rng.randint(100, 600), rng.randint(0, 999)])
    length = path_length_px(points)
    marks = sorted({round(rng.uniform(0, length), 2) for _ in range(rng.randint(0, 60))})
    gaps, previous = [], 0.0
    for _ in range(rng.randint(0, 3)):
        start = rng.uniform(previous, length)
        end = min(length, start + rng.uniform(1, 80))
        if end - start >= 1:
            gaps.append({"start_px": start, "end_px": end, "rings": rng.choice([None, 1, 2, 3])})
            previous = end
    marks = [value for value in marks if not any(gap["start_px"] < value < gap["end_px"] for gap in gaps)]
    return {
        **new_path("a", "A", points),
        "boundaries": [
            {
                "position_px": value,
                "absent": rng.choice([0, 0, 0, 0, 1, 2]),
                "uncertain": rng.random() < 0.1,
                "confidence": rng.choice([None, 0.2, 0.9]),
            }
            for value in marks
        ],
        "gaps": gaps,
        "sapwood_px": rng.choice([None, length / 2]),
        "reviewed": True,
        "last_rings_checked": True,
    }


def test_the_page_and_python_count_the_same_rings():
    rng = random.Random(4)
    paths = [session_with([random_path(rng)])["paths"][0] for _ in range(300)]
    scale = 25.4 / 1200
    found = run("result = data.paths.map((path) => model.ringsAlong(path, data.scale));", {"paths": paths, "scale": scale})
    parts = 0
    for path, other in zip(paths, found, strict=True):
        expected = rings_along_path(path, scale)
        parts += len(expected) > 1
        assert [len(part) for part in other] == [len(part) for part in expected]
        for ring, seen in zip(sum(expected, []), sum(other, []), strict=True):
            assert (seen["number"], seen["kind"], seen["uncertain"]) == (ring.number, ring.kind, ring.uncertain)
            assert (seen["inner"], seen["outer"]) == (ring.inner_px, ring.outer_px)
            assert (seen["width"] is None) == math.isnan(ring.width_mm)
            assert seen["width"] is None or seen["width"] == pytest.approx(ring.width_mm)
    assert parts > 20


def test_random_edits_always_leave_a_valid_session():
    """The server refuses an invalid session, so no edit on the page may produce one."""
    rng = random.Random(9)
    script = """
let state = 12345;
const random = () => ((state = (state * 1103515245 + 12345) % 2147483648) / 2147483648);
result = data.map((path) => {
  for (let step = 0; step < 60; step++) {
    const length = model.pathLength(path.points);
    const place = random() * length;
    const marks = path.boundaries.length;
    const index = Math.floor(random() * marks);
    const kind = Math.floor(random() * 9);
    if (kind === 0) model.addMark(path, place);
    if (kind === 1 && marks) model.moveMark(path, index, place);
    if (kind === 2 && marks) model.removeMark(path, index);
    if (kind === 3) model.addGap(path, place, place + (random() - 0.5) * 120);
    if (kind === 4 && path.gaps.length) {
      model.moveGapEdge(path, Math.floor(random() * path.gaps.length), random() < 0.5 ? "start" : "end", place);
    }
    if (kind === 5) model.reversePath(path);
    if (kind === 6) {
      const points = path.points.map(([x, y]) => [
        Math.min(2999, Math.max(0, Math.round(x + (random() - 0.5) * 60))),
        Math.min(999, Math.max(0, Math.round(y + (random() - 0.5) * 60))),
      ]);
      if (model.pathLength(points) >= model.MIN_PATH_LENGTH) model.replacePoints(path, points);
    }
    model.placesToCheck(path, 0.02);
    if (kind === 7 && path.gaps.length > 2) path.gaps.splice(0, 1);
    if (kind === 8 && step === 30) {
      const boundaries = Array.from({ length: 40 }, () => ({ position_px: random() * length, confidence: random() }));
      boundaries.sort((a, b) => a.position_px - b.position_px);
      const missed = Array.from({ length: 5 }, () => {
        const start = random() * length;
        return { start_px: start, end_px: start + random() * (length - start), probability: random() };
      });
      const settings = { sensitivity: 0.5, min_ring_width_mm: 0.1, max_ring_width_mm: 10 };
      model.setDetected(path, { boundaries, weak_below: 0.95, missed }, settings);
    }
  }
  return path;
});
"""
    paths = [session_with([random_path(rng)])["paths"][0] for _ in range(200)]
    for path in run(script, paths):
        session_with([path])


def test_a_place_at_the_end_of_a_path_stays_on_the_path():
    """The length has more decimals than a stored position, so rounding alone can pass the end."""
    points = [[0, 0], [1, 5], [30, 41]]
    length = path_length_px(points)
    assert round(length, 2) > length
    path = session_with([new_path("a", "A", points)])["paths"][0]
    script = """
const end = model.pathLength(data.points);
result = structuredClone(data);
model.addMark(result, end);
result.sapwood_px = model.placeOn(result, end + 3);
"""
    result = run(script, path)
    assert result["boundaries"][0]["position_px"] == result["sapwood_px"] == length
    session_with([result])


def test_a_changed_path_keeps_marks_on_their_place_in_the_scan():
    path = session_with(
        [
            {
                **new_path("a", "A", [[0, 100], [500, 100], [1000, 100]]),
                "boundaries": [{"position_px": value, "checked": True} for value in (100, 300, 700, 900)],
                "sapwood_px": 800,
                "reviewed": True,
            }
        ]
    )["paths"][0]
    script = """
const points = [[-0, 100], [500, 100], [1000, 160]];
const extended = structuredClone(data);
const longer = model.replacePoints(extended, [[0, 100], [500, 100], [1100, 100]]);
const start = structuredClone(data);
const shorter = model.replacePoints(start, [[50, 100], [500, 100], [1000, 100]]);
const bent = structuredClone(data);
const changed = model.replacePoints(bent, points);
const turned = structuredClone(data);
model.reversePath(turned);
result = { extended, longer, start, shorter, bent, changed, turned };
"""
    result = run(script, path)

    def positions(item):
        return [mark["position_px"] for mark in item["boundaries"]]

    assert positions(result["extended"]) == [100, 300, 700, 900] and result["extended"]["reviewed"]
    assert result["longer"] == {"moved": 0, "dropped": 0}
    assert positions(result["start"]) == [50, 250, 650, 850] and result["start"]["sapwood_px"] == 750
    assert result["changed"]["moved"] == 2 and result["bent"]["reviewed"] is False
    assert [mark["checked"] for mark in result["bent"]["boundaries"]] == [True, True, False, False]
    assert positions(result["turned"]) == [100, 300, 700, 900] and result["turned"]["sapwood_px"] == 200
    assert result["turned"]["points"][0] == [1000, 100]


def test_a_mark_at_the_end_of_a_path_stays_when_a_point_moves():
    """It is the ring under the bark. Without it, the date is one year too early."""
    rng = random.Random(4)
    paths = []
    while len(paths) < 1000:
        points = [[rng.randint(20, 2900), rng.randint(20, 900)] for _ in range(rng.randint(2, 5))]
        if path_length_px(points) >= 200:
            paths.append(session_with([new_path("a", "A", points)])["paths"][0])
    script = """
result = data.map((path) => {
  model.addMark(path, 5);
  model.addMark(path, model.pathLength(path.points));
  const points = path.points.map(([x, y], index) => (index ? [x, y] : [x + 3, y - 2]));
  const { dropped } = model.replacePoints(path, points);
  return { path, dropped };
});
"""
    for item in run(script, paths):
        path = item["path"]
        assert item["dropped"] == 0 and len(path["boundaries"]) == 2
        assert path["boundaries"][-1]["position_px"] == pytest.approx(path_length_px(path["points"]), abs=0.02)
        session_with([path])


def test_a_mark_outside_a_shorter_path_is_gone():
    """At the end of the path it would be a false ring, and the year of the last ring would be one too late."""
    marks = (5, 100, 300, 990, 1000)
    path = {**new_path("a", "A", [[0, 100], [1000, 100]]), "boundaries": [{"position_px": value} for value in marks]}
    path = session_with([path])["paths"][0]
    script = """
result = data.lines.map((points) => {
  const path = structuredClone(data.path);
  return [model.replacePoints(path, points), path.boundaries.map((mark) => mark.position_px)];
});
"""
    lines = [
        [[0, 100], [994, 100]],  # The path ended in the bark, and the user moved the end back.
        [[50, 100], [1000, 100]],
        [[0, 100], [999, 100]],  # A small move keeps the last ring.
        [[0, 130], [1000, 130]],
    ]
    found = run(script, {"path": path, "lines": lines})
    assert [item[1] for item in found] == [
        [5, 100, 300, 990],
        [50, 250, 940, 950],
        [5, 100, 300, 990, 999],
        [5, 100, 300, 990, 1000],
    ]
    assert [item[0]["dropped"] for item in found] == [1, 1, 0, 0]


def test_small_steps_with_the_keys_add_up():
    """Each step moves a point by one pixel. A mark must not creep along, and other wood needs a new check."""
    marks = [{"position_px": value, "checked": True} for value in (5, 100, 300, 990, 1000)]
    path = {**new_path("a", "A", [[0, 100], [1000, 100]]), "boundaries": marks, "reviewed": True, "last_rings_checked": True}
    script = f"""
globalThis.localStorage = {{ setItem() {{}}, removeItem() {{}} }};
const {{ SampleStore }} = await import({json.dumps((STATIC / "store.js").as_uri())});
const start = () => {{
  const store = new SampleStore("beam");
  store.save = () => {{}};
  store.take({{ session: structuredClone(data), scan: {{}}, description: null, notice: "" }});
  return store;
}};
const states = (store, steps) => steps.map((point) => {{
  store.past.forEach((step) => (step.time = 0)); // The user takes some time for each step.
  const points = store.path("a").points.with(1, point);
  const {{ moved, dropped }} = store.changePoints("a", "Moved a point on path A", points, "point-1");
  const {{ boundaries, reviewed }} = store.path("a");
  return [moved, dropped, reviewed, ...boundaries.slice(3).map((mark) => mark.position_px)];
}});
const range = (count, point) => Array.from({{ length: count }}, (_, index) => point(index + 1));
result = {{
  back: states(start(), [...range(20, (step) => [1000 - step, 100]), ...range(20, (step) => [980 + step, 100])]),
  aside: states(start(), range(3, (step) => [1000, 100 + step])),
}};
"""
    found = run(script, session_with([path]))
    back = found["back"]
    assert back[0] == [0, 0, True, 990, 999] and back[1] == [0, 1, False, 990]
    assert back[19] == [0, 2, False]  # Both marks lie outside the path now.
    assert back[-1] == [0, 0, True, 990, 1000]  # The path is where it was, and so are its marks.
    # The end moved by 3 pixels in all, so the marks near it lie on other wood.
    assert [state[0] > 0 for state in found["aside"]] == [False, True, True]
    assert [state[2] for state in found["aside"]] == [True, False, False]


def test_a_path_can_end_at_its_last_mark():
    """The wood outside it is bark. The user checked every mark, so the review stays."""
    found = {"sensitivity": 0.5, "min_ring_width_mm": 0.1, "max_ring_width_mm": 10}
    missed = [{"start_px": start, "end_px": start + 20, "probability": 0.2} for start in (100, 590, 700)]
    path = {
        **new_path("a", "A", [[0, 100], [300, 100], [300, 500], [900, 500]]),
        "boundaries": [{"position_px": value, "checked": True} for value in (50, 150.25, 420, 600.5)],
        "sapwood_px": 650,
        "reviewed": True,
        "last_rings_checked": True,
        "detection": {**found, "missed": missed},
    }
    other = {**path, "boundaries": path["boundaries"][:3], "gaps": [{"start_px": 160, "end_px": 170, "rings": 1}]}
    corner = {**path, "boundaries": [*path["boundaries"][:3], {"position_px": 700}]}
    paths = [session_with([item])["paths"][0] for item in (path, other, corner)]
    cut = run("result = data.map((path) => (model.endAtLastMark(path), path));", paths)

    assert cut[0]["points"] == [[0, 100], [300, 100], [300, 400.5]]
    assert cut[1]["points"] == [[0, 100], [300, 100], [300, 220]]
    assert cut[2]["points"] == [[0, 100], [300, 100], [300, 500]]
    assert [item["end_px"] for item in cut[0]["detection"]["missed"]] == [120, 600.5]
    assert [item["sapwood_px"] for item in cut] == [600.5, 420, 650]
    for before, after in zip(paths, cut):
        for key in before.keys() - {"points", "sapwood_px", "detection"}:
            assert after[key] == before[key], key
        saved = session_with([after])["paths"][0]
        assert path_length_px(saved["points"]) == pytest.approx(saved["boundaries"][-1]["position_px"])


def test_places_to_check_name_weak_edges_and_unusual_widths():
    marks = [{"position_px": 100 + 20 * index, "confidence": 0.9, "source": "detected"} for index in range(20)]
    marks[4]["confidence"] = 0.3
    del marks[10]  # Two rings became one wide ring.
    marks.insert(15, {"position_px": marks[14]["position_px"] + 3, "confidence": 0.9, "source": "detected"})
    marks[2] |= {"uncertain": True, "checked": True}
    path = session_with([{**new_path("a", "A", [[0, 10], [1000, 10]]), "boundaries": marks}])["paths"][0]

    places = run("result = model.placesToCheck(data, 0.1);", path)

    assert [place["index"] for place in places] == [4, 10, 15]
    assert places[0]["texts"] == ["The program is 30% sure that this is a ring edge."]
    assert places[1]["texts"] == ["Ring 10 is 2.0 times as wide as its neighbors. Look for a missed ring."]
    assert "narrower" in places[2]["texts"][0]


def test_places_to_check_name_stretches_with_a_possible_missed_edge():
    marks = [{"position_px": 100 + 20 * index, "confidence": 0.97, "source": "detected"} for index in range(10)]
    marks[7]["confidence"] = 0.94
    detection = {
        **{"sensitivity": 0.5, "min_ring_width_mm": 0.1, "max_ring_width_mm": 10, "found": 10, "weak_below": 0.95},
        "missed": [
            {"start_px": start, "end_px": end, "probability": chance}
            for start, end, chance in ((0, 100, 0.2), (120, 140, 0.55), (160, 180, 0.3), (200, 220, 0.4), (280, 300, 0.1))
        ],
    }
    path = {**new_path("a", "A", [[0, 10], [300, 10]]), "boundaries": marks, "detection": detection}
    script = """
const places = (path) => model.placesToCheck(path, 0.1).map(({ index, texts }) => [index, ...texts]);
result = { found: places(data) };
model.addMark(data, 168); // The user finds the edge.
model.addGap(data, 205, 215); // The user marks a crack.
data.boundaries.find((mark) => mark.position_px === 140).checked = true; // The user accepts the ring.
result.corrected = places(data);
model.replacePoints(data, [[50, 10], [300, 10]]);
result.shorter = data.detection.missed.map((item) => [item.start_px, item.end_px]);
model.reversePath(data);
result.turned = data.detection.missed.map((item) => [item.start_px, item.end_px]);
data.boundaries = [];
result.empty = places(data);
"""
    result = run(script, session_with([path])["paths"][0])

    first = [0, "One more ring edge may lie between the pith side and this mark (20%)."]
    last = "One more ring edge may lie between this mark and the bark side (10%)."
    weak = "The program is 94% sure that this is a ring edge."
    look = "Look for a faint edge."
    assert result["found"] == [
        first,
        [2, f"Ring 2 may be two rings (55%). {look}"],
        [4, f"Ring 4 may be two rings (30%). {look}"],
        [6, f"Ring 6 may be two rings (40%). {look}"],
        [7, weak],
        [9, last],
    ]
    assert result["corrected"] == [first, [8, weak], [10, last]]
    assert result["shorter"] == [[0, 50], [70, 90], [110, 130], [150, 170], [230, 250]]
    assert result["turned"] == [[0, 20], [80, 100], [120, 140], [160, 180], [200, 250]]
    assert result["empty"] == []


def test_the_walk_along_the_strip_shows_every_ring():
    """Each part starts where the last one ended, also when the user changed marks since then."""
    rng = random.Random(6)
    paths = [
        {**new_path("a", "A", [[0, 10], [2900, 10]]), "boundaries": [{"position_px": value} for value in sorted(rng.sample(range(2900), count))]}
        for count in (2, 3, 6, 7, 21, 26, 27, 40, 41, 96, 97, 200)
    ]
    script = """
const walk = (path, change) => {
  const parts = [model.partFrom(path, 0, 20)];
  while (!parts.at(-1).last && parts.length < 100) {
    change(path, parts.at(-1));
    parts.push(model.partFrom(path, parts.at(-1).end, 20));
  }
  return parts;
};
const copies = () => structuredClone(data);
result = {
  plain: copies().map((path) => walk(path, () => {})),
  // The user removes the mark at the end of each part.
  removed: copies().map((path) => walk(path, ({ boundaries }, { end }) => boundaries.splice(boundaries.findIndex((mark) => mark.position_px === end), 1))),
  // The user removes every mark that is left.
  cut: copies().map((path) => walk(path, ({ boundaries }, { end }) => boundaries.splice(boundaries.findIndex((mark) => mark.position_px === end) + 1))),
  last: copies().map((path) => model.lastRings(path)),
};
"""
    result = run(script, [session_with([path])["paths"][0] for path in paths])

    for path, parts, removed, cut, last in zip(paths, *(result[key] for key in ("plain", "removed", "cut", "last")), strict=True):
        marks = [mark["position_px"] for mark in path["boundaries"]]
        assert (parts[0]["start"], parts[-1]["end"]) == (marks[0], marks[-1])
        assert all(later["start"] == earlier["end"] for earlier, later in zip(parts, parts[1:]))
        assert sum(part["rings"] for part in parts) == len(marks) - 1
        assert all(5 < part["rings"] <= 25 for part in parts) or len(marks) < 8
        # No ring is skipped when marks are gone.
        assert all(later["start"] < earlier["end"] for earlier, later in zip(removed, removed[1:]))
        assert removed[-1]["end"] == marks[-1] and all(part["rings"] >= 1 for part in cut)
        assert last["rings"] == min(15, len(marks) - 1)
        assert (last["start"], last["end"]) == (marks[-1 - last["rings"]], marks[-1])


def test_a_ring_beyond_the_expected_width_is_a_place_to_check():
    """Each of its neighbors can be as wide, for example when the program missed many edges."""
    marks = [{"position_px": value, "source": "detected", "confidence": 0.99} for value in (0, 90, 200, 290)]
    detection = {"sensitivity": 0.5, "min_ring_width_mm": 0.1, "max_ring_width_mm": 10, "weak_below": 0.95}
    path = {**new_path("a", "A", [[0, 10], [300, 10]]), "boundaries": marks, "detection": detection}
    script = """
const places = (scale) => model.placesToCheck(data, scale).map(({ index, texts }) => [index, ...texts]);
result = [places(0.1), places(0.05), places(null)];
"""
    text = "Ring 2 is wider than 10 mm, the widest ring that you expect. Look for a missed ring."
    assert run(script, session_with([path])["paths"][0]) == [[[2, text]], [], []]


def test_a_search_that_contradicts_the_direction_asks_once_for_the_ends():
    path = session_with([{**new_path("a", "A", [[0, 10], [300, 10]]), "direction_confirmed": True}])["paths"][0]
    script = """
const settings = { sensitivity: 0.5, min_ring_width_mm: 0.1, max_ring_width_mm: 10 };
const found = (direction_agrees) => ({ boundaries: [{ position_px: 50, confidence: 0.9 }], weak_below: 0.95, missed: [], expected_errors: 9, direction_agrees, warnings: ["Low contrast"] });
result = [];
const step = (name, change) => {
  change(data);
  result.push([name, data.direction_confirmed, model.endsInDoubt(data), model.needsNewSearch(data)]);
};
step("agrees", (path) => model.setDetected(path, found(true), settings));
step("not clear", (path) => model.setDetected(path, found(null), settings));
step("contradicts", (path) => model.setDetected(path, found(false), settings));
step("the person confirms", (path) => void (path.direction_confirmed = true));
step("contradicts again", (path) => model.setDetected(path, found(false), { ...settings, sensitivity: 0.6 }));
step("the person swaps the ends", (path) => (model.reversePath(path), (path.direction_confirmed = false)));
step("the person swaps them back", (path) => (model.reversePath(path), (path.direction_confirmed = false)));
step("and again, and confirms", (path) => (model.reversePath(path), (path.direction_confirmed = true)));
step("every ring checked", (path) => void (path.reviewed = true));
step("new search", (path) => model.setDetected(path, found(true), settings));
result.push(data.detection.warnings, data.detection.found, Boolean(data.detection.swapped));
model.removeAllMarks(data);
result.push(data.detection, model.endsInDoubt(data), model.needsNewSearch(data));
"""
    assert run(script, path) == [
        ["agrees", True, False, False],
        ["not clear", True, False, False],
        ["contradicts", False, True, False],
        ["the person confirms", True, False, False],
        ["contradicts again", True, False, False],
        ["the person swaps the ends", False, False, True],
        ["the person swaps them back", False, True, False],
        ["and again, and confirms", True, False, True],
        ["every ring checked", True, False, False],
        ["new search", True, False, False],
        *(["Low contrast"], 1, False),
        *(None, False, False),
    ]


def test_other_marks_and_another_line_need_a_new_review():
    marks = [{"position_px": value} for value in (100, 300, 700, 900)]
    path = session_with([{**new_path("a", "A", [[0, 100], [1000, 100]]), "boundaries": marks, "reviewed": True, "last_rings_checked": True}])
    script = """
const after = (change) => {
  const path = structuredClone(data);
  change(path);
  return [path.reviewed, path.last_rings_checked, model.isReviewed(path)];
};
const found = { boundaries: [{ position_px: 50, confidence: 0.9 }], weak_below: 0.95, missed: [], expected_errors: 0.1 };
result = {
  none: after(() => {}),
  detected: after((path) => model.setDetected(path, found, { sensitivity: 0.5, min_ring_width_mm: 0.1, max_ring_width_mm: 10 })),
  removed: after(model.removeAllMarks),
  longer: after((path) => model.replacePoints(path, [[0, 100], [1200, 100]])),
  moved: after((path) => model.replacePoints(path, [[0, 100], [1000, 200]])),
  turned: after(model.reversePath),
  new: model.isReviewed(model.newPath([], [[0, 0], [100, 0]])),
};
"""
    assert run(script, path["paths"][0]) == {
        "none": [True, True, True],
        "detected": [False, False, False],
        "removed": [False, False, False],
        "longer": [True, True, True],
        "moved": [False, False, False],
        "turned": [True, False, False],  # Other rings are the last ones now.
        "new": False,
    }


def test_the_expected_errors_are_explained_with_the_shares_of_the_study():
    study = (STATIC.parents[3] / "docs" / "imaging-validation.md").read_text(encoding="utf-8")
    table = re.findall(r"^\| (?:below|\d+ (?:to|and)) (\d+|more) \| \d+ \| (\d+) % \|", study, re.MULTILINE)
    shares = run("result = model.RIGHT_COUNTS.map(({ below, share }) => [below === Infinity ? 'more' : String(below), share]);", None)
    assert [[below, int(share) / 100] for below, share in table] == shares and len(shares) == 5

    words = run("result = data.map((expected_errors) => model.errorsInWords({ detection: { expected_errors } }));", [None, 0.3, 1.0, 1.6, 3.8, 7.9, 8, 12.4])
    assert words[0] is None and run("result = model.errorsInWords({ detection: null });", None) is None
    start = "The program expects {} on this path. A count without a check is {} such cases."
    assert [item["text"] for item in words[1:]] == [
        start.format(errors, right)
        for errors, right in (
            ("less than one wrong or missed mark", "right in about 3 of 4"),
            ("about 1 wrong or missed mark", "right in about half of"),
            ("about 2 wrong or missed marks", "right in about half of"),
            ("about 4 wrong or missed marks", "right in about 1 of 5"),
            ("about 8 wrong or missed marks", "right in about 1 of 25"),
            ("about 8 wrong or missed marks", "almost never right in"),
            ("about 12 wrong or missed marks", "almost never right in"),
        )
    ]
    # Many errors on a long path with good marks need care. Many errors on few marks need another start.
    advice = "result = data.map(([expected_errors, found]) => model.errorsInWords({ boundaries: [], detection: { expected_errors, found } }).advice);"
    assert run(advice, [[7.9, 20], [8, 200], [19.9, 200], [20, 200], [8, 60], [8, 0]]) == ["", "check", "check", "by hand", "by hand", "by hand"]


def test_a_bad_start_of_a_path_does_not_condemn_the_other_marks():
    """The wood near the pith showed no rings. The other marks are good, so nobody should remove them all."""

    def path_of(*parts):
        sure = [confidence for count, confidence in parts for _ in range(count)]
        marks = [{"position_px": 10 + 5 * index, "confidence": value, "source": "detected"} for index, value in enumerate(sure)]
        missed = [{"start_px": 12, "end_px": 18, "probability": 0.5}]
        found = {"sensitivity": 0.5, "min_ring_width_mm": 0.1, "max_ring_width_mm": 10}
        found |= {"missed": missed, "found": len(marks), "expected_errors": 25.0}
        return session_with([{**new_path("a", "A", [[0, 10], [900, 10]]), "boundaries": marks, "detection": found}])["paths"][0]

    script = """
result = data.map((path) => {
  const { advice, from } = model.errorsInWords(path);
  if (from !== null) model.replacePoints(path, [[from - 2, 10], [900, 10]]);
  return { advice, from, later: model.errorsInWords(path), marks: path.boundaries.length, found: path.detection.found };
});
"""
    paths = [path_of((32, 0.3), (128, 0.98)), path_of((160, 0.85)), path_of((40, 0.3), (40, 0.98)), path_of((128, 0.98), (32, 0.3))]
    start, everywhere, short, end = run(script, paths)
    assert (start["advice"], start["from"]) == ("start", 10 + 5 * 32)
    assert start["marks"] == start["found"] == 128 and start["later"]["advice"] == ""
    assert "about 3 wrong or missed marks" in start["later"]["text"]
    # At the bark side the rings decide the year, so a path must not end earlier.
    assert [item["advice"] for item in (everywhere, short, end)] == ["by hand"] * 3


def test_marks_and_gaps_do_not_overlap():
    path = session_with(
        [{**new_path("a", "A", [[0, 10], [1000, 10]]), "boundaries": [{"position_px": value} for value in (10, 50, 60, 90)]}]
    )["paths"][0]
    script = """
const out = {};
out.gap = model.addGap(data, 70, 45);
out.inside = model.addMark(data, 55);
out.twice = model.addMark(data, 10.2);
out.added = model.addMark(data, 40);
model.moveMark(data, 1, 60);
out.stopped = data.boundaries[1].position_px;
out.joined = model.addGap(data, 65, 75);
out.path = data;
result = out;
"""
    result = run(script, path)
    assert result["gap"] == {"index": 0, "removed": 2}
    assert (result["inside"], result["twice"], result["added"], result["stopped"]) == (-1, -1, 1, 45)
    assert result["path"]["gaps"] == [{"start_px": 45, "end_px": 75, "rings": None}]
    session_with([result["path"]])


def test_the_page_and_the_report_say_the_same_probability():
    percent = re.search(r"function percent\(.*?\n}", (STATIC / "ui.js").read_text(encoding="utf-8"), re.DOTALL)[0]
    rng = random.Random(3)
    values = [None, 0, 0.0099, 0.01, 0.29, 0.57, 0.98999, 0.99, 0.9949, 0.99949, 0.9995, 1]
    values += [rng.random() for _ in range(500)] + [1 - rng.random() / 50 for _ in range(500)]
    assert run(f"{percent}\nresult = data.map(percent);", values) == [dating.percent(value) for value in values]
