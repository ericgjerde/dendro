// The measuring model: paths, ring marks, gaps and rings. It contains no page
// code, so tests can run it alone. `ringsAlong` gives the same rings as
// `rings_along_path` in imaging/session.py.
//
// Positions are distances along a path in scan pixels, from the pith end.

export const MM_PER_INCH = 25.4;
export const MIN_SPACING = 0.5; // Two marks cannot be closer than this, in pixels.
export const MIN_PATH_LENGTH = 9;
// Widths beside the usual width of the ten nearest rings. In 190 dated series these limits find
// 78% of the rings with a missed edge and 82% of the falsely split rings, and flag 4% of the rest.
const WIDE = 1.7;
const NARROW = 0.45;
const MOVED = 1.5; // A mark that a path edit moves farther than this must be checked again.
export const LAST_RINGS = 15; // An error in these moves the last year, and the references cannot show it.
// How often an unchecked count was right, by the number of errors that the detector expected.
// These are the held-out radii in docs/imaging-validation.md.
export const RIGHT_COUNTS = [
  { below: 1, share: 0.77, words: "right in about 3 of 4 such cases" },
  { below: 2, share: 0.5, words: "right in about half of such cases" },
  { below: 4, share: 0.22, words: "right in about 1 of 5 such cases" },
  { below: 8, share: 0.04, words: "right in about 1 of 25 such cases" },
  { below: Infinity, share: 0, words: "almost never right in such cases" },
];
const TOO_MANY = 8; // From this many expected errors on, almost no unchecked count was right.
const TOO_DENSE = 10; // From this many in 100 marks on, the marks are not a good start for a correction.
const ENOUGH_MARKS = 50; // Fewer rings rarely get a date, so a path is not cut shorter than this.

export function mmPerPx(session) {
  return session.scale.dpi ? MM_PER_INCH / session.scale.dpi : null;
}

// ---------------------------------------------------------------------------
// Geometry

export function pathLength(points) {
  let length = 0;
  for (let i = 1; i < points.length; i++) {
    length += Math.hypot(points[i][0] - points[i - 1][0], points[i][1] - points[i - 1][1]);
  }
  return length;
}

/** Point and direction at a distance along the path. */
export function pointAt(points, distance) {
  let start = 0;
  let last = null;
  for (let i = 1; i < points.length; i++) {
    const [x, y] = points[i - 1];
    const dx = points[i][0] - x;
    const dy = points[i][1] - y;
    const length = Math.hypot(dx, dy);
    if (!length) continue;
    last = { x, y, dx: dx / length, dy: dy / length, start, length };
    if (distance <= start + length) break;
    start += length;
  }
  if (!last) return { x: points[0][0], y: points[0][1], dx: 1, dy: 0 };
  const along = distance - last.start;
  return { x: last.x + last.dx * along, y: last.y + last.dy * along, dx: last.dx, dy: last.dy };
}

/** Closest place on the path to a point: its position, its distance and its segment. */
export function nearestOnPath(points, x, y) {
  let best = { position: 0, distance: Infinity, segment: 0 };
  let start = 0;
  for (let i = 1; i < points.length; i++) {
    const [x0, y0] = points[i - 1];
    const dx = points[i][0] - x0;
    const dy = points[i][1] - y0;
    const squared = dx * dx + dy * dy;
    const length = Math.hypot(dx, dy); // As in pathLength. Another formula can place the end of a path behind its end.
    const share = squared ? Math.min(1, Math.max(0, ((x - x0) * dx + (y - y0) * dy) / squared)) : 0;
    const distance = Math.hypot(x - x0 - share * dx, y - y0 - share * dy);
    if (distance < best.distance) best = { position: start + share * length, distance, segment: i - 1 };
    start += length;
  }
  return best;
}

/** How far a place lies before the start or behind the end of a path, along the path. 0 for a place beside the path. */
function beyondEnds(points, x, y) {
  const { position } = nearestOnPath(points, x, y);
  if (position > 0 && position < pathLength(points)) return 0;
  const [end, next] = position > 0 ? [points.at(-1), points.at(-2)] : points;
  const [dx, dy] = [end[0] - next[0], end[1] - next[1]];
  return ((x - end[0]) * dx + (y - end[1]) * dy) / Math.hypot(dx, dy);
}

// ---------------------------------------------------------------------------
// Rings

/**
 * Turn marks, gaps and absent rings into rings, innermost first, one list for
 * each part. A gap with an unknown number of rings starts a new part.
 */
export function ringsAlong(path, scale) {
  const marks = path.boundaries;
  const parts = [[]];
  let joined = false;
  for (let i = 0; i + 1 < marks.length; i++) {
    const inner = marks[i];
    const outer = marks[i + 1];
    const touching = path.gaps.filter((gap) => gap.start_px < outer.position_px && gap.end_px > inner.position_px);
    if (touching.some((gap) => gap.rings === null)) {
      parts.push([]);
      joined = false;
      continue;
    }
    const rings = parts[parts.length - 1];
    const add = (kind, width, from, to, uncertain) =>
      rings.push({ number: rings.length + 1, kind, width, inner: from, outer: to, uncertain, interval: i });
    const uncertain = inner.uncertain || outer.uncertain;
    if (joined) {
      for (let n = 0; n < inner.absent; n++) add("absent", 0, inner.position_px, inner.position_px, inner.uncertain);
    }
    if (touching.length) {
      const count = 1 + touching.reduce((sum, gap) => sum + gap.rings - 1, 0);
      for (let n = 0; n < count; n++) add("missing", null, inner.position_px, outer.position_px, uncertain);
    } else {
      add("measured", (outer.position_px - inner.position_px) * scale, inner.position_px, outer.position_px, uncertain);
    }
    joined = true;
  }
  const kept = parts.filter((part) => part.length);
  kept.forEach((part, index) => part.forEach((ring) => (ring.part = index + 1)));
  return kept;
}

/** Key and rings of each series, with the same keys as the server uses. */
export function seriesOf(path, scale) {
  const parts = ringsAlong(path, scale);
  return parts.map((rings, index) => ({
    key: parts.length === 1 ? path.id : `${path.id}-${index + 1}`,
    path: path.id,
    rings,
  }));
}

/** Marks that a person should look at, in order, with the reason in words. */
export function placesToCheck(path, scale) {
  const marks = path.boundaries;
  const { weak_below: weak, missed, max_ring_width_mm: widest } = { weak_below: 0.5, missed: [], ...path.detection };
  const reasons = new Map();
  const add = (index, text) => {
    if (marks[index].checked) return;
    reasons.set(index, [...(reasons.get(index) ?? []), text]);
  };
  marks.forEach((mark, index) => {
    if (mark.confidence !== null && mark.confidence < weak) add(index, `The program is ${whole(mark.confidence)} sure that this is a ring edge.`);
    if (mark.uncertain) add(index, "This mark is uncertain.");
  });
  const parts = ringsAlong(path, scale ?? 1);
  for (const { start_px: start, end_px: end, probability } of marks.length ? missed : []) {
    // A mark or a gap that the user put there has answered the question.
    if (marks.some((mark) => mark.source !== "detected" && start < mark.position_px && mark.position_px < end)) continue;
    if (path.gaps.some((gap) => gap.start_px < end && start < gap.end_px)) continue;
    const outer = marks.findIndex((mark) => mark.position_px > (start + end) / 2);
    const ring = parts.flat().find((item) => item.interval === outer - 1);
    if (outer < 0) add(marks.length - 1, `One more ring edge may lie between this mark and the bark side (${whole(probability)}).`);
    else if (outer === 0) add(0, `One more ring edge may lie between the pith side and this mark (${whole(probability)}).`);
    else if (ring) add(outer, `Ring ${ring.number} may be two rings (${whole(probability)}). Look for a faint edge.`);
  }
  for (const part of parts) {
    const measured = part.filter((ring) => ring.kind === "measured");
    measured.forEach((ring, index) => {
      const near = measured.slice(Math.max(0, index - 5), index + 6).filter((other) => other !== ring);
      const usual = near.length < 4 ? null : median(near.map((other) => other.width));
      if (usual && ring.width > WIDE * usual) {
        const times = (ring.width / usual).toFixed(1);
        add(ring.interval + 1, `Ring ${ring.number} is ${times} times as wide as its neighbors. Look for a missed ring.`);
      } else if (scale && ring.width > widest) {
        add(ring.interval + 1, `Ring ${ring.number} is wider than ${widest} mm, the widest ring that you expect. Look for a missed ring.`);
      } else if (usual && ring.width < NARROW * usual) {
        add(ring.interval + 1, `Ring ${ring.number} is much narrower than its neighbors. Look for a false mark.`);
      }
    });
  }
  return [...reasons].sort((a, b) => a[0] - b[0]).map(([index, texts]) => ({ index, texts }));
}

/** The doubts of the detector about its marks between two places of a path, as a number of errors. */
function doubtsBetween({ boundaries, detection }, from, to) {
  const marks = boundaries.filter((mark) => mark.confidence !== null && from <= mark.position_px && mark.position_px < to);
  const missed = (detection?.missed ?? []).filter((item) => from <= item.start_px && item.start_px < to);
  return marks.reduce((sum, mark) => sum + 1 - mark.confidence, 0) + missed.reduce((sum, item) => sum + item.probability, 0);
}

/**
 * Where the good marks of a path begin, when most of the expected errors lie before this place.
 * Otherwise null. Wood without clear rings at the pith side is common, and a date can do without it.
 */
function goodMarksFrom(path) {
  const marks = path.boundaries.map((mark) => mark.position_px);
  const all = doubtsBetween(path, 0, Infinity);
  const errors = (from, to) => (path.detection.expected_errors * doubtsBetween(path, from, to)) / all;
  let best = { more: 0, first: 0 };
  for (let first = 1; all > 0 && first <= marks.length - ENOUGH_MARKS && 2 * first <= marks.length; first++) {
    const more = errors(0, marks[first]) - (TOO_DENSE / 100) * first; // Errors beyond the usual number.
    if (more > best.more) best = { more, first };
  }
  const { first } = best;
  const rest = first && errors(marks[first], Infinity);
  const good = first && 2 * rest <= path.detection.expected_errors && 100 * rest < TOO_DENSE * (marks.length - first);
  return good ? marks[first] : null;
}

/**
 * The errors that the detector expects in its own marks, in words, or null when it gave no number.
 * `advice` is "" for few errors, "check" for many errors on a long path, and "by hand" when so many
 * of the marks are wrong that a person does better without them. If only the marks before `from` are
 * that bad, it is "start".
 */
export function errorsInWords(path) {
  const expected = path.detection?.expected_errors ?? null;
  if (expected === null) return null;
  const count = Math.round(expected);
  const errors = expected < 1 ? "less than one wrong or missed mark" : `about ${count} wrong or missed ${count === 1 ? "mark" : "marks"}`;
  const { words } = RIGHT_COUNTS.find(({ below }) => expected < below);
  const dense = 100 * expected >= TOO_DENSE * path.detection.found;
  const from = expected >= TOO_MANY && dense ? goodMarksFrom(path) : null;
  return {
    text: `The program expects ${errors} on this path. A count without a check is ${words}.`,
    advice: expected < TOO_MANY ? "" : from !== null ? "start" : dense ? "by hand" : "check",
    from,
  };
}

/** Whether the last search spoke against the direction of the path and nobody has answered this yet. */
export const endsInDoubt = ({ detection, direction_confirmed: confirmed }) =>
  detection?.direction_agrees === false && !detection.swapped && !confirmed;

/** Whether the marks come from a search with the ends the other way round and nobody checked them. */
export const needsNewSearch = (path) => Boolean(path.detection?.swapped) && !path.reviewed;

/** Whether a person checked every ring and then the last ones one by one. The server uses the same rule. */
export const isReviewed = (path) => path.reviewed && path.last_rings_checked;

/**
 * A part of the path for a look at every ring: about `count` rings from the last mark at or before
 * `from`. A short rest at the bark side belongs to the last part. The path needs two marks.
 */
export function partFrom(path, from, count) {
  const marks = path.boundaries.map((mark) => mark.position_px);
  const end = marks.length - 1;
  const first = Math.min(Math.max(0, marks.findLastIndex((position) => position <= from)), end - 1);
  const last = first + count * 1.25 >= end ? end : first + count;
  return { start: marks[first], end: marks[last], rings: last - first, first: first === 0, last: last === end };
}

/** The last rings of a path, or all rings when there are fewer. */
export function lastRings(path) {
  return partFrom(path, path.boundaries.at(-1 - LAST_RINGS)?.position_px ?? 0, LAST_RINGS);
}

/** Cut and not rounded, like `percent` in ui.js, so that two texts about one mark name the same number. */
const whole = (share) => `${Math.floor(share * 100)}%`;

function median(values) {
  const sorted = [...values].sort((a, b) => a - b);
  const middle = sorted.length >> 1;
  return sorted.length % 2 ? sorted[middle] : (sorted[middle - 1] + sorted[middle]) / 2;
}

/** The mark on the outer side of a ring, and the range that shows rings `from` to `to`. */
export function ringRange(series, from, to) {
  const rings = series.rings.filter((ring) => ring.number >= from && ring.number <= to);
  if (!rings.length) return null;
  return { start: rings[0].inner, end: rings[rings.length - 1].outer };
}

// ---------------------------------------------------------------------------
// Marks

const round = (value) => Math.round(value * 100) / 100;

/** A position in steps of 1/100 pixel that never lies outside the path. */
export function placeOn(path, position) {
  return Math.min(Math.max(round(position), 0), pathLength(path.points));
}

export function newMark(position, values = {}) {
  return { position_px: round(position), source: "manual", confidence: null, uncertain: false, checked: true, absent: 0, ...values };
}

/** Add a mark. Returns its index, or -1 when a mark or a gap is already there. */
export function addMark(path, position, values = {}) {
  const place = placeOn(path, position);
  if (gapAt(path, place)) return -1;
  if (path.boundaries.some((mark) => Math.abs(mark.position_px - place) < MIN_SPACING)) return -1;
  const index = path.boundaries.filter((mark) => mark.position_px < place).length;
  path.boundaries.splice(index, 0, { ...newMark(place, values), position_px: place });
  return index;
}

/** Move a mark. It stays between its neighbors and outside every gap. */
export function moveMark(path, index, position) {
  const marks = path.boundaries;
  const current = marks[index].position_px;
  let low = index ? marks[index - 1].position_px + MIN_SPACING : 0;
  let high = index + 1 < marks.length ? marks[index + 1].position_px - MIN_SPACING : pathLength(path.points);
  for (const gap of path.gaps) {
    if (gap.end_px <= current) low = Math.max(low, gap.end_px);
    if (gap.start_px >= current) high = Math.min(high, gap.start_px);
  }
  if (low > high) return current;
  const place = Math.min(Math.max(round(position), low), high);
  marks[index] = { ...marks[index], position_px: place, checked: true };
  return place;
}

export function removeMark(path, index) {
  path.boundaries.splice(index, 1);
}

/** Forget the marks and the review of a path. Its gaps stay. */
export function removeAllMarks(path) {
  path.boundaries = [];
  path.detection = null;
  path.reviewed = path.last_rings_checked = false;
}

/** Replace all marks with the result of a detection. Marks inside a gap are left out. */
export function setDetected(path, { boundaries, ...found }, settings) {
  const marks = [];
  for (const item of boundaries) {
    const position = item.position_px;
    if (gapAt(path, position)) continue;
    if (marks.length && position - marks[marks.length - 1].position_px < MIN_SPACING) continue;
    marks.push(newMark(position, { position_px: position, source: "detected", confidence: item.confidence, checked: false }));
  }
  // When the rings speak against the direction, the person must look at the ends again, but only once.
  const { detection: earlier, direction_confirmed: confirmed } = path;
  const answered = confirmed && earlier?.direction_agrees === false && !earlier.swapped;
  if (found.direction_agrees === false && !answered) path.direction_confirmed = false;
  removeAllMarks(path);
  path.boundaries = marks;
  path.detection = { ...settings, ...found, found: boundaries.length, at: new Date().toISOString() };
}

// ---------------------------------------------------------------------------
// Gaps

export function gapAt(path, position) {
  return path.gaps.find((gap) => gap.start_px < position && position < gap.end_px) ?? null;
}

/**
 * Mark a damaged zone. A zone that overlaps another gap becomes one gap. Marks
 * inside the zone are removed, because no ring edge can be seen there.
 */
export function addGap(path, from, to) {
  const length = pathLength(path.points);
  let start = round(Math.max(0, Math.min(from, to)));
  let end = Math.min(length, round(Math.max(from, to)));
  if (end - start < 1) return null;
  const joined = path.gaps.filter((gap) => gap.start_px < end && gap.end_px > start);
  for (const gap of joined) {
    start = Math.min(start, gap.start_px);
    end = Math.max(end, gap.end_px);
  }
  const before = path.boundaries.length;
  path.gaps = path.gaps.filter((gap) => !joined.includes(gap));
  const index = path.gaps.filter((gap) => gap.start_px < start).length;
  path.gaps.splice(index, 0, { start_px: start, end_px: end, rings: null });
  path.boundaries = path.boundaries.filter((mark) => !(start < mark.position_px && mark.position_px < end));
  return { index, removed: before - path.boundaries.length };
}

/** Move one side of a gap. It stops at the next mark and at the next gap. */
export function moveGapEdge(path, index, side, position) {
  const gap = path.gaps[index];
  const marks = path.boundaries.map((mark) => mark.position_px);
  let place;
  if (side === "start") {
    const low = Math.max(0, path.gaps[index - 1]?.end_px ?? 0, ...marks.filter((value) => value <= gap.start_px));
    place = Math.min(Math.max(round(position), low), gap.end_px - 1);
  } else {
    const limit = path.gaps[index + 1]?.start_px ?? pathLength(path.points);
    const high = Math.min(limit, ...marks.filter((value) => value >= gap.end_px));
    place = Math.max(Math.min(round(position), high), gap.start_px + 1);
  }
  path.gaps[index] = { ...gap, [`${side}_px`]: place };
}

// ---------------------------------------------------------------------------
// Paths

export function newPath(paths, points) {
  const letters = "abcdefghijklmnopqrstuvwxyz";
  const id = [...letters].find((letter) => !paths.some((path) => path.id === letter));
  let name = id.toUpperCase();
  while (paths.some((path) => path.name === name)) name += "′";
  return {
    id,
    name,
    points: points.map(([x, y]) => [Math.round(x), Math.round(y)]),
    direction_confirmed: false,
    reviewed: false,
    last_rings_checked: false,
    boundaries: [],
    gaps: [],
    sapwood_px: null,
    edge: { pith: "unknown", outer_edge: "unknown", last_ring_complete: "unknown", unmeasured_outer_rings: 0 },
    detection: null,
  };
}

/** Exchange the pith end and the bark end. Every mark stays on its place in the scan. */
export function reversePath(path) {
  const length = pathLength(path.points);
  const turn = (value) => Math.min(Math.max(length - value, 0), length);
  const turnAll = (items) => items.map((item) => ({ ...item, start_px: turn(item.end_px), end_px: turn(item.start_px) })).reverse();
  path.points = [...path.points].reverse();
  path.boundaries = path.boundaries.map((mark) => ({ ...mark, position_px: turn(mark.position_px) })).reverse();
  path.gaps = turnAll(path.gaps);
  if (path.detection) {
    path.detection.missed = turnAll(path.detection.missed ?? []);
    path.detection.swapped = !path.detection.swapped;
  }
  if (path.sapwood_px !== null) path.sapwood_px = turn(path.sapwood_px);
  path.last_rings_checked = false; // The last rings are others now.
}

/**
 * Change the points of a path. Marks keep their place in the scan where the
 * path did not change. A mark that moved must be checked again.
 */
export function replacePoints(path, points) {
  const old = path.points;
  const length = pathLength(points);
  const carry = (position) => {
    const place = pointAt(old, position);
    return { ...nearestOnPath(points, place.x, place.y), outside: beyondEnds(points, place.x, place.y) > MOVED };
  };
  const result = { moved: 0, dropped: 0 };
  const doubts = doubtsBetween(path, 0, Infinity);
  const marks = [];
  for (const mark of path.boundaries) {
    const { position, distance, outside } = carry(mark.position_px);
    const previous = marks[marks.length - 1]?.position_px ?? -MIN_SPACING;
    // A mark outside the new path must not move to its end, because it would be a false ring there.
    if (outside || position < previous + MIN_SPACING || position > length) {
      result.dropped += 1;
      continue;
    }
    const moved = distance > MOVED;
    if (moved) result.moved += 1;
    marks.push({ ...mark, position_px: position, checked: mark.checked && !moved });
  }
  const gaps = [];
  for (const gap of path.gaps) {
    const start = Math.max(carry(gap.start_px).position, gaps[gaps.length - 1]?.end_px ?? 0);
    const end = carry(gap.end_px).position;
    if (end - start >= 1) gaps.push({ ...gap, start_px: start, end_px: end });
  }
  if (path.detection) {
    path.detection.missed = (path.detection.missed ?? [])
      .map((item) => ({ ...item, start_px: carry(item.start_px).position, end_px: carry(item.end_px).position }))
      .filter((item) => item.end_px - item.start_px >= 1);
  }
  path.points = points.map(([x, y]) => [x, y]);
  path.gaps = gaps;
  path.boundaries = marks.filter((mark) => !gapAt(path, mark.position_px));
  result.dropped += marks.length - path.boundaries.length;
  if (path.sapwood_px !== null) path.sapwood_px = carry(path.sapwood_px).position;
  if (result.moved || result.dropped) path.reviewed = path.last_rings_checked = false;
  if (result.dropped && doubts && path.detection?.expected_errors) {
    // The expected errors of the marks that are gone do not count any more.
    path.detection.expected_errors *= doubtsBetween(path, 0, Infinity) / doubts;
    path.detection.found = Math.max(0, path.detection.found - result.dropped);
  }
  return result;
}

/** Let the path end at its last mark, because the wood outside it is bark. The marks and the review stay. */
export function endAtLastMark(path) {
  const end = path.boundaries.at(-1).position_px;
  const { x, y } = pointAt(path.points, end);
  const inside = path.points.findIndex((_, index) => index > 0 && pathLength(path.points.slice(0, index + 1)) >= end);
  path.points = [...path.points.slice(0, inside), [x, y]];
  if (path.detection) {
    path.detection.missed = (path.detection.missed ?? [])
      .filter((item) => item.start_px < end)
      .map((item) => ({ ...item, end_px: Math.min(item.end_px, end) }));
  }
  if (path.sapwood_px !== null) path.sapwood_px = Math.min(path.sapwood_px, end);
}
