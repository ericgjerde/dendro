// The scan with its paths. Drag to move it, turn the wheel to zoom.

import { nearestOnPath, pathLength, pointAt, seriesOf } from "./model.js";
import { Surface, WOOD, font, label, outlined, wheelZoom } from "./surface.js";
import { scanTiles } from "./tiles.js";

const REACH = 10; // Distance to a handle, in screen pixels.
const LARGEST = 32;

export class ScanView {
  /**
   * `host` receives what the user does: movePoint(index, point), insertPoint(index, point),
   * selectPoint(index), pickPath(id, position), addDraftPoint(point), finishDraft(), setPair(points).
   */
  constructor(scan, host) {
    this.scan = scan;
    this.host = host;
    this.view = { x: 0, y: 0, scale: 1 };
    this.fitted = true;
    this.state = { paths: [], activeId: null, scale: null, pointIndex: -1, markIndex: -1, editable: false, window: null };
    this.tool = null; // null, "draw" for a new path or "pair" for two calibration points
    this.draft = [];
    this.pair = [];
    this.pointer = null;
    this.changed = null; // the points of the active path while one of them is dragged
    this.surface = new Surface(this, `The scan ${scan.file_name}`);
    this.tiles = scanTiles(scan, () => this.surface.redraw(true));
  }

  get element() {
    return this.surface.element;
  }

  /** Show other data. Only the marks are drawn again. */
  show(state) {
    Object.assign(this.state, state);
    this.surface.redraw();
  }

  setTool(tool) {
    this.tool = tool;
    this.draft = [];
    this.pointer = null;
    this.surface.marks.style.cursor = tool ? "crosshair" : "";
    this.surface.redraw();
  }

  close() {
    this.surface.close();
    this.tiles.close();
  }

  // -------------------------------------------------------------------------
  // View

  layout(width, height) {
    return { top: 0, height };
  }

  resized() {
    if (this.fitted) this.fit();
    else this.limit();
  }

  smallest() {
    return Math.min(this.surface.width / this.scan.width, this.surface.height / this.scan.height, 1) * 0.5;
  }

  fit() {
    const { width, height } = this.surface;
    const scale = Math.min(width / this.scan.width, height / this.scan.height) * 0.96;
    this.view = {
      x: (this.scan.width - width / scale) / 2,
      y: (this.scan.height - height / scale) / 2,
      scale,
    };
    this.fitted = true;
    this.surface.redraw(true);
  }

  /** Some part of the scan always stays in the middle of the view. */
  limit() {
    const { view, surface, scan } = this;
    const halfWidth = surface.width / view.scale / 2;
    const halfHeight = surface.height / view.scale / 2;
    view.x = Math.min(Math.max(view.x, -halfWidth), scan.width - halfWidth);
    view.y = Math.min(Math.max(view.y, -halfHeight), scan.height - halfHeight);
  }

  zoomAt(x, y, factor) {
    const { view } = this;
    const scale = Math.min(Math.max(view.scale * factor, this.smallest()), LARGEST);
    view.x += x / view.scale - x / scale;
    view.y += y / view.scale - y / scale;
    view.scale = scale;
    this.fitted = false;
    this.limit();
    this.surface.redraw(true);
  }

  zoom(factor) {
    this.zoomAt(this.surface.width / 2, this.surface.height / 2, factor);
  }

  pan(dx, dy) {
    this.view.x += dx / this.view.scale;
    this.view.y += dy / this.view.scale;
    this.fitted = false;
    this.limit();
    this.surface.redraw(true);
  }

  /** Bring a place into the view. Nothing moves when it is already well inside. */
  reveal(x, y) {
    if (this.fitted) return; // The whole scan is in view.
    const [sx, sy] = this.toScreen([x, y]);
    const { width, height } = this.surface;
    if (sx > 40 && sx < width - 40 && sy > 40 && sy < height - 40) return;
    const inner = (value, size) => Math.min(Math.max(value, size * 0.2), size * 0.8);
    this.view.x += (sx - inner(sx, width)) / this.view.scale;
    this.view.y += (sy - inner(sy, height)) / this.view.scale;
    this.limit();
    this.surface.redraw(true);
  }

  toScreen([x, y]) {
    return [(x - this.view.x) * this.view.scale, (y - this.view.y) * this.view.scale];
  }

  toScan(x, y) {
    return [x / this.view.scale + this.view.x, y / this.view.scale + this.view.y];
  }

  /** The nearest pixel of the scan. */
  pixel(x, y) {
    const [px, py] = this.toScan(x, y);
    return [
      Math.min(Math.max(Math.round(px), 0), this.scan.width - 1),
      Math.min(Math.max(Math.round(py), 0), this.scan.height - 1),
    ];
  }

  // -------------------------------------------------------------------------
  // Pointer

  active() {
    const path = this.state.paths.find((item) => item.id === this.state.activeId);
    return path && this.changed ? { ...path, points: this.changed } : path;
  }

  near(point, x, y, reach = REACH) {
    const [px, py] = this.toScreen(point);
    return Math.hypot(px - x, py - y) <= reach;
  }

  /** What lies under the pointer. */
  hit(x, y) {
    if (this.tool === "pair") {
      const index = this.pair.findIndex((point) => this.near(point, x, y));
      if (index >= 0) return { type: "pair", index };
    }
    if (this.tool) return null;
    const path = this.active();
    if (path && this.state.editable) {
      const index = path.points.findIndex((point) => this.near(point, x, y));
      if (index >= 0) return { type: "point", index };
      const middle = middles(path.points).findIndex(
        (point, i) => this.longEnough(path.points, i) && this.near(point, x, y),
      );
      if (middle >= 0) return { type: "middle", index: middle };
    }
    const [sx, sy] = this.toScan(x, y);
    for (const other of [path, ...this.state.paths.filter((item) => item !== path)]) {
      if (!other) continue;
      const place = nearestOnPath(other.points, sx, sy);
      if (place.distance * this.view.scale <= REACH) return { type: "path", id: other.id, position: place.position };
    }
    return null;
  }

  longEnough(points, index) {
    const [x0, y0] = this.toScreen(points[index]);
    const [x1, y1] = this.toScreen(points[index + 1]);
    return Math.hypot(x1 - x0, y1 - y0) > 60;
  }

  press(x, y) {
    const hit = this.hit(x, y);
    if (hit?.type === "pair") {
      return this.dragged(
        (point) => (this.pair = this.pair.with(hit.index, point)),
        () => this.host.setPair(this.pair),
        this.pair,
        (points) => (this.pair = points),
      );
    }
    if (hit?.type === "point" || hit?.type === "middle") {
      const { points } = this.active();
      const insert = hit.type === "middle";
      const index = insert ? hit.index + 1 : hit.index;
      if (!insert) this.host.selectPoint(index);
      const change = (point) => (insert ? points.toSpliced(index, 0, point) : points.with(index, point));
      return this.dragged(
        (point) => (this.changed = change(point)),
        (point) => (insert ? this.host.insertPoint(index, point) : this.host.movePoint(index, point)),
        null,
        () => (this.changed = null),
      );
    }
    const { x: startX, y: startY } = this.view;
    return {
      move: (px, py) => {
        this.view.x = startX - (px - x) / this.view.scale;
        this.view.y = startY - (py - y) / this.view.scale;
        this.fitted = false;
        this.limit();
        this.surface.redraw(true);
      },
      end: () => {},
      cancel: () => {},
    };
  }

  dragged(change, finish, before, restore) {
    return {
      move: (x, y) => {
        change(this.pixel(x, y));
        this.surface.redraw();
      },
      end: (x, y) => {
        this.changed = null;
        finish(this.pixel(x, y));
        this.surface.redraw();
      },
      cancel: () => {
        restore(before);
        this.surface.redraw();
      },
    };
  }

  click(x, y) {
    if (this.tool) {
      const [px, py] = this.toScan(x, y);
      if (px < -0.5 || py < -0.5 || px > this.scan.width - 0.5 || py > this.scan.height - 0.5) return;
      this.place(this.pixel(x, y));
      return;
    }
    const hit = this.hit(x, y);
    if (hit?.type === "point") this.host.selectPoint(hit.index);
    else if (hit?.type === "path") this.host.pickPath(hit.id, hit.position);
    else this.host.selectPoint(-1);
  }

  /** Put a point of the active tool on the scan. */
  place(point) {
    if (this.tool === "pair") {
      this.pair = this.pair.length === 2 ? [point] : [...this.pair, point];
      this.host.setPair(this.pair);
    } else if (this.tool === "draw") {
      const last = this.draft.at(-1);
      // The second click of a double-click is not another point.
      if (last && this.near(last, ...this.toScreen(point), 5)) return;
      this.draft = [...this.draft, point];
      this.host.addDraftPoint(this.draft);
    }
    this.surface.redraw();
  }

  dropLastPoint() {
    this.draft = this.draft.slice(0, -1);
    this.host.addDraftPoint(this.draft);
    this.surface.redraw();
  }

  doubleClick() {
    if (this.tool === "draw") this.host.finishDraft();
  }

  hover(x, y) {
    if (this.tool) {
      this.pointer = this.toScan(x, y);
      this.surface.redraw();
      return;
    }
    const type = this.hit(x, y)?.type;
    this.surface.marks.style.cursor = type === "point" || type === "middle" ? "move" : type === "path" ? "pointer" : "grab";
  }

  leave() {
    if (!this.pointer) return;
    this.pointer = null;
    this.surface.redraw();
  }

  wheel(x, y, dx, dy, event) {
    if (event.shiftKey) this.pan(dx || dy, 0);
    else this.zoomAt(x, y, wheelZoom(dy, event));
  }

  /** Move the crosshair of a tool with the keyboard. */
  nudgePointer(dx, dy) {
    const { width, height } = this.surface;
    const [x, y] = this.pointer ? this.toScreen(this.pointer) : [width / 2, height / 2];
    this.pointer = this.toScan(Math.min(Math.max(x + dx, 0), width), Math.min(Math.max(y + dy, 0), height));
    this.surface.redraw();
  }

  placeAtPointer() {
    if (this.pointer) this.place(this.pixel(...this.toScreen(this.pointer)));
  }

  // -------------------------------------------------------------------------
  // Drawing

  drawPicture(context, width, height, ratio) {
    this.tiles.draw(context, this.view, width, height, ratio);
  }

  drawMarks(context, width, height) {
    const active = this.active();
    if (this.tool && this.pointer) this.drawCross(context, width, height); // under every word
    for (const path of this.state.paths) if (path.id !== active?.id) this.drawPath(context, path, false);
    if (active) this.drawPath(context, active, true);
    if (this.tool === "draw") this.drawDraft(context);
    if (this.pair.length) this.drawPair(context);
    this.drawScaleBar(context, height);
  }

  drawPath(context, path, active) {
    const points = path.points.map((point) => this.toScreen(point));
    const trace = (target) => points.forEach(([x, y], index) => (index ? target.lineTo(x, y) : target.moveTo(x, y)));
    if (active && this.state.window) this.drawWindow(context, path);
    outlined(context, trace, { width: active ? 2.4 : 1.6, casing: active ? 2.4 : 1.6 });
    this.drawRings(context, path, active);
    this.drawEnds(context, path, points, active);
    if (active && this.state.editable) this.drawHandles(context, path, points);
  }

  /** The part of the path that the strip shows. */
  drawWindow(context, path) {
    const { start, end } = this.state.window;
    const length = pathLength(path.points);
    const from = Math.max(0, start);
    const to = Math.min(length, end);
    if (to <= from) return;
    context.beginPath();
    context.moveTo(...this.toScreen(xy(pointAt(path.points, from))));
    let at = 0;
    for (let i = 1; i < path.points.length; i++) {
      at += Math.hypot(path.points[i][0] - path.points[i - 1][0], path.points[i][1] - path.points[i - 1][1]);
      if (at > from && at < to) context.lineTo(...this.toScreen(path.points[i]));
    }
    context.lineTo(...this.toScreen(xy(pointAt(path.points, to))));
    context.lineCap = "round";
    context.lineWidth = 15;
    context.strokeStyle = "rgba(255, 255, 255, 0.42)";
    context.stroke();
    context.lineCap = "butt";
  }

  drawRings(context, path, active) {
    const marks = path.boundaries;
    const { width, height } = this.surface;
    const inside = ([x, y]) => x > -40 && y > -40 && x < width + 40 && y < height + 40;
    const along = (position) => {
      const place = pointAt(path.points, position);
      return { at: this.toScreen(xy(place)), dx: place.dx, dy: place.dy };
    };
    const cross = (position, reach) => {
      const { at, dx, dy } = along(position);
      if (!inside(at)) return;
      context.moveTo(at[0] - dy * reach, at[1] + dx * reach);
      context.lineTo(at[0] + dy * reach, at[1] - dx * reach);
    };
    for (const gap of path.gaps) {
      const [x0, y0] = along(gap.start_px).at;
      const [x1, y1] = along(gap.end_px).at;
      outlined(context, (target) => (target.moveTo(x0, y0), target.lineTo(x1, y1)), {
        color: WOOD.ink,
        width: 7,
        casing: 2,
        dash: [3, 3],
      });
    }
    if (marks.length > 1) {
      const spacing = ((marks.at(-1).position_px - marks[0].position_px) / (marks.length - 1)) * this.view.scale;
      const every = spacing >= 5 ? 1 : spacing >= 0.7 ? 10 : 50;
      const numbers = ringNumbers(path);
      outlined(
        context,
        () => marks.forEach((mark, index) => numbers[index] % every === 0 && cross(mark.position_px, numbers[index] % 10 ? 5 : 9)),
        { width: active ? 1.6 : 1.1, casing: 1.6 },
      );
      const step = active && [10, 50, 100].find((count) => count * spacing > 46);
      let last = null;
      for (const [index, number] of step ? numbers.entries() : []) {
        if (!number || number % step) continue;
        const { at, dx, dy } = along(marks[index].position_px);
        const [x, y] = [at[0] + dy * 24, at[1] - dx * 24];
        // Between narrow rings, a number would cover the one before it.
        if (!inside(at) || (last && Math.hypot(x - last[0], y - last[1]) < 36)) continue;
        label(context, String(number), x, y, { size: 11 });
        last = [x, y];
      }
    }
    const chosen = active && marks[this.state.markIndex];
    if (chosen) {
      outlined(context, () => cross(chosen.position_px, 17), { width: 3.4, casing: 2.6 });
    }
    if (path.sapwood_px !== null) {
      const { at, dx, dy } = along(path.sapwood_px);
      outlined(context, () => cross(path.sapwood_px, 14), { color: WOOD.ink, width: 2, dash: [4, 3] });
      if (active) label(context, "Sapwood", at[0] - dy * 26, at[1] + dx * 26, { size: 11 });
    }
  }

  drawEnds(context, path, points, active) {
    const { width } = this.surface;
    const place = ([x, y], { dx, dy }, way, text) => {
      const out = dx * way;
      const align = out > 0.3 ? "right" : out < -0.3 ? "left" : "center";
      const limit = x >= 0 && x <= width ? width : 0;
      const room = align === "center" ? Infinity : align === "right" ? width - x : x;
      context.font = font(12, 600);
      // Without room behind the end, the name stands beside the path, across from the ring numbers.
      const beside = limit && room < context.measureText(text).width + 30;
      const at = beside ? [x - dy * 26, y + dx * 26] : [x + out * 14, y + dy * way * 20];
      label(context, text, ...at, { align, strong: active, limit });
    };
    if (active) place(points[0], pointAt(path.points, 0), -1, `${path.name}: pith side`);
    // Several paths often start close together at the pith, so the other names stand at the bark side.
    place(points.at(-1), pointAt(path.points, pathLength(path.points)), 1, active ? "Bark side" : path.name);
  }

  drawHandles(context, path, points) {
    middles(path.points).forEach((point, index) => {
      if (!this.longEnough(path.points, index)) return;
      const [x, y] = this.toScreen(point);
      circle(context, x, y, 6.5, WOOD.light, WOOD.mark, 1.6);
      context.beginPath();
      context.moveTo(x - 3, y);
      context.lineTo(x + 3, y);
      context.moveTo(x, y - 3);
      context.lineTo(x, y + 3);
      context.stroke();
    });
    points.forEach(([x, y], index) => {
      const chosen = index === this.state.pointIndex;
      const side = chosen ? 15 : 12;
      context.beginPath();
      context.rect(x - side / 2, y - side / 2, side, side);
      context.fillStyle = chosen ? WOOD.mark : WOOD.light;
      context.fill();
      context.lineWidth = 2.4;
      context.strokeStyle = chosen ? WOOD.light : WOOD.mark;
      context.stroke();
    });
  }

  drawDraft(context) {
    const points = this.draft.map((point) => this.toScreen(point));
    const next = this.pointer && this.toScreen(this.pointer);
    if (points.length) {
      if (next) {
        outlined(context, (target) => (target.moveTo(...points.at(-1)), target.lineTo(...next)), { width: 2, dash: [6, 5] });
      }
      outlined(context, (target) =>
        points.forEach(([x, y], index) => (index ? target.lineTo(x, y) : target.moveTo(x, y))),
      );
      points.forEach(([x, y]) => circle(context, x, y, 6, WOOD.light, WOOD.mark, 2.4));
      label(context, "Pith side", points[0][0], points[0][1] - 20, { strong: true });
    }
    if (next) {
      label(context, points.length ? "Next point or bark side" : "Pith side", next[0], next[1] + 24, { limit: this.surface.width });
    }
  }

  drawPair(context) {
    const points = this.pair.map((point) => this.toScreen(point));
    if (points.length === 1 && this.pointer) points.push(this.toScreen(this.pointer));
    if (points.length === 2) {
      outlined(context, (target) => (target.moveTo(...points[0]), target.lineTo(...points[1])), { width: 2, dash: [8, 4] });
    }
    points.slice(0, this.pair.length).forEach(([x, y], index) => {
      outlined(context, (target) => {
        target.moveTo(x - 11, y);
        target.lineTo(x + 11, y);
        target.moveTo(x, y - 11);
        target.lineTo(x, y + 11);
      });
      label(context, String(index + 1), x + 12, y - 14, { align: "right", strong: true });
    });
  }

  drawCross(context, width, height) {
    const [x, y] = this.toScreen(this.pointer);
    context.strokeStyle = "rgba(255, 255, 255, 0.6)";
    context.lineWidth = 1;
    context.beginPath();
    context.moveTo(0, y);
    context.lineTo(width, y);
    context.moveTo(x, 0);
    context.lineTo(x, height);
    context.stroke();
  }

  drawScaleBar(context, height) {
    if (!this.state.scale) return;
    const perMm = this.view.scale / this.state.scale;
    const length = [0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100].find((mm) => mm * perMm >= 70);
    if (!length) return;
    const width = length * perMm;
    const [x, y] = [18, height - 20];
    context.beginPath();
    context.roundRect(x - 9, y - 24, width + 18, 34, 5);
    context.fillStyle = "rgba(255, 255, 255, 0.92)";
    context.fill();
    context.strokeStyle = WOOD.ink;
    context.lineWidth = 2;
    context.beginPath();
    context.moveTo(x, y - 6);
    context.lineTo(x, y);
    context.lineTo(x + width, y);
    context.lineTo(x + width, y - 6);
    context.stroke();
    context.fillStyle = WOOD.ink;
    context.font = font(12, 600);
    context.textAlign = "center";
    context.textBaseline = "alphabetic";
    context.fillText(`${length} mm`, x + width / 2, y - 8);
  }
}

const xy = ({ x, y }) => [x, y];

/** The number of the ring that ends at each mark, as on the strip. The first mark of a series has 0. */
function ringNumbers(path) {
  const numbers = path.boundaries.map(() => 0);
  for (const { rings } of seriesOf(path, 1)) for (const ring of rings) numbers[ring.interval + 1] = ring.number;
  return numbers;
}

const middles = (points) =>
  points.slice(1).map(([x, y], index) => [(x + points[index][0]) / 2, (y + points[index][1]) / 2]);

function circle(context, x, y, radius, fill, stroke, width) {
  context.beginPath();
  context.arc(x, y, radius, 0, 2 * Math.PI);
  context.fillStyle = fill;
  context.fill();
  context.strokeStyle = stroke;
  context.lineWidth = width;
  context.stroke();
}
