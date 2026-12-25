// The path straightened to a horizontal strip, pith side on the left. Ring marks
// are vertical lines that the user can move. Lanes from top to bottom: ring
// numbers, the wood, ring widths, brightness, and an overview of the whole path.

import * as api from "./api.js";
import { gapAt, moveGapEdge, moveMark, pathLength, placeOn, seriesOf } from "./model.js";
import { Surface, WOOD, font, hatch, label, outlined, themeColor, wheelZoom } from "./surface.js";
import { stripTiles } from "./tiles.js";

const NUMBERS = 36;
const WIDTHS = 60;
const PROFILE = 44;
const OVERVIEW = 24;
const SPACE = 7;
const REACH = 7; // Distance to a mark, in screen pixels.
const LARGEST = 24;
const SIDE = 14; // Free space at both ends of the overview.

export class StripView {
  /**
   * `host` receives what the user does: select(selection), edit(action, change, merge),
   * addMark(position), addGap(from, to), setSapwood(position), viewed({start, end}), hover(text).
   * A selection is {type: "mark", index}, {type: "gap", index} or {type: "place", position}.
   */
  constructor(scan, host) {
    this.scan = scan;
    this.host = host;
    this.start = 0;
    this.scale = 1;
    this.fitted = true;
    this.path = null;
    this.preview = null; // the path while a mark is dragged
    this.series = [];
    this.flagged = new Map();
    this.selection = null;
    this.band = null; // rings that another page asked to look at
    this.tool = null; // null, "gap" or "sapwood"
    this.zone = null;
    this.pointer = null;
    this.profile = [];
    this.line = "";
    this.surface = new Surface(this, "Straightened path");
  }

  get element() {
    return this.surface.element;
  }

  get length() {
    return this.path ? pathLength(this.path.points) : 1;
  }

  /** Show a path. `scale` is mm per pixel or null. `places` are the marks to check. */
  show({ path, scale, places, selection, band, tool }) {
    const line = path ? JSON.stringify(path.points) : "";
    const sameLine = line === this.line;
    const samePath = path?.id === this.path?.id;
    Object.assign(this, { path, mm: scale, selection, band, tool });
    this.preview = null;
    this.flagged = new Map(places.map((place) => [place.index, place.texts]));
    this.series = path ? seriesOf(path, scale ?? 1) : [];
    this.surface.marks.style.cursor = tool ? "crosshair" : "";
    const measured = Boolean(path?.boundaries.length);
    if (measured !== this.measured) {
      this.measured = measured;
      this.surface.resize();
    }
    if (!sameLine) {
      this.line = line;
      this.loadPicture();
      if (!samePath || this.fitted) this.fit();
      else this.limit();
    }
    this.surface.redraw(!sameLine);
  }

  loadPicture() {
    this.tiles?.close();
    this.tiles = null;
    this.profile = [];
    if (!this.path) return;
    const { points } = this.path;
    const { line } = this;
    this.tiles = stripTiles(this.scan, points, this.length, () => this.surface.redraw(true));
    api
      .post(`/api/scans/${this.scan.id}/profile`, { points })
      .then(({ values }) => {
        if (line !== this.line) return;
        this.profile = values;
        this.brightness = usualRange(values);
        this.surface.redraw();
      })
      .catch(() => {}); // The strip works without its brightness line.
  }

  close() {
    this.surface.close();
    this.tiles?.close();
  }

  // -------------------------------------------------------------------------
  // View

  /** Without marks there are no numbers and no widths, so the wood gets their space. */
  layout(width, height) {
    const numbers = this.measured ? NUMBERS : SPACE;
    const bars = this.measured ? WIDTHS : 0;
    const profile = height >= 280 ? PROFILE : 0;
    const wood = Math.max(60, height - numbers - bars - profile - OVERVIEW - 3 * SPACE);
    const widths = numbers + wood + SPACE;
    this.lanes = {
      wood: { top: numbers, height: wood },
      widths: { top: widths, height: bars },
      profile: { top: widths + bars, height: profile },
      overview: { top: height - OVERVIEW, height: OVERVIEW },
    };
    return this.lanes.wood;
  }

  resized() {
    if (this.fitted) return this.fit();
    if (this.atEnd) this.start = this.length; // The bark side stays in view when the window gets narrower.
    this.limit();
  }

  smallest() {
    return (this.surface.width - 2 * SIDE) / this.length;
  }

  fit() {
    if (!this.surface.width) return;
    this.scale = Math.min(this.smallest(), LARGEST);
    this.fitted = true;
    this.limit();
  }

  limit() {
    const { width } = this.surface;
    if (!width) return;
    this.scale = Math.min(Math.max(this.scale, this.smallest()), LARGEST);
    const free = SIDE / this.scale;
    const last = this.length + free - width / this.scale;
    this.atEnd = this.start >= last;
    this.start = Math.max(Math.min(this.start, last), -free);
    this.surface.redraw(true);
    this.host.viewed({ start: this.start, end: this.start + width / this.scale });
  }

  zoomAt(x, y, factor) {
    const position = this.positionAt(x);
    this.scale = Math.min(Math.max(this.scale * factor, this.smallest()), LARGEST);
    this.start = position - x / this.scale;
    this.fitted = this.scale <= this.smallest() * 1.001;
    this.limit();
  }

  /** Zoom around the selected mark, or around the middle. */
  zoom(factor) {
    const x = this.selected() === null ? NaN : this.x(this.selected());
    this.zoomAt(x > 0 && x < this.surface.width ? x : this.surface.width / 2, 0, factor);
  }

  scrollTo(start) {
    this.start = start;
    this.limit();
  }

  pan(dx) {
    this.scrollTo(this.start + dx / this.scale);
  }

  centerOn(position) {
    this.scrollTo(position - this.surface.width / this.scale / 2);
  }

  /** Position of the selection, or null. */
  selected() {
    const { selection, path } = this;
    if (!selection || !path) return null;
    if (selection.type === "mark") return path.boundaries[selection.index]?.position_px ?? null;
    if (selection.type === "gap") {
      const gap = path.gaps[selection.index];
      return gap ? (gap.start_px + gap.end_px) / 2 : null;
    }
    return selection.position;
  }

  /** Bring a position into view, close enough to work on the rings around it. */
  reveal(position, { close = false } = {}) {
    const usual = this.usualRing();
    if (close && usual && usual * this.scale < 30) {
      this.scale = Math.min(44 / usual, LARGEST);
      this.fitted = false;
      this.centerOn(position);
      return;
    }
    const x = this.x(position);
    if (x < this.surface.width * 0.1 || x > this.surface.width * 0.9) this.centerOn(position);
  }

  /** Show the range from `start` to `end`, with `room` on both sides. Usually this shows some more rings. */
  revealRange(start, end, room = Math.max((this.usualRing() || 20) * 6, (end - start) * 0.4)) {
    this.scale = Math.min(this.surface.width / (end - start + 2 * room), LARGEST);
    this.fitted = false;
    this.centerOn((start + end) / 2);
  }

  usualRing() {
    const marks = this.path?.boundaries ?? [];
    return marks.length > 1 ? (marks.at(-1).position_px - marks[0].position_px) / (marks.length - 1) : 0;
  }

  x(position) {
    return (position - this.start) * this.scale;
  }

  positionAt(x) {
    return Math.min(Math.max(x / this.scale + this.start, 0), this.length);
  }

  // -------------------------------------------------------------------------
  // Pointer

  hit(x, y) {
    const { path, lanes } = this;
    if (!path) return null;
    if (y >= lanes.overview.top - SPACE / 2) return { type: "overview" };
    if (this.tool) return null;
    if (path.sapwood_px !== null && y < lanes.wood.top && Math.abs(this.x(path.sapwood_px) - x) <= REACH) {
      return { type: "sapwood" };
    }
    if (y > lanes.wood.top + lanes.wood.height) return { type: "ring" };
    let best = null;
    path.boundaries.forEach((mark, index) => {
      // The selected mark wins when two marks are close to each other.
      const chosen = this.selection?.type === "mark" && this.selection.index === index;
      const distance = Math.abs(this.x(mark.position_px) - x) - (chosen ? 2 : 0);
      if (distance <= REACH && (!best || distance < best.distance)) best = { type: "mark", index, distance };
    });
    path.gaps.forEach((gap, index) => {
      for (const side of ["start", "end"]) {
        const distance = Math.abs(this.x(gap[`${side}_px`]) - x);
        if (distance <= REACH && (!best || distance < best.distance)) best = { type: "edge", index, side, distance };
      }
    });
    if (best) return best;
    const position = this.positionAt(x);
    const gap = path.gaps.indexOf(gapAt(path, position));
    return gap >= 0 ? { type: "gap", index: gap } : { type: "wood", position };
  }

  press(x, y) {
    const hit = this.hit(x, y);
    if (hit?.type === "overview") {
      this.centerOn(this.overviewPosition(x));
      return { move: (px) => this.centerOn(this.overviewPosition(px)), end: () => {}, cancel: () => {} };
    }
    if (this.tool === "gap") {
      const from = this.positionAt(x);
      const show = (zone) => {
        this.zone = zone;
        this.surface.redraw();
      };
      return {
        move: (px) => show([from, this.positionAt(px)]),
        end: (px) => (show(null), this.host.addGap(from, this.positionAt(px))),
        cancel: () => show(null),
      };
    }
    if (hit?.type === "mark") {
      this.host.select({ type: "mark", index: hit.index });
      const origin = this.path.boundaries[hit.index].position_px - x / this.scale;
      return this.change("Moved a ring mark", (path, px) => moveMark(path, hit.index, origin + px / this.scale));
    }
    if (hit?.type === "edge") {
      this.host.select({ type: "gap", index: hit.index });
      return this.change("Changed a gap", (path, px) => moveGapEdge(path, hit.index, hit.side, this.positionAt(px)));
    }
    if (hit?.type === "sapwood") {
      return this.change("Moved the sapwood boundary", (path, px) => {
        path.sapwood_px = placeOn(path, this.positionAt(px));
      });
    }
    const { start } = this;
    return {
      move: (px) => this.scrollTo(start - (px - x) / this.scale),
      end: () => {},
      cancel: () => this.scrollTo(start),
    };
  }

  /** Drag something: show each step on a copy and store the last one. */
  change(action, edit) {
    const before = this.path;
    const at = (px) => {
      const copy = { ...before, boundaries: [...before.boundaries], gaps: [...before.gaps] };
      edit(copy, px);
      return copy;
    };
    const show = (path) => {
      this.preview = path;
      this.series = seriesOf(path ?? before, this.mm ?? 1);
      this.surface.redraw();
    };
    return {
      move: (px) => show(at(px)),
      end: (px) => {
        show(null);
        this.host.edit(action, (path) => void edit(path, px));
      },
      cancel: () => show(null),
    };
  }

  click(x, y) {
    if (!this.path) return;
    const hit = this.hit(x, y);
    if (this.tool === "sapwood") this.host.setSapwood(this.positionAt(x));
    else if (hit?.type === "gap" || hit?.type === "edge") this.host.select({ type: "gap", index: hit.index });
    else if (hit?.type === "wood") this.host.select({ type: "place", position: hit.position });
    else if (hit?.type === "ring") {
      const outer = this.path.boundaries.findIndex((mark) => mark.position_px > this.positionAt(x));
      if (outer > 0) this.host.select({ type: "mark", index: outer });
    }
  }

  doubleClick(x, y) {
    if (!this.tool && this.path && ["wood", "ring"].includes(this.hit(x, y)?.type)) {
      this.host.addMark(this.positionAt(x));
    }
  }

  hover(x, y) {
    this.pointer = x;
    if (!this.tool) {
      const type = this.hit(x, y)?.type;
      const moves = type === "mark" || type === "edge" || type === "sapwood";
      this.surface.marks.style.cursor = moves ? "ew-resize" : type === "ring" || type === "overview" ? "pointer" : "";
    }
    const ring = this.ringAt(this.positionAt(x));
    this.host.hover(ring ? this.ringText(ring) : "");
    this.surface.redraw();
  }

  leave() {
    this.pointer = null;
    this.host.hover("");
    this.surface.redraw();
  }

  wheel(x, y, dx, dy, event) {
    if (event.shiftKey || Math.abs(dx) > Math.abs(dy)) this.pan(dx || dy);
    else this.zoomAt(x, y, wheelZoom(dy, event));
  }

  // -------------------------------------------------------------------------
  // Rings

  /** The ring whose outer edge is this mark, or null for the first mark. */
  ringOfMark(index) {
    for (const { rings } of this.series) {
      const ring = rings.findLast((item) => item.interval === index - 1 && item.kind !== "absent");
      if (ring) return ring;
    }
    return null;
  }

  ringAt(position) {
    for (const { rings } of this.series) {
      const ring = rings.find((item) => item.kind !== "absent" && item.inner <= position && position < item.outer);
      if (ring) return ring;
    }
    return null;
  }

  /** The rings between two positions, in words. */
  rangeText(start, end) {
    const rings = this.series.flatMap((part) => part.rings);
    const inside = rings.filter((ring) => ring.inner >= start && ring.outer <= end);
    if (!inside.length) return "";
    const [from, to] = [inside[0], inside.at(-1)];
    if (this.series.length > 1) return `From part ${from.part}, ring ${from.number}, to part ${to.part}, ring ${to.number}`;
    return `Rings ${from.number} to ${to.number} of ${rings.length}`;
  }

  ringText(ring) {
    const part = this.series.length > 1 ? `Part ${ring.part}, ring ${ring.number}` : `Ring ${ring.number}`;
    if (ring.kind === "missing") return `${part}: no width, because of the gap`;
    return this.mm ? `${part}: ${ring.width.toFixed(2)} mm` : `${part}: ${Math.round(ring.width)} pixels`;
  }

  // -------------------------------------------------------------------------
  // Drawing

  drawPicture(context, width, height, ratio) {
    this.tiles?.draw(context, { x: this.start, y: -height / 2 / this.scale, scale: this.scale }, width, height, ratio);
  }

  drawMarks(context, width) {
    const path = this.preview ?? this.path;
    if (!path) return;
    this.drawBand(context);
    this.drawLine(context, width);
    this.drawGaps(context, path);
    if (path.sapwood_px !== null) this.drawSapwood(context, path.sapwood_px);
    this.drawRingMarks(context, path);
    this.drawWords(context, path, width);
    this.drawNumbers(context, width);
    this.drawWidths(context, width);
    this.drawProfile(context, width);
    this.drawPlaces(context, path);
    this.drawOverview(context, path, width);
  }

  /** The path itself. When rings run at a slant, a mark meets its ring edge only on this line. */
  drawLine(context, width) {
    const { top, height } = this.lanes.wood;
    const y = Math.round(top + height / 2) + 0.5;
    context.beginPath();
    context.moveTo(Math.max(0, this.x(0)), y);
    context.lineTo(Math.min(width, this.x(this.length)), y);
    // Light for dark wood, blue for light wood. Both are thin, because the ring edges are judged here.
    for (const [color, wide] of [["rgba(255, 255, 255, 0.45)", 3], ["rgba(20, 88, 184, 0.8)", 1]]) {
      context.strokeStyle = color;
      context.lineWidth = wide;
      context.stroke();
    }
  }

  /** Ring marks that lie in the view, with their index. */
  visible(path) {
    const low = this.start - 12 / this.scale;
    const high = this.start + (this.surface.width + 12) / this.scale;
    const list = [];
    path.boundaries.forEach((mark, index) => {
      if (mark.position_px >= low && mark.position_px <= high) list.push({ mark, index, x: this.x(mark.position_px) });
    });
    return list;
  }

  drawRingMarks(context, path) {
    const { top, height } = this.lanes.wood;
    const bottom = top + height;
    const spacing = this.usualRing() * this.scale;
    const all = this.visible(path);
    const special = ({ mark, index }) => this.flagged.has(index) || mark.uncertain || mark.absent > 0;
    const plain = all.filter((item) => !special(item));

    // The middle of the strip stays free, because the ring edge is judged there.
    const end = spacing >= 9 ? height * 0.3 : Math.min(16, height * 0.12);
    outlined(
      context,
      (target) => {
        for (const { x } of plain) {
          target.moveTo(x, top);
          target.lineTo(x, top + end);
          target.moveTo(x, bottom - end);
          target.lineTo(x, bottom);
        }
      },
      { width: spacing >= 9 ? 1.8 : 1.2, casing: spacing >= 5 ? 1.8 : 0.8 },
    );
    if (spacing >= 14) {
      context.beginPath();
      for (const { x } of plain) {
        context.moveTo(x, top + end);
        context.lineTo(x, bottom - end);
      }
      context.strokeStyle = "rgba(20, 88, 184, 0.55)";
      context.lineWidth = 1;
      context.stroke();
    }

    for (const item of all.filter(special)) {
      const { mark, index, x } = item;
      const toCheck = this.flagged.has(index);
      outlined(context, (target) => (target.moveTo(x, top), target.lineTo(x, bottom)), {
        color: toCheck ? WOOD.check : WOOD.mark,
        width: 1.8,
        dash: toCheck || mark.uncertain ? [6, 5] : [],
      });
    }

    const chosen = this.selection?.type === "mark" && path.boundaries[this.selection.index];
    if (chosen) {
      const x = this.x(chosen.position_px);
      const color = this.flagged.has(this.selection.index) ? WOOD.check : WOOD.mark;
      outlined(
        context,
        (target) => {
          target.moveTo(x, top - 5);
          target.lineTo(x, top + end);
          target.moveTo(x, bottom - end);
          target.lineTo(x, bottom);
        },
        { color, width: 4, casing: 3 },
      );
      outlined(context, (target) => (target.moveTo(x, top + end), target.lineTo(x, bottom - end)), { color, width: 1.4, casing: 1.4 });
      for (const [y, turn] of [[top - 6, 1], [bottom + 6, -1]]) {
        context.beginPath();
        context.moveTo(x - 8, y - 5 * turn);
        context.lineTo(x + 8, y - 5 * turn);
        context.lineTo(x, y + 6 * turn);
        context.closePath();
        context.fillStyle = themeColor("accent");
        context.fill();
      }
    }

    for (const { mark, index, x } of all.filter(special)) {
      if (this.flagged.has(index)) this.drawDiamond(context, x, top + 13);
      if (mark.uncertain) this.drawSign(context, x, bottom - 13, "?");
      if (mark.absent) this.drawSign(context, x, bottom - (mark.uncertain ? 35 : 13), mark.absent > 1 ? `0 × ${mark.absent}` : "0");
    }
  }

  drawDiamond(context, x, y) {
    context.beginPath();
    context.moveTo(x, y - 9);
    context.lineTo(x + 9, y);
    context.lineTo(x, y + 9);
    context.lineTo(x - 9, y);
    context.closePath();
    context.fillStyle = WOOD.check;
    context.fill();
    context.strokeStyle = WOOD.light;
    context.lineWidth = 2;
    context.stroke();
    context.fillStyle = WOOD.light;
    context.font = font(12, 700);
    context.textAlign = "center";
    context.textBaseline = "middle";
    context.fillText("!", x, y + 0.5);
  }

  drawSign(context, x, y, text) {
    label(context, text, x, y, { size: 12 });
  }

  /** The gaps, and the zone that the user is marking now. */
  zones(path) {
    const zones = path.gaps.map((gap, index) => ({
      from: gap.start_px,
      to: gap.end_px,
      chosen: this.selection?.type === "gap" && this.selection.index === index,
      text: gap.rings === null ? "Gap, rings not known" : gap.rings === 1 ? "Gap in one ring" : `Gap across ${gap.rings} rings`,
    }));
    if (this.zone) zones.push({ from: Math.min(...this.zone), to: Math.max(...this.zone), chosen: true, text: "Gap" });
    return zones.filter((zone) => this.x(zone.to) >= 0 && this.x(zone.from) <= this.surface.width);
  }

  drawGaps(context, path) {
    const { top, height } = this.lanes.wood;
    for (const { from, to, chosen } of this.zones(path)) {
      const x0 = this.x(from);
      const x1 = this.x(to);
      context.fillStyle = "rgba(255, 255, 255, 0.5)";
      context.fillRect(x0, top, x1 - x0, height);
      hatch(context, x0, top, x1 - x0, height, "rgba(16, 26, 39, 0.75)");
      context.strokeStyle = chosen ? WOOD.mark : WOOD.ink;
      context.lineWidth = chosen ? 3.5 : 1.5;
      context.strokeRect(x0, top + 1, x1 - x0, height - 2);
    }
  }

  drawSapwood(context, position) {
    const { top, height } = this.lanes.wood;
    const x = this.x(position);
    outlined(context, (target) => (target.moveTo(x, top - 12), target.lineTo(x, top + height)), {
      color: WOOD.ink,
      width: 2,
      dash: [9, 4],
    });
  }

  /** Rings that the dating or the comparison asks to look at. */
  drawBand(context) {
    if (!this.band) return;
    const { top, height } = this.lanes.wood;
    const x0 = this.x(this.band.start);
    const x1 = this.x(this.band.end);
    context.fillStyle = themeColor("accent");
    context.globalAlpha = 0.16;
    context.fillRect(x0, 0, x1 - x0, top);
    context.globalAlpha = 1;
    context.strokeStyle = themeColor("accent");
    context.lineWidth = 3;
    context.beginPath();
    context.moveTo(x0, 0);
    context.lineTo(x0, top + height);
    context.moveTo(x1, 0);
    context.lineTo(x1, top + height);
    context.stroke();
  }

  /** Ring numbers, and one, two or three dots at every 10th, 50th and 100th ring. */
  drawNumbers(context, width) {
    const base = NUMBERS;
    const spacing = this.usualRing() * this.scale;
    const every = spacing >= 40 ? 1 : spacing >= 8 ? 5 : 10;
    const rank = ({ number }) => (number % 100 === 0 ? 0 : number % 50 === 0 ? 1 : number % 10 === 0 ? 2 : 3);
    const shown = [];
    for (const { rings } of this.series) {
      for (const ring of rings) {
        if (ring.kind !== "measured") continue;
        const x0 = this.x(ring.inner);
        const x1 = this.x(ring.outer);
        if (x1 >= 0 && x0 <= width && ring.number % every === 0) shown.push({ x: (x0 + x1) / 2, number: String(ring.number), level: rank(ring) });
      }
    }
    context.textAlign = "center";
    context.textBaseline = "alphabetic";
    // Full hundreds get their place first. A number that would touch another one is left out.
    const taken = new Uint8Array(Math.ceil(width) + 1);
    for (const { x, number, level } of shown.toSorted((a, b) => a.level - b.level)) {
      const tenth = level < 3;
      context.font = font(tenth ? 13 : 11.5, tenth ? 700 : 400);
      const half = context.measureText(number).width / 2 + 4;
      // At the edge, a part of a number would read as another number.
      const complete = x >= half - 4 && x <= width - half + 4;
      const from = Math.max(0, Math.floor(x - half));
      const to = Math.min(taken.length, Math.ceil(x + half));
      if (complete && !taken.subarray(from, to).includes(1)) {
        taken.fill(1, from, to);
        context.fillStyle = themeColor(tenth ? "ink" : "ink-soft");
        context.fillText(number, x, base - 22);
      }
      if (!tenth || (level === 2 && spacing < 0.8)) continue;
      context.fillStyle = themeColor("ink");
      for (let dot = 0; dot < 3 - level; dot++) {
        context.beginPath();
        context.arc(x, base - 5 - dot * 5.5, 2.1, 0, 2 * Math.PI);
        context.fill();
      }
    }
  }

  drawWidths(context, width) {
    const { top, height } = this.lanes.widths;
    const base = top + height - 16;
    const rings = this.series.flatMap((series) => series.rings);
    const sorted = rings.filter((ring) => ring.width).map((ring) => ring.width).sort((a, b) => a - b);
    if (!sorted.length) return;
    // The usual ring sets the height, so that a ring of double or half width stands out. Very wide rings are cut off.
    const limit = Math.min(sorted.at(-1), sorted[sorted.length >> 1] * 3);
    const full = base - top - 4;
    const spacing = this.usualRing() * this.scale;
    const chosen = this.selection?.type === "mark" ? this.ringOfMark(this.selection.index) : null;
    context.textAlign = "center";
    context.textBaseline = "alphabetic";
    for (const ring of rings) {
      const x0 = this.x(ring.inner);
      const x1 = this.x(ring.outer);
      if (x1 < 0 || x0 > width) continue;
      if (ring.kind === "measured") {
        const tall = Math.max(1, (Math.min(ring.width, limit) / limit) * full);
        const gap = x1 - x0 > 5 ? 1 : 0;
        const selected = chosen && ring.interval === chosen.interval;
        context.fillStyle = themeColor(selected ? "accent" : this.flagged.has(ring.interval + 1) ? "attention" : "bar");
        const wide = Math.max(1, x1 - x0 - 2 * gap);
        context.fillRect(x0 + gap, base - tall, wide, tall);
        if (ring.width > limit) context.clearRect(x0 + gap, base - full + 5, wide, 2.5);
        const middle = (x0 + x1) / 2;
        if (x1 - x0 >= 30 && this.mm && (spacing >= 40 || selected) && middle >= 14 && middle <= width - 14) {
          context.font = font(11.5, selected ? 700 : 400);
          context.fillStyle = themeColor(selected ? "ink" : "ink-soft");
          context.fillText(ring.width.toFixed(2), middle, base + 13);
        }
      } else if (ring.kind === "missing") {
        hatch(context, x0, base - full, x1 - x0, full, themeColor("line-strong"));
      } else {
        context.font = font(11.5, 700);
        context.fillStyle = themeColor("ink");
        context.fillText("0", x0, base + 13);
      }
    }
    context.strokeStyle = themeColor("line-strong");
    context.lineWidth = 1;
    context.beginPath();
    context.moveTo(0, base + 0.5);
    context.lineTo(width, base + 0.5);
    context.stroke();
  }

  /** Brightness along the path. Dark latewood gives the low points. */
  drawProfile(context, width) {
    const { top, height } = this.lanes.profile;
    const { profile } = this;
    if (!height || !profile.length) return;
    const [dark, light] = this.brightness;
    const y = (value) => top + 4 + (1 - Math.min(Math.max((value - dark) / (light - dark), 0), 1)) * (height - 8);
    context.beginPath();
    let begun = false;
    const step = 1 / this.scale;
    for (let x = 0; x <= width; x++) {
      const from = Math.floor(this.start + x * step);
      const to = Math.max(from + 1, Math.floor(this.start + (x + 1) * step));
      if (to <= 0 || from >= profile.length) continue;
      let low = Infinity;
      let high = -Infinity;
      for (let i = Math.max(0, from); i < Math.min(to, profile.length); i++) {
        low = Math.min(low, profile[i]);
        high = Math.max(high, profile[i]);
      }
      if (!begun) context.moveTo(x, y(high));
      begun = true;
      context.lineTo(x, y(high));
      if (low !== high) context.lineTo(x, y(low));
    }
    context.strokeStyle = themeColor("ink-soft");
    context.lineWidth = 1.2;
    context.lineJoin = "round";
    context.stroke();
  }

  /** The chosen place and the line that follows the pointer. */
  drawPlaces(context) {
    const { wood, profile, widths } = this.lanes;
    const bottom = profile.height ? profile.top + profile.height : widths.top + widths.height;
    const line = (x, color, dash) => {
      context.beginPath();
      context.setLineDash(dash);
      context.moveTo(x, wood.top);
      context.lineTo(x, bottom);
      context.strokeStyle = color;
      context.lineWidth = 1;
      context.stroke();
      context.setLineDash([]);
    };
    if (this.pointer !== null && !this.preview) line(this.pointer, "rgba(255, 255, 255, 0.65)", []);
    if (this.selection?.type === "place") {
      const x = this.x(this.selection.position);
      outlined(context, (target) => (target.moveTo(x, wood.top), target.lineTo(x, wood.top + wood.height)), {
        color: WOOD.ink,
        width: 1.6,
        dash: [2, 4],
      });
      label(context, "Add a mark here?", x, wood.top + wood.height * 0.2, { size: 12 });
    }
  }

  /** Every word on the wood. It is drawn after the ring marks, so that no mark crosses it. */
  drawWords(context, path, width) {
    const { top, height } = this.lanes.wood;
    const middle = (from, to) => (Math.max(this.x(from), 0) + Math.min(this.x(to), width)) / 2;
    for (const { from, to, text } of this.zones(path)) label(context, text, middle(from, to), top + height * 0.74, { size: 12 });
    if (path.sapwood_px !== null) {
      label(context, "Sapwood starts", this.x(path.sapwood_px) + 6, top + height * 0.5, { align: "right", size: 12 });
    }
    const y = top + height - 15;
    if (this.band) label(context, this.band.text, middle(this.band.start, this.band.end), y, { strong: true });
    label(context, "Pith side", Math.max(8, this.x(0) + 6), y, { align: "right" });
    label(context, "Bark side", Math.min(width - 8, this.x(this.length) - 6), y, { align: "left" });
  }

  overviewX(position) {
    return SIDE + (position / this.length) * (this.surface.width - 2 * SIDE);
  }

  overviewPosition(x) {
    return ((x - SIDE) / (this.surface.width - 2 * SIDE)) * this.length;
  }

  drawOverview(context, path, width) {
    const { top, height } = this.lanes.overview;
    const middle = top + height / 2;
    context.fillStyle = themeColor("recessed");
    context.beginPath();
    context.roundRect(SIDE - 6, top + 3, width - 2 * SIDE + 12, height - 6, 5);
    context.fill();

    context.fillStyle = themeColor("bar");
    const spacing = (this.usualRing() * (width - 2 * SIDE)) / this.length;
    const every = spacing >= 3 ? 1 : 10;
    path.boundaries.forEach((mark, index) => {
      if (index % every === 0) context.fillRect(this.overviewX(mark.position_px) - 0.5, middle - 3, 1, 6);
    });
    for (const gap of path.gaps) {
      const x = this.overviewX(gap.start_px);
      const wide = Math.max(4, this.overviewX(gap.end_px) - x);
      context.fillStyle = themeColor("surface");
      context.fillRect(x, top + 4, wide, height - 8);
      hatch(context, x, top + 4, wide, height - 8, themeColor("ink"));
    }
    if (this.band) {
      const x = this.overviewX(this.band.start);
      context.fillStyle = themeColor("accent");
      context.fillRect(x, top + 3, Math.max(3, this.overviewX(this.band.end) - x), 4);
    }
    context.fillStyle = themeColor("attention");
    for (const index of this.flagged.keys()) {
      const mark = path.boundaries[index];
      if (!mark) continue;
      const x = this.overviewX(mark.position_px);
      context.beginPath();
      context.moveTo(x, middle - 6);
      context.lineTo(x + 4, middle);
      context.lineTo(x, middle + 6);
      context.lineTo(x - 4, middle);
      context.closePath();
      context.fill();
    }
    const from = this.overviewX(Math.max(0, this.start));
    const to = this.overviewX(Math.min(this.length, this.start + width / this.scale));
    context.strokeStyle = themeColor("accent");
    context.lineWidth = 2;
    context.beginPath();
    context.roundRect(from - 3, top + 1, Math.max(10, to - from + 6), height - 2, 5);
    context.stroke();
  }
}

/** The range of the brightness line. Specks and cracks do not count, and an even surface stays an almost even line. */
function usualRange(values) {
  const sorted = Float32Array.from(values).sort();
  const at = (share) => sorted[Math.round(share * (sorted.length - 1))];
  const [low, high] = [at(0.03), at(0.99)];
  const room = Math.max(0, 100 - (high - low)) / 2;
  return [low - room, high + room];
}
