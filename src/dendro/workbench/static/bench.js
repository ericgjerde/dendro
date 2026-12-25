// The measuring bench: the scan above, the straightened path below, and the
// tools that work on both. The steps Scale, Path, Rings and Outer edge share it.

import * as api from "./api.js";
import * as model from "./model.js";
import { ScanView } from "./scanview.js";
import { StripView } from "./stripview.js";
import { button, h, icon, iconButton, plural, toast } from "./ui.js";

const DISPLAY = { brightness: 100, contrast: 100 };
const RING_ON_SCREEN = 50; // Width of a ring in screen pixels, large enough to judge it.

export class Bench extends EventTarget {
  constructor(store) {
    super();
    this.store = store;
    this.pathId = store.session.paths[0]?.id ?? null;
    this.selection = null;
    this.pointIndex = -1;
    this.band = null;
    this.tool = null; // tool of the strip
    this.pair = [];
    this.editable = false;
    this.walks = {};
    this.scanView = new ScanView(store.scan, {
      selectPoint: (index) => this.selectPoint(index),
      movePoint: (index, point) => this.changePoints("Moved a point", (points) => points.with(index, point)),
      insertPoint: (index, point) => {
        this.pointIndex = index;
        this.changePoints("Added a point", (points) => points.toSpliced(index, 0, point));
      },
      pickPath: (id, position) => this.pickPath(id, position),
      addDraftPoint: () => this.tell(),
      finishDraft: () => this.finishPath(),
      setPair: (points) => {
        this.pair = points;
        this.tell();
      },
    });
    this.stripView = new StripView(store.scan, {
      select: (selection) => this.select(selection),
      edit: (action, change, merge) => this.edit(action, change, merge),
      addMark: (position) => this.addMark(position),
      addGap: (from, to) => this.addGap(from, to),
      setSapwood: (position) => this.setSapwood(position),
      viewed: (range) => this.scanView.show({ window: this.stripShown ? range : null }),
      hover: (text) => this.showHint(text),
    });
    this.build();
    this.refresh = this.refresh.bind(this);
    store.addEventListener("change", this.refresh);
  }

  build() {
    this.spoken = h("p", { class: "unseen", "aria-live": "polite" });
    this.readout = h("p", { class: "readout" });
    this.gapButton = button("Mark a gap", () => this.setTool(this.tool === "gap" ? null : "gap"), {
      kind: "plain",
      key: "G",
      title: "Mark a crack or damaged wood as missing data",
      "aria-pressed": "false",
    });
    const onStrip = (action) => () => {
      action();
      this.focusStrip();
    };
    this.removeButton = button("Delete", onStrip(() => this.remove()), { kind: "plain", symbol: "trash", key: "Delete" });
    this.stripTools = h(
      "div",
      { class: "strip-tools" },
      h(
        "div",
        { class: "group", role: "group", "aria-label": "Edit the ring marks" },
        button("Add a mark", onStrip(() => this.addHere()), { kind: "plain", symbol: "plus", key: "B" }),
        this.gapButton,
        this.removeButton,
      ),
      this.readout,
      h(
        "div",
        { class: "group", role: "group", "aria-label": "Zoom the strip" },
        iconButton("minus", "Zoom out", () => this.stripView.zoom(1 / 1.6), { key: "-" }),
        iconButton("plus", "Zoom in", () => this.stripView.zoom(1.6), { key: "+" }),
        button("Whole path", () => this.stripView.fit(), { kind: "plain", key: "0" }),
      ),
    );
    this.stripArea = h("section", { class: "strip-area", "aria-label": "Straightened path" }, this.stripTools, this.stripView.element);
    this.scanArea = h(
      "section",
      { class: "scan-area", "aria-label": "Scan" },
      this.scanView.element,
      h(
        "div",
        { class: "scan-tools" },
        iconButton("minus", "Zoom out", () => this.scanView.zoom(1 / 1.6), { key: "-" }),
        iconButton("plus", "Zoom in", () => this.scanView.zoom(1.6), { key: "+" }),
        iconButton("fit", "Whole scan", () => this.scanView.fit(), { key: "0" }),
        this.buildDisplay(),
      ),
    );
    this.element = h("div", { class: "bench" }, this.scanArea, this.stripArea, this.spoken);
    this.scanView.surface.marks.addEventListener("keydown", (event) => this.scanKey(event));
    this.stripView.surface.marks.addEventListener("keydown", (event) => this.stripKey(event));
  }

  /** Brightness and contrast change the screen only. */
  buildDisplay() {
    const key = `dendro-display:${this.store.scan.id}`;
    const values = { ...DISPLAY, ...JSON.parse(localStorage.getItem(key) ?? "{}") };
    const apply = () => {
      const filter = `brightness(${values.brightness}%) contrast(${values.contrast}%)`;
      for (const view of [this.scanView, this.stripView]) view.surface.picture.style.filter = filter;
      localStorage.setItem(key, JSON.stringify(values));
    };
    const sliders = {};
    const slider = (name, title) => {
      sliders[name] = h("input", {
        type: "range",
        min: 30,
        max: 300,
        step: 5,
        value: values[name],
        id: `display-${name}`,
        oninput: (event) => {
          values[name] = Number(event.target.value);
          apply();
        },
      });
      return [h("label", { for: `display-${name}` }, title), sliders[name]];
    };
    apply();
    this.menu = h(
      "details",
      {
        class: "menu",
        onkeydown: (event) => {
          if (event.key !== "Escape" || !this.menu.open) return;
          this.menu.open = false;
          this.menu.querySelector("summary").focus();
        },
      },
      h("summary", { class: "button plain", title: "Brightness and contrast", "aria-label": "Brightness and contrast" }, icon("adjust")),
      h(
        "div",
        { class: "menu-body" },
        slider("brightness", "Brightness"),
        slider("contrast", "Contrast"),
        h("p", { class: "note" }, "For the screen only. Rings are measured on the original scan."),
        button("Reset", () => {
          Object.assign(values, DISPLAY);
          for (const name of Object.keys(DISPLAY)) sliders[name].value = values[name];
          apply();
        }),
      ),
    );
    this.leaveMenu = (event) => {
      if (!this.menu.contains(event.target)) this.menu.open = false;
    };
    document.addEventListener("pointerdown", this.leaveMenu);
    return this.menu;
  }

  close() {
    document.removeEventListener("pointerdown", this.leaveMenu);
    this.store.removeEventListener("change", this.refresh);
    this.scanView.close();
    this.stripView.close();
  }

  // -------------------------------------------------------------------------
  // State

  get path() {
    return this.store.path(this.pathId);
  }

  get mm() {
    return model.mmPerPx(this.store.session);
  }

  /** Set up the bench for a step. With `barkSide`, the strip opens at the outer end of a path. */
  arrange({ strip = true, edit = false, points = false, barkSide = false, hint = "" } = {}) {
    this.stripShown = strip;
    this.editable = points;
    this.barkSide = barkSide;
    this.hint = hint;
    this.element.classList.toggle("strip-first", edit);
    this.gapButton.parentElement.hidden = !edit;
    this.pointIndex = -1;
    this.menu.open = false;
    this.setTool(null);
    this.setScanTool(null);
    this.refresh();
  }

  /** Bring both views and the panel in line with the session. */
  refresh() {
    const { paths } = this.store.session;
    if (!this.path) this.pathId = paths[0]?.id ?? null;
    const { path, selection } = this;
    this.stripArea.hidden = !this.stripShown || !path; // Without a path, the scan needs the room.
    if (selection?.type === "mark" && !path?.boundaries[selection.index]) this.selection = null;
    if (selection?.type === "gap" && !path?.gaps[selection.index]) this.selection = null;
    if (this.pointIndex >= (path?.points.length ?? 0)) this.pointIndex = -1;
    this.places = path ? this.store.placesOf(path) : [];
    this.scanView.show({
      paths,
      activeId: this.pathId,
      scale: this.mm,
      editable: this.editable,
      pointIndex: this.pointIndex,
      markIndex: this.selection?.type === "mark" ? this.selection.index : -1,
      window: this.stripShown && path ? this.scanView.state.window : null,
    });
    this.stripView.show({
      path,
      scale: this.mm,
      places: this.places,
      selection: this.selection,
      band: this.band?.path === this.pathId ? this.band : null,
      tool: this.tool,
    });
    this.removeButton.disabled = !["mark", "gap"].includes(this.selection?.type);
    this.tell();
  }

  /** Let the panel know that something changed. */
  tell() {
    this.dispatchEvent(new Event("change"));
  }

  pickPath(id, position = null) {
    if (id !== this.pathId) {
      this.pathId = id;
      this.selection = null;
      this.pointIndex = -1;
    }
    this.refresh();
    if (position !== null && this.stripShown) this.stripView.reveal(position);
    else if (this.barkSide) this.showBarkSide();
  }

  showBarkSide() {
    if (this.path) this.stripView.reveal(this.stripView.length, { close: true });
  }

  selectPoint(index) {
    this.pointIndex = index;
    this.refresh();
  }

  select(selection, { reveal = false } = {}) {
    this.selection = selection;
    this.refresh();
    const position = this.stripView.selected();
    if (position === null) return;
    if (reveal) this.stripView.reveal(position, { close: true });
    const place = model.pointAt(this.path.points, position);
    this.scanView.reveal(place.x, place.y);
    this.spoken.textContent = this.describe();
  }

  /** The selection in words, for people who do not see the strip. */
  describe() {
    const { selection, path } = this;
    if (selection?.type === "mark") {
      const ring = this.stripView.ringOfMark(selection.index);
      const reasons = this.places.find((place) => place.index === selection.index)?.texts ?? [];
      return [ring ? `Outer edge of ${this.stripView.ringText(ring)}.` : "Start of the first ring.", ...reasons].join(" ");
    }
    if (selection?.type === "gap") return `Gap ${selection.index + 1} of ${path.gaps.length}.`;
    return "";
  }

  /** Let the keyboard go on at the strip. The keys that the buttons show work there. */
  focusStrip() {
    this.stripView.surface.marks.focus({ preventScroll: true });
  }

  /** What to do on the strip, or the ring under the pointer. */
  showHint(ring = "") {
    this.readout.textContent = this.tool === "gap" ? "Drag over the crack or the damaged wood." : ring || this.hint;
  }

  setTool(tool) {
    this.tool = tool;
    this.showHint();
    if (tool) this.focusStrip();
    this.gapButton.setAttribute("aria-pressed", String(tool === "gap"));
    this.refresh();
  }

  setScanTool(tool) {
    this.scanView.setTool(tool);
    if (tool) this.scanView.surface.marks.focus({ preventScroll: true });
    this.tell();
  }

  // -------------------------------------------------------------------------
  // Paths

  edit(action, change, merge = "") {
    return this.store.changePath(this.pathId, `${action} on path ${this.path.name}`, change, merge);
  }

  changePoints(action, change, merge = "") {
    const points = change(this.path.points);
    if (model.pathLength(points) < model.MIN_PATH_LENGTH) {
      toast("The path would be too short. Draw it across the rings.");
      this.refresh();
      return;
    }
    let result;
    this.edit(action, (path) => void (result = model.replacePoints(path, points)), merge);
    const { moved, dropped } = result;
    if (!moved && !dropped) return;
    const again = moved ? ` ${plural(moved, "ring mark")} must be checked again.` : "";
    const removed = dropped ? ` ${plural(dropped, "ring mark")} did not fit and ${dropped === 1 ? "was" : "were"} removed.` : "";
    this.offerUndo(`The path crosses other wood now.${again}${removed}`);
  }

  /** Say what happened and offer to take it back. The next change removes the offer, because Undo would take back that one. */
  offerUndo(text) {
    const { store } = this;
    const last = store.past.at(-1);
    const remove = toast(text, { action: "Undo", onaction: () => store.undo(), seconds: 12 });
    const watch = () => {
      if (store.past.at(-1) === last) return;
      store.removeEventListener("change", watch);
      remove();
    };
    store.addEventListener("change", watch);
  }

  finishPath() {
    const points = this.scanView.draft;
    if (points.length < 2 || model.pathLength(points) < model.MIN_PATH_LENGTH) {
      toast("A path needs two points: one on the pith side and one on the bark side.");
      return;
    }
    const path = model.newPath(this.store.session.paths, points);
    this.pathId = path.id;
    this.selection = null;
    this.scanView.setTool(null);
    this.store.change(`Drew path ${path.name}`, (draft) => void draft.paths.push(path));
  }

  removePoint(index) {
    if (this.path.points.length <= 2) {
      toast("A path needs two points. Delete the whole path instead.");
      return;
    }
    this.pointIndex = -1;
    this.changePoints("Removed a point", (points) => points.toSpliced(index, 1));
  }

  /** Leave out what the path crosses after its last mark, such as bark. The marks do not change. */
  endAtLastMark() {
    const last = this.path.boundaries.at(-1).position_px;
    this.changePoints("Moved the end to the last mark", (points) => model.pointsUpTo(points, last));
  }

  removePath(id) {
    const { name } = this.store.path(id);
    this.store.change(`Removed path ${name}`, (draft) => {
      draft.paths = draft.paths.filter((path) => path.id !== id);
    });
    this.offerUndo(`Path ${name} was removed.`);
  }

  // -------------------------------------------------------------------------
  // Ring marks

  /** Go to the previous or the next mark. */
  step(direction) {
    const marks = this.path?.boundaries ?? [];
    if (!marks.length) return;
    let index;
    if (this.selection?.type === "mark") index = this.selection.index + direction;
    else {
      const from = this.stripView.selected() ?? this.stripView.positionAt(this.stripView.surface.width / 2);
      const after = marks.findIndex((mark) => mark.position_px > from);
      index = direction > 0 ? (after < 0 ? marks.length - 1 : after) : (after < 0 ? marks.length : after) - 1;
    }
    this.select({ type: "mark", index: Math.min(Math.max(index, 0), marks.length - 1) });
    this.stripView.reveal(marks[this.selection.index].position_px);
  }

  /** Go to one end of the path and choose the mark there. */
  toEnd(barkSide) {
    const count = this.path?.boundaries.length ?? 0;
    if (count) this.select({ type: "mark", index: barkSide ? count - 1 : 0 });
    this.stripView.scrollTo(barkSide ? this.stripView.length : 0);
  }

  /** Go to the previous or the next place to check. */
  next(direction = 1) {
    const { places } = this;
    if (!places.length) {
      toast("There is nothing left to check on this path.");
      return;
    }
    const from = this.selection?.type === "mark" ? this.selection.index : direction > 0 ? -1 : Infinity;
    const list = direction > 0 ? places : places.toReversed();
    const place = list.find(({ index }) => (direction > 0 ? index > from : index < from)) ?? list[0];
    this.select({ type: "mark", index: place.index }, { reveal: true });
  }

  /** The user looked at the selected mark and agrees with it. */
  accept() {
    if (this.selection?.type !== "mark") {
      this.next();
      return;
    }
    const { index } = this.selection;
    const mark = this.path.boundaries[index];
    if (!mark.checked || mark.uncertain) {
      this.edit("Checked a ring mark", (path) => {
        path.boundaries[index].checked = true;
        path.boundaries[index].uncertain = false;
      });
    }
    if (this.places.length) this.next();
    else toast("Every place to check is done on this path.");
  }

  /**
   * The way of the user along the strip: the position where each part began, the part on the
   * screen, `done` after the last part, and `sawLast` when the last rings were shown. New marks
   * or another line need a new walk.
   */
  get walk() {
    const { path } = this;
    const marks = `${path.detection?.at} ${JSON.stringify(path.points)}`;
    if (this.walks[path.id]?.marks !== marks) this.walks[path.id] = { marks, from: [], part: null, done: false, sawLast: false };
    return this.walks[path.id];
  }

  /**
   * Show the next or the previous part of the strip, large enough to judge each ring. The next part
   * starts where this one ends, also when the user added or removed marks. After the last part the
   * walk starts again at the pith side.
   */
  walkOn(direction = 1) {
    const { path, walk, stripView } = this;
    if (path.boundaries.length < 2) return;
    if (walk.part?.last && direction > 0) walk.from = [];
    if (direction > 0) walk.from.push(walk.from.length ? walk.part.end : 0);
    else if (walk.from.length > 1) walk.from.pop();
    walk.part = model.partFrom(path, walk.from.at(-1) ?? 0, Math.max(5, Math.floor(stripView.surface.width / RING_ON_SCREEN)));
    walk.done ||= walk.part.last;
    this.showPart(walk.part);
  }

  showLastRings() {
    this.walk.sawLast = true;
    this.showPart(model.lastRings(this.path));
  }

  /** Two more rings on both sides show the wood beside the part. */
  showPart({ start, end, rings }) {
    this.selection = null;
    this.showRange(start, end, (2 * (end - start)) / rings);
    this.refresh();
  }

  /** Show a range of the path on the strip. When the scan is zoomed in, it follows. */
  showRange(start, end, room) {
    this.stripView.revealRange(start, end, room);
    // The start comes last, so that it is in view also when the range is longer than the view.
    for (const position of [end, start]) {
      const place = model.pointAt(this.path.points, position);
      this.scanView.reveal(place.x, place.y);
    }
  }

  addMark(position) {
    let index = -1;
    const added = this.edit("Added a ring mark", (path) => {
      index = model.addMark(path, position);
      return index >= 0;
    });
    if (added) this.select({ type: "mark", index });
    else toast("There is already a mark or a gap at this place.");
  }

  /** Add a mark at the chosen place, or in the middle of the ring inside the selected mark. */
  addHere() {
    const { selection, path } = this;
    if (selection?.type === "place") this.addMark(selection.position);
    else if (selection?.type === "mark" && selection.index > 0) {
      const [inner, outer] = path.boundaries.slice(selection.index - 1, selection.index + 1);
      this.addMark((inner.position_px + outer.position_px) / 2);
    } else toast("Click on the strip where the ring ends. Then add the mark. A double-click also adds one.");
  }

  remove() {
    const { selection } = this;
    if (selection?.type === "mark") {
      this.edit("Deleted a ring mark", (path) => model.removeMark(path, selection.index));
    } else if (selection?.type === "gap") {
      this.selection = null;
      this.edit("Deleted a gap", (path) => void path.gaps.splice(selection.index, 1));
    }
  }

  changeMark(action, change) {
    const { index } = this.selection;
    this.edit(action, (path) => void Object.assign(path.boundaries[index], change(path.boundaries[index])));
  }

  setUncertain(uncertain) {
    this.changeMark(uncertain ? "Marked a ring edge as uncertain" : "Marked a ring edge as certain", () => ({ uncertain, checked: true }));
  }

  changeAbsent(delta) {
    if (this.selection?.type !== "mark") return;
    const { index } = this.selection;
    if (index === 0) {
      toast("An absent ring must lie between two measured rings. Choose another mark.");
      return;
    }
    const absent = Math.min(Math.max(this.path.boundaries[index].absent + delta, 0), 9);
    if (absent === this.path.boundaries[index].absent) return;
    this.changeMark(delta > 0 ? "Recorded an absent ring" : "Removed an absent ring", () => ({ absent, checked: true }));
  }

  nudge(delta) {
    if (this.selection?.type !== "mark") return;
    const { index } = this.selection;
    this.edit(
      "Moved a ring mark",
      (path) => void model.moveMark(path, index, path.boundaries[index].position_px + delta),
      `nudge-${index}`,
    );
  }

  addGap(from, to) {
    let result = null;
    this.edit("Marked a gap", (path) => {
      result = model.addGap(path, from, to);
      return result !== null;
    });
    this.setTool(null);
    if (!result) return;
    this.select({ type: "gap", index: result.index });
    if (result.removed) toast(`${plural(result.removed, "ring mark")} inside the gap ${result.removed === 1 ? "was" : "were"} removed.`);
  }

  setSapwood(position) {
    this.edit(position === null ? "Removed the sapwood boundary" : "Marked the sapwood boundary", (path) => {
      path.sapwood_px = position === null ? null : model.placeOn(path, position);
    });
    this.setTool(null);
  }

  /** Search the path for ring edges. Detected marks replace the present ones. */
  async findRings(settings) {
    const { store } = this;
    const { id, name, points, boundaries } = this.path;
    const { dpi } = store.session.scale;
    const found = await api.post(`/api/scans/${store.scan.id}/detect`, { points, dpi, ...settings });
    const now = store.path(id);
    if (JSON.stringify(now?.points) !== JSON.stringify(points) || store.session.scale.dpi !== dpi) {
      throw new Error("The path or the scale changed during the search. Find the rings again.");
    }
    this.selection = null;
    const count = found.boundaries.length;
    store.changePath(id, `Found ${count} ring marks on path ${name}`, (path) => model.setDetected(path, found, settings));
    const byHand = boundaries.filter((mark) => mark.checked).length;
    if (byHand) this.offerUndo(`The new marks replaced ${plural(byHand, "mark")} that you had checked or set.`);
    return count;
  }

  // -------------------------------------------------------------------------
  // Keyboard

  stripKey(event) {
    if (event.ctrlKey || event.metaKey) return;
    const { shiftKey: shift, altKey: alt } = event;
    const far = alt ? 10 : 1;
    const editing = !this.gapButton.parentElement.hidden;
    const actions = {
      ArrowLeft: () => (shift && editing ? this.nudge(-far) : this.step(-1)),
      ArrowRight: () => (shift && editing ? this.nudge(far) : this.step(1)),
      Home: () => this.toEnd(false),
      End: () => this.toEnd(true),
      "+": () => this.stripView.zoom(1.6),
      "=": () => this.stripView.zoom(1.6),
      "-": () => this.stripView.zoom(1 / 1.6),
      0: () => this.stripView.fit(),
      Escape: () => this.escape(this.stripView),
      ...(editing && {
        n: () => this.next(shift ? -1 : 1),
        Enter: () => this.accept(),
        b: () => this.addHere(),
        Insert: () => this.addHere(),
        Delete: () => this.remove(),
        Backspace: () => this.remove(),
        u: () => this.selection?.type === "mark" && this.setUncertain(!this.path.boundaries[this.selection.index].uncertain),
        a: () => this.changeAbsent(shift ? -1 : 1),
        g: () => this.keyboardGap(),
        s: () => this.stripView.selected() !== null && this.setSapwood(this.stripView.selected()),
        p: () => this.path && this.walkOn(shift ? -1 : 1),
      }),
    };
    this.run(event, actions);
  }

  scanKey(event) {
    if (event.ctrlKey || event.metaKey) return;
    const view = this.scanView;
    const drawing = Boolean(view.tool);
    const chosen = this.editable && this.pointIndex >= 0;
    const move = (dx, dy) => () => {
      if (drawing) view.nudgePointer(dx * (event.shiftKey ? 1 : 12), dy * (event.shiftKey ? 1 : 12));
      else if (chosen && event.shiftKey) this.nudgePoint(dx * (event.altKey ? 10 : 1), dy * (event.altKey ? 10 : 1));
      else view.pan(dx * 60, dy * 60);
    };
    this.run(event, {
      ArrowLeft: move(-1, 0),
      ArrowRight: move(1, 0),
      ArrowUp: move(0, -1),
      ArrowDown: move(0, 1),
      "+": () => view.zoom(1.6),
      "=": () => view.zoom(1.6),
      "-": () => view.zoom(1 / 1.6),
      0: () => view.fit(),
      Escape: () => this.escape(view),
      ...(drawing && {
        " ": () => view.placeAtPointer(),
        Enter: () => (view.tool === "draw" ? this.finishPath() : view.placeAtPointer()),
        Backspace: () => view.tool === "draw" && view.dropLastPoint(),
      }),
      ...(chosen && { Delete: () => this.removePoint(this.pointIndex), Backspace: () => this.removePoint(this.pointIndex) }),
    });
  }

  run(event, actions) {
    const action = actions[event.key] ?? actions[event.key.toLowerCase()];
    if (!action) return;
    event.preventDefault();
    action();
  }

  escape(view) {
    if (view.surface.cancel()) return;
    if (this.tool) this.setTool(null);
    else if (this.scanView.tool) this.setScanTool(null);
    else {
      this.selection = null;
      this.pointIndex = -1;
      this.band = null;
      this.refresh();
    }
  }

  nudgePoint(dx, dy) {
    const { pointIndex: index } = this;
    const { width, height } = this.store.scan;
    const [x, y] = this.path.points[index];
    const point = [Math.min(Math.max(x + dx, 0), width - 1), Math.min(Math.max(y + dy, 0), height - 1)];
    this.changePoints("Moved a point", (points) => points.with(index, point), `point-${index}`);
  }

  /** Without a mouse, a gap starts as the ring inside the selected mark. Its ends can then be moved. */
  keyboardGap() {
    const { selection, path } = this;
    if (selection?.type !== "mark" || !selection.index) {
      this.setTool("gap");
      return;
    }
    const [inner, outer] = path.boundaries.slice(selection.index - 1, selection.index + 1).map((mark) => mark.position_px);
    const room = (outer - inner) * 0.15;
    this.addGap(inner + room, outer - room);
  }
}
