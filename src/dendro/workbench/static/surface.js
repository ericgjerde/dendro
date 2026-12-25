// Two canvases on top of each other: a picture and the marks on it. This class
// also turns pointer and wheel events into clicks, drags and zoom steps.

import { h } from "./ui.js";

const CLICK_REACH = 4; // A pointer that moves less than this makes a click, not a drag.

export class Surface {
  /**
   * The host draws and answers. It has these methods:
   * layout(width, height) returns {top, height} of the picture,
   * drawPicture(context, width, height, ratio), drawMarks(context, width, height),
   * press(x, y, event) returns the handlers {move, end, cancel} of a drag,
   * click(x, y, event), doubleClick(x, y), hover(x, y), leave(),
   * wheel(x, y, dx, dy, event) and zoomAt(x, y, factor).
   */
  constructor(host, label) {
    this.host = host;
    this.picture = h("canvas", { class: "picture", "aria-hidden": "true" });
    this.marks = h("canvas", { class: "marks", tabIndex: 0, role: "application", "aria-label": label });
    this.element = h("div", { class: "surface" }, this.picture, this.marks);
    this.width = 0;
    this.height = 0;
    this.ratio = 1;
    this.drag = null;
    this.observer = new ResizeObserver(() => this.resize());
    this.observer.observe(this.element);
    this.listen();
  }

  resize() {
    const { clientWidth, clientHeight } = this.element;
    if (!clientWidth || !clientHeight) return;
    this.width = clientWidth;
    this.height = clientHeight;
    this.ratio = devicePixelRatio;
    const box = this.host.layout(clientWidth, clientHeight);
    size(this.marks, 0, clientWidth, clientHeight, this.ratio);
    size(this.picture, box.top, clientWidth, box.height, this.ratio);
    this.host.resized?.();
    this.draw(true);
  }

  /** Draw again with the next picture on the screen. */
  redraw(picture = false) {
    this.pictureChanged ||= picture;
    this.request ??= requestAnimationFrame(() => this.draw(this.pictureChanged));
  }

  draw(picture) {
    cancelAnimationFrame(this.request);
    this.request = null;
    this.pictureChanged = false;
    if (!this.width) return;
    if (this.ratio !== devicePixelRatio) {
      this.resize();
      return;
    }
    if (picture) {
      const context = this.picture.getContext("2d");
      context.clearRect(0, 0, this.picture.width, this.picture.height);
      this.host.drawPicture(context, this.width, this.picture.height / this.ratio, this.ratio);
    }
    const context = this.marks.getContext("2d");
    context.setTransform(this.ratio, 0, 0, this.ratio, 0, 0);
    context.clearRect(0, 0, this.width, this.height);
    this.host.drawMarks(context, this.width, this.height);
  }

  listen() {
    const canvas = this.marks;
    const at = (event) => {
      const box = canvas.getBoundingClientRect();
      return [event.clientX - box.left, event.clientY - box.top];
    };
    canvas.addEventListener("pointerdown", (event) => {
      if (event.button !== 0 || this.drag) return;
      canvas.setPointerCapture(event.pointerId);
      const [x, y] = at(event);
      this.drag = { x, y, moved: false, handlers: this.host.press(x, y, event) };
    });
    canvas.addEventListener("pointermove", (event) => {
      const [x, y] = at(event);
      if (!this.drag) {
        this.host.hover(x, y);
        return;
      }
      if (!this.drag.moved && Math.hypot(x - this.drag.x, y - this.drag.y) < CLICK_REACH) return;
      this.drag.moved = true;
      this.drag.handlers.move(x, y);
    });
    canvas.addEventListener("pointerup", (event) => {
      const { drag } = this;
      this.drag = null;
      if (!drag) return;
      const [x, y] = at(event);
      if (drag.moved) drag.handlers.end(x, y);
      else this.host.click(x, y, event);
    });
    canvas.addEventListener("pointercancel", () => this.cancel());
    canvas.addEventListener("pointerleave", () => !this.drag && this.host.leave());
    canvas.addEventListener("dblclick", (event) => this.host.doubleClick(...at(event)));
    canvas.addEventListener(
      "wheel",
      (event) => {
        event.preventDefault();
        const unit = event.deltaMode === 1 ? 16 : event.deltaMode === 2 ? 400 : 1;
        this.host.wheel(...at(event), event.deltaX * unit, event.deltaY * unit, event);
      },
      { passive: false },
    );
    // Safari reports a pinch on the trackpad with its own events.
    let pinch = 1;
    canvas.addEventListener("gesturestart", (event) => {
      event.preventDefault();
      pinch = 1;
    });
    canvas.addEventListener("gesturechange", (event) => {
      event.preventDefault();
      this.host.zoomAt(...at(event), event.scale / pinch);
      pinch = event.scale;
    });
  }

  /** Stop a drag and put everything back. Returns whether there was one. */
  cancel() {
    const { drag } = this;
    this.drag = null;
    if (drag?.moved) drag.handlers.cancel();
    return Boolean(drag);
  }

  close() {
    this.observer.disconnect();
    cancelAnimationFrame(this.request);
  }
}

function size(canvas, top, width, height, ratio) {
  canvas.width = Math.round(width * ratio);
  canvas.height = Math.round(height * ratio);
  canvas.style.top = `${top}px`;
  canvas.style.width = `${width}px`;
  canvas.style.height = `${height}px`;
}

/** Zoom factor of a wheel turn or of a pinch on the trackpad. */
export function wheelZoom(dy, event) {
  const turn = Math.min(Math.max(dy, -240), 240);
  return Math.exp(-turn * (event.ctrlKey ? 0.01 : 0.0022));
}

// ---------------------------------------------------------------------------
// Drawing

// Colors on wood. They do not follow the page theme, because the wood does not either.
export const WOOD = { mark: "#1458b8", light: "#ffffff", ink: "#101a27", check: "#c2410c" };

/** A line that stays visible on light and on dark wood. */
export function outlined(context, trace, { color = WOOD.mark, width = 2, casing = 2, dash = [] } = {}) {
  context.lineCap = "butt";
  context.lineJoin = "round";
  context.beginPath();
  trace(context);
  context.setLineDash([]);
  context.strokeStyle = "rgba(255, 255, 255, 0.88)";
  context.lineWidth = width + casing;
  context.stroke();
  context.setLineDash(dash);
  context.strokeStyle = color;
  context.lineWidth = width;
  context.stroke();
  context.setLineDash([]);
}

export function font(size, weight = 400) {
  return `${weight} ${size}px ${fontFamily()}`;
}

let family;
const fontFamily = () => (family ??= getComputedStyle(document.body).fontFamily);

/** A small label on the wood. `align` is the side of the point on which it stands, `limit` the width in which it must fit. */
export function label(context, text, x, y, { align = "center", size = 12, strong = false, limit = 0 } = {}) {
  context.font = font(size, 600);
  const width = context.measureText(text).width + 12;
  const height = size + 9;
  let left = align === "center" ? x - width / 2 : align === "right" ? x : x - width;
  if (limit) left = Math.max(3, Math.min(limit - width - 3, left));
  context.beginPath();
  context.roundRect(left, y - height / 2, width, height, 4);
  context.fillStyle = strong ? WOOD.mark : "rgba(255, 255, 255, 0.94)";
  context.fill();
  context.fillStyle = strong ? WOOD.light : WOOD.ink;
  context.textAlign = "center";
  context.textBaseline = "middle";
  context.fillText(text, left + width / 2, y + 0.5);
  return width;
}

/** Diagonal lines that fill a damaged zone. */
export function hatch(context, x, y, width, height, color) {
  context.save();
  context.beginPath();
  context.rect(x, y, width, height);
  context.clip();
  context.strokeStyle = color;
  context.lineWidth = 1.4;
  context.beginPath();
  for (let at = x - height - ((x - height) % 8); at < x + width; at += 8) {
    context.moveTo(at, y + height);
    context.lineTo(at + height, y);
  }
  context.stroke();
  context.restore();
}

const known = new Map();

/** The value that a color of the style sheet has in the present theme. */
export function themeColor(name) {
  if (!known.has(name)) {
    const probe = document.body.appendChild(h("i", { hidden: true }));
    probe.style.color = `var(--${name})`;
    known.set(name, getComputedStyle(probe).color);
    probe.remove();
  }
  return known.get(name);
}

export const forgetThemeColors = () => known.clear();
