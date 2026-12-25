// Small building blocks for the pages.

import * as api from "./api.js";

const ICONS = {
  check: "M4 10.500l4 4 8-9",
  alert: "M10 3 18 17H2zM10 8v4M10 14.500v.1",
  open: "M10 4a6 6 0 1 0 0 12 6 6 0 0 0 0-12",
  question: "M7 7.500a3 3 0 1 1 4.200 2.700c-.8.400-1.200.900-1.200 1.800M10 14.900v.1",
  plus: "M10 4v12M4 10h12",
  minus: "M4 10h12",
  fit: "M4 8V4h4M12 4h4v4M16 12v4h-4M8 16H4v-4",
  undo: "M7 5 3.500 8.500 7 12M4 8.500h7a4.500 4.500 0 0 1 0 9H8",
  redo: "M13 5l3.500 3.500L13 12M16 8.500H9a4.500 4.500 0 0 0 0 9h3",
  trash: "M4 6h12M8 6V4h4v2M6 6l1 11h6l1-11",
  close: "M5 5l10 10M15 5 5 15",
  sun: "M10 7a3 3 0 1 0 0 6 3 3 0 0 0 0-6M10 2v2M10 16v2M2 10h2M16 10h2M4.300 4.300l1.400 1.400M14.300 14.300l1.400 1.400M15.700 4.300l-1.400 1.400M5.700 14.300l-1.400 1.400",
  help: "M10 2.500a7.500 7.500 0 1 0 0 15 7.500 7.500 0 0 0 0-15M7.800 8a2.200 2.200 0 1 1 3.200 2c-.7.400-1 .8-1 1.500M10 14v.1",
  download: "M10 3v9M6 8.500l4 4 4-4M4 16.500h12",
  open_page: "M8 4H4v12h12v-4M11 4h5v5M16 4l-7 7",
  history: "M4 10a6 6 0 1 0 2-4.500L4 7.500M4 4v3.500h3.500M10 7v3.300l2.300 1.500",
  swap: "M4 7h11l-3-3M16 13H5l3 3",
  adjust: "M10 3a7 7 0 1 0 0 14zM10 3a7 7 0 0 1 0 14",
  folder: "M3 5h5l1.500 2H17v9H3z",
};

export function icon(name, label = "") {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("viewBox", "0 0 20 20");
  svg.setAttribute("class", `icon icon-${name}`);
  if (label) {
    svg.setAttribute("role", "img");
    svg.setAttribute("aria-label", label);
  } else {
    svg.setAttribute("aria-hidden", "true");
  }
  const path = document.createElementNS("http://www.w3.org/2000/svg", "path");
  path.setAttribute("d", ICONS[name]);
  svg.append(path);
  return svg;
}

/** Create an element. Names that start with "on" are event handlers. */
export function h(tag, options = {}, ...children) {
  const node = document.createElement(tag);
  for (const [name, value] of Object.entries(options ?? {})) {
    if (value === undefined || value === null || value === false) continue;
    if (name.startsWith("on")) node.addEventListener(name.slice(2), value);
    else if (name === "class") node.className = value;
    else if (["value", "checked", "disabled", "hidden", "htmlFor", "tabIndex", "open", "selected"].includes(name)) node[name] = value;
    else node.setAttribute(name, value === true ? "" : value);
  }
  node.append(...children.flat(Infinity).filter((child) => child !== null && child !== undefined && child !== false));
  return node;
}

export function replace(node, ...children) {
  node.replaceChildren(...children.flat(Infinity).filter((child) => child !== null && child !== undefined && child !== false));
  return node;
}

let count = 0;
export const newId = (name) => `${name}-${++count}`;

const DOUBLE_CLICK = 400; // Milliseconds. A slower second click counts, whatever this computer calls a double click.
let lastClick = 0;

/**
 * Leave out the second click of a double click. After the first one, the next thing often takes the same
 * place: the second click would delete one more mark, pass over a part of the strip or skip a step.
 * `repeat` lets it through, for a button that people click several times in a row.
 */
export const clickOnce = (act, repeat = false) => (event) => {
  const second = event.detail > 1 && event.timeStamp - lastClick < DOUBLE_CLICK;
  lastClick = event.timeStamp;
  if (second && !repeat) event.preventDefault();
  else act?.(event);
};

export function button(text, onclick, { kind = "", symbol = "", title, key, repeat = false, ...options } = {}) {
  return h(
    "button",
    { type: "button", class: `button ${kind}`.trim(), onclick: clickOnce(onclick, repeat), title: key ? `${title ?? text} (${key})` : title, "aria-keyshortcuts": key, ...options },
    symbol && icon(symbol),
    text && h("span", {}, text),
  );
}

/** A button that shows only a picture. Its name is read aloud and shown as a hint. */
export function iconButton(symbol, name, onclick, { key, ...options } = {}) {
  return h(
    "button",
    { type: "button", class: "button plain", onclick, title: key ? `${name} (${key})` : name, "aria-label": name, "aria-keyshortcuts": key, ...options },
    icon(symbol),
  );
}

/** A labeled field. The name of the field stays the same when it is built again. */
export function field(label, control, { note, unit } = {}) {
  control.id ||= `field-${slug(label)}`;
  const id = `${control.id}-note`;
  if (note) control.setAttribute("aria-describedby", id);
  return h(
    "div",
    { class: "field" },
    h("label", { for: control.id }, label),
    unit ? h("span", { class: "with-unit" }, control, h("span", { class: "unit" }, unit)) : control,
    note && h("p", { class: "note", id }, note),
  );
}

const slug = (label) => label.toLowerCase().replace(/[^a-z0-9]+/g, "-");

/**
 * A field for a number. `onvalue` receives a valid number, or null when the
 * field is empty and `optional`. A wrong entry is explained and changes nothing.
 */
export function numberField(label, { value, unit, low, high, whole = false, optional = false, note, onvalue }) {
  const problem = h("p", { class: "problem", role: "alert" });
  const valid = () => {
    const number = numberIn(input);
    if (input.value.trim() === "") return optional;
    return number !== null && number >= low && number <= high && (!whole || Number.isInteger(number));
  };
  const say = (text) => {
    input.setAttribute("aria-invalid", String(Boolean(text)));
    problem.textContent = text;
  };
  const input = h("input", {
    type: "text",
    inputmode: whole ? "numeric" : "decimal",
    autocomplete: "off",
    value: value === null || value === undefined ? "" : String(value),
    // The message goes as soon as the entry is right. Later, it would move the button that the user presses.
    oninput: () => valid() && say(""),
    onchange: () => {
      if (valid()) {
        say("");
        onvalue(numberIn(input));
      } else say(`Enter a ${whole ? "whole " : ""}number from ${low} to ${high}${optional ? ", or leave this empty" : ""}.`);
    },
  });
  const node = field(label, input, { note, unit });
  node.append(problem);
  return node;
}

export function choices(legend, name, options, value, onchange) {
  return h(
    "fieldset",
    { class: "choices" },
    h("legend", {}, legend),
    options.map(([key, label, note]) => {
      const id = `${name}-${key}`;
      return h(
        "label",
        { class: "choice", for: id },
        h("input", { type: "radio", name, id, value: key, checked: key === value, onchange: () => onchange(key) }),
        h("span", {}, h("span", { class: "choice-name" }, label), note && h("span", { class: "note" }, note)),
      );
    }),
  );
}

/** A switch with its label. */
export function check(label, checked, onchange, note = null, disabled = false) {
  const id = `check-${slug(label)}`;
  return h(
    "label",
    { class: "choice", for: id },
    h("input", { type: "checkbox", id, checked, disabled, onchange: (event) => onchange(event.target.checked) }),
    h("span", {}, h("span", { class: "choice-name" }, label), note && h("span", { class: "note" }, note)),
  );
}

/**
 * A part of a page that is built again when its data changes. `key` returns that
 * data. The keyboard focus stays on the same control.
 */
export function live(key, build, className = "live") {
  const node = h("div", { class: className });
  let last;
  node.update = () => {
    const now = JSON.stringify(key());
    if (now === last) return;
    last = now;
    const active = node.contains(document.activeElement) ? nameOf(document.activeElement) : null;
    replace(node, build());
    if (!active) return;
    const same = [...node.querySelectorAll("button, input, select, textarea, a, summary")].find((item) => nameOf(item) === active);
    same?.focus({ preventScroll: true });
    if (same?.type === "text") same.select();
  };
  node.update();
  return node;
}

const nameOf = (node) => node.id || `${node.tagName} ${node.getAttribute("aria-label") ?? node.textContent}`;

/** A state shown by shape and words, never by color alone. */
export function badge(state, text) {
  const symbol = { done: "check", attention: "alert", open: "open", unsure: "question", nothing: "minus" }[state];
  return h("span", { class: `badge ${state}` }, icon(symbol), h("span", {}, text));
}

export function notice(kind, ...content) {
  return h("div", { class: `notice ${kind}` }, icon(kind === "attention" ? "alert" : "check"), h("div", {}, ...content));
}

// ---------------------------------------------------------------------------
// Messages and dialogs

let messages;

/** A short message at the top of the page. `action` adds one button. Returns a function that removes the message. */
export function toast(text, { action, onaction, seconds = 6 } = {}) {
  messages ??= document.body.appendChild(h("div", { class: "toasts", role: "status", "aria-live": "polite" }));
  const node = h("div", { class: "toast" }, h("span", {}, text));
  if (action) node.append(button(action, () => (node.remove(), onaction()), { kind: "quiet" }));
  messages.replaceChildren(node);
  setTimeout(() => node.remove(), seconds * 1000);
  return () => node.remove();
}

/** Remove the message, unless it offers an action. */
export function clearToast() {
  if (messages && !messages.querySelector("button")) messages.replaceChildren();
}

/**
 * Open a dialog. It resolves with the value of the button that closed it, or null. The value can be a
 * function. When the function fails, the dialog stays open and shows the reason.
 */
export function dialog(title, content, buttons = [["Close", null]], { wide = false } = {}) {
  return new Promise((resolve) => {
    let answer = null;
    const id = newId("dialog");
    const problem = h("p", { class: "problem", role: "alert" });
    const press = async (value, kind) => {
      const wrong = kind === "primary" && node.querySelector("[aria-invalid=true]");
      if (wrong) {
        wrong.focus(); // Its message stands below it.
        return;
      }
      try {
        answer = typeof value === "function" ? await value() : value;
        node.close();
      } catch (error) {
        problem.textContent = error.message;
      }
    };
    const node = h(
      "dialog",
      { class: wide ? "wide" : "", "aria-labelledby": id, oninput: () => (problem.textContent = ""), onclose: () => (node.remove(), resolve(answer)) },
      h("h2", { id }, title),
      h("div", { class: "dialog-body" }, content),
      problem,
      h("div", { class: "dialog-buttons" }, buttons.map(([text, value, kind]) => button(text, () => press(value, kind), { kind: kind ?? "" }))),
    );
    node.addEventListener("keydown", (event) => {
      if (event.key !== "Enter" || !event.target.matches("input[type=text]")) return;
      event.preventDefault();
      event.target.blur(); // A field reports its value when the user leaves it.
      node.querySelector(".dialog-buttons .primary")?.click();
    });
    document.body.append(node);
    node.showModal();
    const first = node.querySelector("input, select, textarea");
    if (!first) node.querySelector(".dialog-buttons button").focus({ preventScroll: true });
    else if (first.type === "text") first.select(); // Typing replaces the proposed name.
  });
}

/** Show a problem in words. An aborted request is not a problem. */
export function complain(error) {
  if (error?.name === "AbortError") return;
  if (!error?.status && error?.code !== "offline") console.error(error);
  toast(error.message, { seconds: 12 });
}

// ---------------------------------------------------------------------------
// Tooltips of the charts

const tip = document.body.appendChild(h("div", { class: "tip", role: "presentation", hidden: true }));

document.addEventListener("pointermove", (event) => {
  const text = event.target.closest?.("[data-tip]")?.dataset.tip;
  tip.hidden = !text;
  if (!text) return;
  tip.textContent = text;
  const box = tip.getBoundingClientRect();
  const left = Math.min(event.clientX + 14, innerWidth - box.width - 8);
  const top = event.clientY + box.height + 24 > innerHeight ? event.clientY - box.height - 12 : event.clientY + 18;
  tip.style.transform = `translate(${Math.round(left)}px, ${Math.round(top)}px)`;
});

// ---------------------------------------------------------------------------
// Words and numbers

export const plural = (count, one, many = `${one}s`) => `${count.toLocaleString("en-US")} ${count === 1 ? one : many}`;
export const millimeters = (value, digits = 2) => `${value.toFixed(digits)} mm`;

/** The same words as `percent` in dating.py. A probability is never rounded up to certainty. */
export function percent(value) {
  if (value === null || value === undefined) return "not known";
  if (value >= 0.9995) return "over 99.9%";
  if (value >= 0.99) return `${(Math.floor(value * 1000) / 10).toFixed(1)}%`;
  return value < 0.01 ? "under 1%" : `${Math.floor(value * 100)}%`;
}

/** A calculation that runs. The bar does not show how much is left, because nobody can know it. */
export const working = ({ message, seconds }) =>
  h(
    "section",
    { class: "working", role: "status" },
    h("progress", { "aria-label": "Dating" }),
    h("p", {}, message),
    h("p", { class: "note" }, seconds > 2 ? `${plural(Math.round(seconds), "second")} so far. You can go on working on the other pages.` : ""),
  );

export function when(text) {
  const date = new Date(text);
  if (Number.isNaN(date.getTime())) return "";
  const today = new Date().toDateString() === date.toDateString();
  return date.toLocaleString("en-US", today ? { timeStyle: "short" } : { dateStyle: "medium", timeStyle: "short" });
}

export function bytes(size) {
  return size >= 1e9 ? `${(size / 1e9).toFixed(1)} GB` : size >= 1e6 ? `${Math.round(size / 1e6)} MB` : `${Math.ceil(size / 1e3)} KB`;
}

/** Read a name. An empty one is an error, so that a dialog stays open and says why. */
export function nameIn(input) {
  const text = input.value.trim();
  if (text) return text;
  input.focus();
  throw new Error("Enter a name.");
}

/** Read a number such as 1200, 1,200 or 0.25. An empty or wrong entry gives null. */
export function numberIn(input) {
  const text = input.value.trim().replace(/,(?=\d{3}(\D|$))/g, "");
  const value = text === "" ? NaN : Number(text);
  return Number.isFinite(value) ? value : null;
}

// ---------------------------------------------------------------------------
// Charts

/** A chart that the server draws as wide as its place on the page. */
export class Chart {
  constructor(height) {
    this.height = height;
    this.element = h("div", { class: "chart-place" });
    this.width = 0;
    this.address = "";
    this.observer = new ResizeObserver(() => {
      if (Math.abs(this.element.clientWidth - this.width) < 4) return;
      clearTimeout(this.timer);
      this.timer = setTimeout(() => this.load(), this.width ? 150 : 0);
    });
    this.observer.observe(this.element);
  }

  show(address) {
    if (address === this.address) return;
    this.address = address;
    if (this.element.clientWidth) this.load();
  }

  async load() {
    const { address } = this;
    this.width = this.element.clientWidth;
    if (!address || !this.width) return;
    const joint = address.includes("?") ? "&" : "?";
    try {
      const svg = await api.text(`${address}${joint}width=${this.width}&height=${this.height}`);
      if (address !== this.address) return;
      const chart = new DOMParser().parseFromString(svg, "image/svg+xml").documentElement;
      this.element.replaceChildren(...(svg ? [document.adoptNode(chart)] : []));
    } catch (error) {
      this.element.replaceChildren(h("p", { class: "note" }, error.message));
    }
  }

  close() {
    this.observer.disconnect();
    clearTimeout(this.timer);
  }
}
