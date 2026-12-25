// The page of one sample: its name, the seven steps and the state of saving.

import * as api from "./api.js";
import { Bench } from "./bench.js";
import { topBar } from "./frame.js";
import { compareStep } from "./step-compare.js";
import { dateStep } from "./step-date.js";
import { edgeStep } from "./step-edge.js";
import { pathStep } from "./step-path.js";
import { reportStep } from "./step-report.js";
import { ringsStep } from "./step-rings.js";
import { scaleStep } from "./step-scale.js";
import { SampleStore } from "./store.js";
import { badge, button, clearToast, clickOnce, complain, dialog, field, h, icon, iconButton, live, nameIn, notice, plural, replace, toast, when } from "./ui.js";

const STEPS = [scaleStep, pathStep, ringsStep, edgeStep, compareStep, dateStep, reportStep];

export class SamplePage {
  static async open(root, id, project) {
    return new SamplePage(root, await SampleStore.open(id), project);
  }

  constructor(root, store, project) {
    this.store = store;
    this.context = {
      store,
      project,
      bench: null,
      closing: [],
      link: (step, query) => `#/sample/${store.id}/${step}${query ? `?${new URLSearchParams(query)}` : ""}`,
      update: () => this.update(),
    };
    this.tools = live(() => this.toolState(), () => this.buildTools(), "group");
    this.title = live(
      () => store.session.sample.name,
      () => [h("h1", { title: store.session.sample.name }, store.session.sample.name), button("Details", () => this.showDetails(), { kind: "plain small" })],
      "group",
    );
    this.nav = live(
      () => [this.step?.key, STEPS.map((step) => step.state(this.context))],
      () => this.buildSteps(),
    );
    this.banners = live(() => this.bannerState(), () => this.buildBanners(), "banners");
    this.stage = h("div", { class: "stage" });
    this.panel = h("aside", { class: "panel" });
    this.work = h("main", { class: "work" }, this.stage, this.panel);
    replace(root, topBar(project, { title: [this.title], tools: [this.tools] }), h("nav", { class: "steps", "aria-label": "Steps" }, this.nav), this.banners, this.work);
    store.addEventListener("change", this.context.update);
    store.addEventListener("conflict", () => this.askConflict());
    if (store.state === "conflict") this.askConflict();
    this.keys = (event) => this.key(event);
    document.addEventListener("keydown", this.keys);
    this.redraw = () => {
      this.context.bench?.scanView.surface.redraw(true);
      this.context.bench?.stripView.surface.redraw(true);
    };
    addEventListener("themechange", this.redraw);
    this.openScan();
  }

  /** Read the scan. A large file takes some seconds the first time. */
  async openScan() {
    const { store, context } = this;
    this.scanProblem = null;
    this.context.bench?.close();
    this.context.bench = null;
    this.opening = true;
    if (this.step) this.build();
    try {
      if (!store.scan) throw new api.ApiError(409, "scan_unavailable", "The scan of this sample is not part of the project.");
      const scan = await api.get(`/api/scans/${store.scan.id}`);
      if (store.closed) return;
      store.scan = { ...scan, available: true };
      clearToast();
      context.bench = new Bench(store);
      context.bench.addEventListener("change", context.update);
    } catch (error) {
      this.scanProblem = error.message;
    }
    this.opening = false;
    if (this.step) this.build();
  }

  async close() {
    this.closed = true;
    this.leave();
    this.context.bench?.close();
    document.removeEventListener("keydown", this.keys);
    removeEventListener("themechange", this.redraw);
    await this.store.close();
  }

  // -------------------------------------------------------------------------
  // Steps

  show(name, query) {
    const step = STEPS.find((item) => item.key === name) ?? STEPS[0];
    this.query = query;
    if (step !== this.step) {
      const moved = Boolean(this.step);
      clearToast();
      this.leave();
      this.step = step;
      this.build();
      if (moved) this.focusStep();
    } else this.follow();
    this.update();
  }

  /** The link that led here went away with the old step, so the keyboard goes on at the heading of the new one. */
  focusStep() {
    const heading = this.work.querySelector("h2");
    if (!heading || document.activeElement !== document.body) return;
    heading.tabIndex = -1;
    heading.focus({ preventScroll: true });
  }

  /** Go to what the address names: a path, and in some steps more. */
  follow() {
    const { bench, store } = this.context;
    if (!bench) return;
    const path = this.query.get("path");
    if (path && store.path(path)) bench.pickPath(path);
    this.step.open?.(this.context, this.query);
  }

  leave() {
    if (this.context.bench) this.step?.leave?.(this.context);
    this.context.closing.forEach((close) => close());
    this.context.closing = [];
    this.context.onupdate = null;
  }

  build() {
    const { step, context, stage, panel } = this;
    const onBench = !step.page;
    this.leave();
    this.work.classList.toggle("no-panel", !step.panel);
    if (onBench && !context.bench) {
      replace(stage, this.opening ? h("div", { class: "opening" }, h("progress", { "aria-label": "Opening the scan" }), h("p", {}, `Opening ${this.store.session.scan.file_name}`)) : this.buildMissingScan());
      replace(panel);
      this.work.classList.add("no-panel");
      this.update();
      return;
    }
    if (onBench) {
      // The bench keeps its view from step to step.
      if (stage.firstChild !== context.bench.element) replace(stage, context.bench.element);
      step.arrange(context);
    } else {
      replace(stage, h("div", { class: "sheet" }, step.page(context), !step.panel && this.nextButton()));
      stage.scrollTop = 0;
    }
    replace(panel, step.panel ? [step.panel(context), this.nextButton()] : []);
    panel.scrollTop = 0;
    this.follow();
    this.update();
  }

  nextButton() {
    const next = STEPS[STEPS.indexOf(this.step) + 1];
    const [href, text] = next ? [this.context.link(next.key), `Next: ${next.title}`] : ["#/", "All samples"];
    return h("div", { class: "next" }, this.step.action?.(this.context), h("a", { class: "button", href, onclick: clickOnce() }, text));
  }

  /** Build every changed part again, once for each picture on the screen. */
  update() {
    this.request ??= requestAnimationFrame(() => {
      this.request = null;
      if (this.closed) return;
      for (const part of [this.tools, this.title, this.nav, this.banners]) part.update();
      for (const part of this.panel.querySelectorAll(".live")) part.update();
      this.context.onupdate?.();
    });
  }

  buildSteps() {
    return h(
      "ol",
      {},
      STEPS.map((step, index) => {
        const [state, text] = step.state(this.context);
        return h(
          "li",
          {},
          h(
            "a",
            { href: this.context.link(step.key), "aria-current": step === this.step ? "step" : null },
            h("span", { class: "step-name" }, h("span", { class: "step-number" }, String(index + 1)), step.title),
            state === "none" ? h("span", { class: "badge none" }, text) : badge(state, text),
          ),
        );
      }),
    );
  }

  // -------------------------------------------------------------------------
  // Tools at the top

  toolState() {
    const { state, message, savedAt, past, future } = this.store;
    return [state, message, savedAt, past.at(-1)?.action, future.at(-1)?.action, past.length > 0, future.length > 0];
  }

  buildTools() {
    const { store } = this;
    const [symbol, text] = {
      saved: ["check", `Saved ${when(store.savedAt)}`],
      saving: ["open", "Saving"],
      waiting: ["alert", "Not saved yet, trying again"],
      failed: ["alert", "Not saved"],
      conflict: ["alert", "Two versions"],
    }[store.state];
    const undo = store.past.at(-1)?.action;
    const redo = store.future.at(-1)?.action;
    return [
      h("p", { class: `save-state ${store.state}`, title: store.message, role: "status" }, icon(symbol), text),
      iconButton("undo", undo ? `Undo: ${undo}` : "Undo", () => store.undo(), { disabled: !undo, key: "Ctrl+Z" }),
      iconButton("redo", redo ? `Do again: ${redo}` : "Do again", () => store.redo(), { disabled: !redo, key: "Ctrl+Shift+Z" }),
      iconButton("history", "Earlier versions", () => this.showVersions()),
    ];
  }

  key(event) {
    if (!(event.ctrlKey || event.metaKey) || event.altKey || event.target.closest?.("input[type=text], textarea, dialog")) return;
    const key = event.key.toLowerCase();
    if (key !== "z" && key !== "y") return;
    event.preventDefault();
    if (key === "y" || event.shiftKey) this.store.redo();
    else this.store.undo();
  }

  bannerState() {
    const { store } = this;
    return [store.notice, store.others > 0, store.outdated, store.session.scan.binding, store.state, store.message, store.lost];
  }

  buildBanners() {
    const { store } = this;
    const list = [];
    if (store.state === "failed") list.push(notice("attention", `Your last change is not saved. ${store.message} Undo it, or reload the page.`));
    if (store.lost) list.push(notice("attention", `Your last changes are kept in this browser, but not in the project yet. ${store.message}`));
    if (store.notice) {
      list.push(
        notice("info", store.notice, " ", button("Close", () => {
          store.notice = "";
          this.update();
        }, { kind: "plain small" })),
      );
    }
    if (store.others > 0) {
      list.push(notice("attention", "This sample is open in another window too. Change it in one window only."));
    }
    if (store.outdated) {
      list.push(notice("attention", "Another window saved a newer version of this sample. ", button("Load it", () => store.reload().catch(complain), { kind: "small" })));
    }
    if (store.session.scan.binding === "unverified") {
      list.push(
        notice(
          "attention",
          "These marks come from an older session, which did not identify its scan. Compare the marks with the rings in the scan. ",
          button("They match", () => store.change("Confirmed that the marks belong to this scan", (draft) => void (draft.scan.binding = "confirmed")), { kind: "small" }),
        ),
      );
    }
    return list;
  }

  // -------------------------------------------------------------------------
  // Dialogs

  async askConflict() {
    if (this.asking) return;
    this.asking = true;
    const keep = await dialog(
      "This sample was changed in two windows",
      [
        h("p", {}, "Another window saved this sample after this one opened it. Choose which version becomes the present one."),
        h("p", { class: "note" }, "The other version stays in the list of earlier versions."),
      ],
      [["Load the other version", "other"], ["Keep the version of this window", "mine", "primary"]],
    );
    this.asking = false;
    if (keep === null) return;
    try {
      await this.store.resolve(keep === "mine");
    } catch (error) {
      complain(error);
    }
  }

  async showDetails() {
    const { store } = this;
    const { sample } = store.session;
    const name = h("input", { type: "text", value: sample.name, maxlength: 120 });
    const notes = h("textarea", { rows: 5, maxlength: 5000 }, sample.notes);
    const answer = await dialog(
      "Sample details",
      [
        field("Name", name),
        field("Notes", notes, { note: "For example: where the timber was, and who took the sample." }),
        h("p", { class: "note" }, `Scan: ${store.session.scan.file_name}, ${store.session.scan.width} × ${store.session.scan.height} pixels, ${store.session.scan.bits} bits`),
      ],
      [["Take out of the project", "remove"], ["Cancel", null], ["Save", () => ({ name: nameIn(name), notes: notes.value }), "primary"]],
    );
    if (answer === "remove") await this.removeSample();
    if (!answer?.name || (answer.name === sample.name && answer.notes === sample.notes)) return;
    store.change("Changed the sample details", (draft) => void Object.assign(draft.sample, answer));
  }

  async removeSample() {
    const { store } = this;
    const sure = await dialog(
      `Take ${store.session.sample.name} out of the project?`,
      h("p", {}, "The scan stays in the project. The measurements move to the folder sessions/removed, so nothing is lost."),
      [["Cancel", false], ["Take it out", true, "primary"]],
    );
    if (!sure) return;
    try {
      await store.settle();
      await api.post(`/api/samples/${store.id}/remove`);
      store.dropJournal();
      location.hash = "#/";
    } catch (error) {
      complain(error);
    }
  }

  async showVersions() {
    const { store } = this;
    let versions;
    try {
      await store.settle();
      ({ versions } = await api.get(`/api/samples/${store.id}/versions`));
    } catch (error) {
      complain(error);
      return;
    }
    let chosen = versions[1]?.version ?? null;
    const list = versions.map((item, index) =>
      h(
        "label",
        { class: "choice", for: `version-${index}` },
        h("input", { type: "radio", name: "version", id: `version-${index}`, disabled: index === 0, checked: item.version === chosen, onchange: () => (chosen = item.version) }),
        h(
          "span",
          {},
          h("span", { class: "choice-name" }, index === 0 ? `${when(item.saved_at)}, the present version` : when(item.saved_at)),
          h("span", { class: "note" }, `${item.action || "New sample"}. ${plural(item.marks, "ring mark")}`),
        ),
      ),
    );
    const restore = await dialog(
      "Earlier versions",
      [
        h("p", {}, "Each change is kept for a while. When you go back to an earlier version, the present one stays in this list."),
        h("div", { class: "versions" }, list),
      ],
      [["Cancel", null], chosen && ["Go back to this version", () => chosen, "primary"]].filter(Boolean),
    );
    if (!restore) return;
    try {
      store.take(await api.post(`/api/samples/${store.id}/restore`, { version: restore }));
      toast("The earlier version is back.");
    } catch (error) {
      complain(error);
    }
  }

  // -------------------------------------------------------------------------
  // A scan that cannot be opened

  buildMissingScan() {
    const { store } = this;
    const location = h("input", { type: "text", autocomplete: "off", spellcheck: "false", placeholder: "/Users/…/scan.tif", onkeydown: (event) => event.key === "Enter" && find() });
    const find = async () => {
      try {
        store.scan = await api.post(`/api/scans/${store.scan.id}/location`, { path: location.value });
        this.openScan();
      } catch (error) {
        complain(error);
      }
    };
    const file = h("input", {
      type: "file",
      accept: "image/*,.tif,.tiff",
      onchange: async () => {
        try {
          const scan = await api.upload(file.files[0], () => {});
          if (scan.sha256 !== store.session.scan.sha256) {
            toast(`${scan.file_name} is not the scan that was measured. It is now in the project as another scan.`, { seconds: 12 });
            return;
          }
          store.scan = scan;
          this.openScan();
        } catch (error) {
          complain(error);
        }
      },
    });
    return h(
      "div",
      { class: "sheet" },
      h("h2", {}, "The scan cannot be opened"),
      notice("attention", this.scanProblem),
      h("p", {}, "Your measurements are safe. The steps Compare, Date and Report work without the scan, except for the picture in the report."),
      store.scan && [field("Where is the scan now?", location, { note: "Enter the full location of the file." }), h("div", { class: "row" }, button("Use this file", find, { kind: "primary" }))],
      field("Or add the same file again", file),
      h("p", {}, button("Try again", () => this.openScan())),
    );
  }
}
