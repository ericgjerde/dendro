// All timbers of a building on one time axis, one row for each timber.

import * as api from "./api.js";
import { topBar } from "./frame.js";
import { statusBadge } from "./step-date.js";
import { badge, button, h, notice, percent, plural, replace, when } from "./ui.js";

export class BuildingPage {
  static async open(root, project) {
    const page = new BuildingPage(root, project);
    page.building = await api.get("/api/building");
    page.build();
    return page;
  }

  constructor(root, project) {
    this.root = root;
    this.project = project;
  }

  close() {
    this.closed = true;
  }

  async start() {
    this.problem = "";
    this.running = "Starting";
    this.build();
    try {
      const { job } = await api.post("/api/building");
      await api.finish(job, (message) => {
        this.running = message;
        this.build();
      });
      this.building = await api.get("/api/building");
    } catch (error) {
      this.problem = error.message;
    }
    this.running = "";
    this.build();
  }

  build() {
    if (this.closed) return;
    const { rows, at } = this.building;
    replace(
      this.root,
      topBar(this.project, { title: [h("h1", {}, "All timbers together")] }),
      h(
        "main",
        { class: "sheet building" },
        h("p", {}, "Timbers of one building often come from trees that grew at the same time and place. Dated together, they support each other, also when one of them alone is not certain."),
        h("p", {}, button(this.running ? "Dating" : rows.length ? "Date all timbers again" : "Date all timbers together", () => this.start(), { kind: "primary", disabled: Boolean(this.running) })),
        this.running && h("section", { class: "working", role: "status" }, h("progress", { "aria-label": "Dating" }), h("p", {}, this.running)),
        this.problem && notice("attention", this.problem),
        rows.length > 0 && [timeline(rows), h("p", { class: "note" }, `Dated ${when(at)}.`)],
      ),
    );
  }
}

const probabilities = ({ probability, placement_probability: near }) =>
  `${percent(probability)} for exactly this year${near === null ? "" : `, ${percent(near)} within two years`}`;

/** Each bar runs from the first to the last dated ring. */
function timeline(rows) {
  const spans = rows.map(({ result, rings }) => {
    const year = result.outer_ring_year;
    return year === null || !rings ? null : [year - rings + 1, year];
  });
  const known = spans.filter(Boolean);
  const low = known.length ? Math.min(...known.map(([from]) => from)) : 0;
  const high = known.length ? Math.max(...known.map(([, to]) => to)) : 1;
  const step = [5, 10, 20, 25, 50, 100, 200].find((years) => (high - low) / years <= 8) ?? 500;
  const first = Math.floor(low / step) * step;
  const last = Math.ceil((high + 1) / step) * step;
  const share = (year) => `${((year - first) / (last - first)) * 100}%`;
  const ticks = [];
  for (let year = first; year <= last; year += step) ticks.push(year);
  const place = (node, left, width) => {
    node.style.left = left;
    if (width !== undefined) node.style.width = width;
    return node;
  };
  const grid = () => ticks.map((year) => place(h("i", { class: "tick" }), share(year)));
  /** The bar with its years. A short bar has no room for them, so they stand beside it. */
  const bar = ([from, to], kind) => {
    const years = h("span", {}, `${from} to ${to}`);
    const size = (to + 1 - from) / (last - first);
    const node = place(h("div", { class: `bar ${kind}`, title: `Rings from ${from} to ${to}` }), share(from), `${size * 100}%`);
    if (size >= 0.3) {
      node.append(years);
      return node;
    }
    years.className = "beside";
    if ((last - to - 1) / (last - first) >= 0.3) years.style.left = share(to + 1);
    else years.style.right = `${((last - from) / (last - first)) * 100}%`;
    return [node, years];
  };
  return h(
    "div",
    { class: "table-place", tabIndex: 0, role: "region", "aria-label": "Timbers" },
    h(
      "table",
      { class: "timbers" },
      h(
        "thead",
        {},
        h(
          "tr",
          {},
          h("th", { scope: "col" }, "Timber"),
          h("th", { scope: "col", class: "time" }, h("span", { class: "unseen" }, "Years"), known.length > 0 && h("div", { class: "axis" }, ticks.map((year) => place(h("span", {}, String(year)), share(year))))),
          h("th", { scope: "col" }, "Result"),
          h("th", { scope: "col" }, "Supported by"),
        ),
      ),
      h(
        "tbody",
        {},
        rows.map((row, index) => {
          const { result, meaning } = row;
          const span = spans[index];
          const cutting = meaning?.kind === "cutting_date";
          return h(
            "tr",
            {},
            h("th", { scope: "row" }, h("a", { href: `#/sample/${row.sample_id}/date` }, row.name), row.stale && badge("attention", "Rings changed since then")),
            h(
              "td",
              { class: "time" },
              h(
                "div",
                { class: "bars" },
                known.length > 0 && grid(),
                span && bar(span, `${result.status} ${cutting ? "cutting" : "open-end"}`),
              ),
            ),
            h(
              "td",
              {},
              statusBadge(result.status, row.label),
              h("p", { class: "headline" }, result.outer_ring_year === null ? "No reliable date" : meaning?.headline),
              result.probability !== null && h("p", { class: "note" }, probabilities(result)),
              h("details", { class: "fold" }, h("summary", {}, "More"), h("p", {}, result.summary), result.next_step && h("p", {}, result.next_step), result.rings_to_check.length > 0 && h("p", {}, `${plural(result.rings_to_check.length, "place")} to check. Date this timber alone to see them.`)),
            ),
            h("td", {}, result.supported_by?.length ? result.supported_by.join(", ") : "No other timber"),
          );
        }),
      ),
    ),
    h("p", { class: "note" }, "A bar with a thick end line stops at the bark edge. An open end means that outer rings are missing. A striped bar is not certain."),
  );
}
