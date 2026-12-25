// All timbers of a building on one time axis, one row for each timber.

import * as api from "./api.js";
import { topBar } from "./frame.js";
import { BUILDING_NOTE, relativeList, statusBadge } from "./step-date.js";
import { badge, button, h, live, notice, percent, plural, replace, when, working } from "./ui.js";

const NAMED = 5; // Up to this many supporting timbers stand in the table. More would make every row high.

export class BuildingPage {
  static async open(root, project) {
    const page = new BuildingPage(root, project, await api.get("/api/building"));
    // The calculation goes on while the user is on other pages.
    if (page.building.job) page.follow(page.building.job);
    return page;
  }

  constructor(root, project, building) {
    this.building = building;
    this.running = null;
    this.problem = building.problem;
    this.state = live(
      () => [this.running, this.problem, this.building.at],
      () => [
        h("p", {}, button(this.running ? "Dating" : this.building.at ? "Date all timbers again" : "Date all timbers together", () => this.start(), { kind: "primary", disabled: Boolean(this.running) })),
        this.running && working(this.running),
        this.problem && notice("attention", this.problem),
      ],
    );
    this.result = live(
      () => this.building,
      () => this.building.at && result(this.building),
    );
    replace(
      root,
      topBar(project, { title: [h("h1", {}, "All timbers together")] }),
      h(
        "main",
        { class: "sheet building" },
        h("p", {}, "Timbers of one building often come from trees that grew at the same time and place. Dated together, they support each other, also when one of them alone is not certain."),
        this.state,
        this.result,
      ),
    );
  }

  close() {
    this.closed = true;
  }

  update() {
    this.state.update();
    this.result.update();
  }

  async start() {
    this.problem = "";
    this.running = { message: "Starting", seconds: 0 };
    this.update();
    try {
      await this.follow((await api.post("/api/building")).job);
    } catch (error) {
      this.stop(error);
    }
  }

  async follow(job) {
    this.running = { message: "Starting", seconds: 0 };
    this.update();
    try {
      await api.finish(job, (message, seconds) => {
        this.running = { message, seconds: Math.round(seconds) };
        this.update();
      });
      this.building = await api.get("/api/building");
      this.stop();
    } catch (error) {
      this.stop(error);
    }
  }

  stop(error = null) {
    this.running = null;
    this.problem = error?.message ?? "";
    if (!this.closed) this.update();
  }
}

function result({ rows, matches, left_out: missing, warnings, at }) {
  const changed = rows.filter((row) => row.stale).map((row) => row.name);
  return [
    changed.length > 0 &&
      notice("attention", `The rings of ${changed.join(", ")} changed after this result. Date all timbers again, because each result here depends on the others.`),
    // They can explain a row without a date, so they stand above the table.
    warnings.length > 0 && notice("attention", ...warnings.map((text) => h("p", {}, text))),
    rows.length > 0 && timeline(rows),
    missing.length > 0 && notice("info", ...missing.map(({ name, reason }) => h("p", {}, `${name} is not part of this result. ${reason}`))),
    rows.length > 1 && relativeDates(matches),
    h("p", { class: "note" }, `Dated ${when(at)}. The page Date of each sample shows this result with its evidence.`),
  ];
}

const supporters = (names) => {
  if (!names.length) return "No other timber";
  const list = names.join(", ");
  return names.length <= NAMED ? list : h("details", { class: "fold" }, h("summary", {}, plural(names.length, "timber")), h("p", { class: "note" }, list));
};

/** The years between the last rings of two timbers. No calendar year is needed for them. */
function relativeDates(matches) {
  if (!matches.length) return h("section", {}, h("h2", {}, "Years between the timbers"), h("p", {}, "No two timbers match each other well enough for a relative date."));
  const needed = matches.filter((match) => match.needed);
  return h(
    "section",
    {},
    h("h2", {}, "Years between the timbers"),
    h("p", { class: "note" }, "These relative dates come from the rings of the timbers. They also hold when no calendar year is known. “Ends” means the last measured ring."),
    relativeList(needed),
    h(
      "details",
      { class: "fold" },
      h("summary", {}, matches.length === 1 ? "Details of this pair" : `All ${matches.length} pairs with details`),
      h(
        "div",
        { class: "table-place", tabIndex: 0, role: "region", "aria-label": "Pairs of timbers" },
        h(
          "table",
          {},
          h("thead", {}, h("tr", {}, [["Relative date"], ["Probability", "number"], ["r", "number"], ["t", "number"], ["Shared years", "number"]].map(([name, kind = ""]) => h("th", { scope: "col", class: kind }, name)))),
          h(
            "tbody",
            {},
            matches.map((match) =>
              h(
                "tr",
                {},
                h("td", {}, match.text),
                h("td", { class: "number" }, percent(match.text_probability)),
                h("td", { class: "number" }, match.correlation.toFixed(2)),
                h("td", { class: "number" }, match.t.toFixed(1)),
                h("td", { class: "number" }, String(match.overlap)),
              ),
            ),
          ),
        ),
      ),
      h("p", { class: "note" }, "r is the correlation: 1 is a perfect match. t also counts the shared years."),
    ),
  );
}

/** What the timber gives without the others: a year, a year that is not certain, or nothing. */
function alone({ alone: found }) {
  if (!found || found.probability < 0.5) return "No date";
  return [found.probability >= 0.99 ? `${found.year}` : `${found.year}?`, h("p", { class: "note" }, percent(found.probability))];
}

/** Each bar runs from the first to the last dated ring. */
function timeline(rows) {
  const spans = rows.map(({ result: { outer_ring_year: year, sample } }) => (year === null ? null : [sample.first_ring_year, year]));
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
  const probability = ({ outer_ring_year: year, probability: exact, placement_probability: near, status }) =>
    status === "placed" ? `${percent(near)} within two years, ${percent(exact)} for ${year}` : percent(exact);
  return h(
    "section",
    {},
    h(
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
            h("th", { scope: "col", class: "time", hidden: !known.length }, h("span", { class: "unseen" }, "Years"), h("div", { class: "axis" }, ticks.map((year) => place(h("span", {}, String(year)), share(year))))),
            h("th", { scope: "col" }, "Together"),
            h("th", { scope: "col" }, "Alone"),
            h("th", { scope: "col" }, "Supported by"),
          ),
        ),
        h(
          "tbody",
          {},
          rows.map((row, index) => {
            const { result: found, meaning, checks } = row;
            const link = `#/sample/${row.sample_id}/date`;
            const span = spans[index];
            const places = `${plural(checks.length, "place")} to check`;
            const more = [...found.warnings, found.next_step].filter(Boolean).map((text) => h("p", { class: "note" }, text));
            return h(
              "tr",
              {},
              h("th", { scope: "row" }, h("a", { href: link }, row.name), row.stale && badge("attention", "Rings changed since then"), row.replaced && h("span", { class: "note" }, "Dated alone later. Its own page shows that result.")),
              h(
                "td",
                { class: "time", hidden: !known.length },
                h(
                  "div",
                  { class: "bars" },
                  grid(),
                  span && bar(span, `${found.status} ${meaning?.kind === "cutting_date" ? "cutting" : "open-end"}`),
                ),
              ),
              h(
                "td",
                {},
                statusBadge(found.status, row.label),
                found.outer_ring_year !== null && [h("p", { class: "headline" }, meaning?.headline ?? row.year_text), h("p", { class: "note" }, probability(found))],
                checks.length > 0 && h("p", {}, row.replaced ? places : h("a", { href: link }, places)),
                // Without a date, the reason is the result.
                found.outer_ring_year === null ? more : more.length > 0 && h("details", { class: "fold" }, h("summary", {}, "More"), more),
              ),
              h("td", {}, alone(found)),
              h("td", {}, supporters(row.supported_by)),
            );
          }),
        ),
      ),
    ),
    known.length > 0 && h("p", { class: "note" }, "A bar with a thick end line stops at the bark edge. A bar with an open end does not show when the tree was cut. A striped bar is not certain."),
    known.length > 0 && h("p", {}, BUILDING_NOTE),
  );
}
