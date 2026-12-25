// Step 6: compare the rings with trees whose years are known.

import * as api from "./api.js";
import { Chart, badge, button, choices, complain, field, h, live, notice, numberField, percent, plural, when } from "./ui.js";

const RING_COUNTS = [
  ["verified", "Confirmed on two radii", "Two reviewed paths give the same number of rings."],
  ["reviewed", "Reviewed once", "You checked every ring on one path."],
  ["automatic", "Automatic, not reviewed", "Nobody checked the rings yet."],
];
const BADGES = { recommended: "done", placed: "attention", candidate: "unsure", undated: "nothing" };
const BUILDING_NOTE =
  "A cutting date is not a building date. Builders often used fresh timber, but they also stored and reused it.";

export const statusBadge = (status, label) => badge(BADGES[status], label);

export const dateStep = {
  key: "date",
  title: "Date",

  state({ store }) {
    const { dating } = store.description;
    if (!dating) return ["open", "Not dated"];
    if (dating.stale) return ["attention", "Rings changed"];
    return [BADGES[dating.result.status], { recommended: "Dated", placed: "Within two years", candidate: "Not confirmed", undated: "No date" }[dating.result.status]];
  },

  panel(context) {
    const { store } = context;
    context.form ??= startForm(context);
    api
      .get("/api/references")
      .then((found) => {
        context.references = found;
        context.update();
      })
      .catch(complain);
    return [
      h("h2", {}, "Date the sample"),
      h("p", {}, "The program compares the ring widths with reference chronologies. These are ring records of many trees whose years are known."),
      live(
        () => [seriesList(store).map(({ key, name, rings }) => [key, name, rings]), store.session.sample.wood, context.references?.species, context.form, ringCount(context)],
        () => form(context),
      ),
      live(
        () => context.references,
        () => context.references && referenceText(context.references),
      ),
    ];
  },

  /** The main button stays in view below the form. */
  action(context) {
    const { store } = context;
    return live(
      () => [seriesList(store).length > 0, Boolean(store.description.dating), Boolean(context.running)],
      () =>
        seriesList(store).length > 0 &&
        button(context.running ? "Dating" : store.description.dating ? "Date again" : "Date this sample", () => start(context), {
          kind: "primary",
          disabled: Boolean(context.running),
        }),
    );
  },

  page(context) {
    const { store } = context;
    const probability = new Chart(250);
    const support = new Chart(210);
    context.closing.push(() => (probability.close(), support.close()));
    const result = live(
      () => [store.description.dating, context.running, context.problem, Boolean(context.references)],
      () => {
        const { dating } = store.description;
        if (context.running) return running(context);
        if (context.problem) return notice("attention", context.problem);
        return dating ? verdict(context, dating, probability, support) : empty();
      },
    );
    context.onupdate = () => {
      result.update();
      const { dating } = store.description;
      if (!dating) return;
      probability.show(`/api/samples/${store.id}/chart/probability?at=${dating.at}`);
      support.show(`/api/samples/${store.id}/chart/support?at=${dating.at}`);
    };
    return [result];
  },
};

const seriesList = (store) => Object.values(store.description.paths).flatMap((path) => path.series);

function startForm({ store, project }) {
  const used = store.description.dating?.settings ?? {};
  const [latitude, longitude] = used.location ?? [project.place.latitude, project.place.longitude];
  return {
    series: null,
    latitude,
    longitude,
    year_from: used.year_from ?? project.years.from,
    year_to: used.year_to ?? project.years.to,
    ring_count: null, // null follows the state of the measurement
  };
}

const chosenSeries = ({ store, form }) => {
  const list = seriesList(store);
  return list.find((item) => item.key === form.series) ?? list.find((item) => item.key === store.description.default_series) ?? list[0];
};

/** What the session shows about the ring count of the chosen series. */
function ringCount(context) {
  const series = chosenSeries(context);
  const path = Object.values(context.store.description.paths).find((item) => item.series.includes(series));
  return path?.ring_count ?? "automatic";
}

function form(context) {
  const { store, form: values, project } = context;
  const list = seriesList(store);
  if (!list.length) return notice("info", "Measure the rings first. ", h("a", { href: context.link("rings") }, "Go to Rings"));
  const chosen = chosenSeries(context);
  const set = (name) => (value) => {
    values[name] = value;
    context.update();
  };
  const wood = store.session.sample.wood;
  const species = context.references?.species ?? [];
  const known = species.some((item) => item.code === wood);
  const automatic = ringCount(context);
  const named = (key) => RING_COUNTS.find(([name]) => name === key)[1].toLowerCase();
  return [
    list.length > 1 &&
      field(
        "Rings to date",
        h(
          "select",
          { onchange: (event) => set("series")(event.target.value) },
          list.map((item) => h("option", { value: item.key, selected: item === chosen }, `Path ${item.name}, ${plural(item.rings, "ring")}`)),
        ),
      ),
    field(
      "Kind of wood",
      h(
        "select",
        {
          id: "wood",
          onchange: (event) => store.change("Changed the kind of wood", (draft) => void (draft.sample.wood = event.target.value)),
        },
        h("option", { value: "", selected: !wood }, "Not known, try all"),
        species.map((item) => h("option", { value: item.code, selected: item.code === wood }, `${item.name} (${item.count})`)),
        wood && !known && h("option", { value: wood, selected: true }, `${wood} (no references)`),
      ),
      { note: "Choose it only when you are sure. The number of references is in parentheses." },
    ),
    h(
      "div",
      { class: "pair" },
      numberField("Latitude", { value: values.latitude, low: -90, high: 90, optional: true, onvalue: set("latitude") }),
      numberField("Longitude", { value: values.longitude, low: -180, high: 180, optional: true, onvalue: set("longitude") }),
    ),
    h("p", { class: "note" }, project.place.name ? `The project place is ${project.place.name}. West is negative.` : "West is negative."),
    h(
      "div",
      { class: "pair" },
      numberField("Earliest year", { value: values.year_from, low: 1, high: 3000, whole: true, onvalue: set("year_from") }),
      numberField("Latest year", { value: values.year_to, low: 1, high: 3000, whole: true, onvalue: set("year_to") }),
    ),
    h("p", { class: "note" }, "Years in which the last ring could have grown. Leave room on both sides."),
    choices("How well is the ring count known?", "ring-count", RING_COUNTS, values.ring_count ?? automatic, (key) => set("ring_count")(key === automatic ? null : key)),
    h(
      "p",
      { class: "note" },
      values.ring_count ? `You changed this. Your measurements show: ${named(automatic)}.` : "This is filled in from your measurements. You can change it.",
    ),
  ];
}

function referenceText({ count, folder, first_year: first, last_year: last }) {
  if (!count) {
    return notice(
      "attention",
      h("p", {}, "There are no reference chronologies in this folder, so nothing can be dated yet:"),
      h("p", { class: "path" }, folder),
      h("p", {}, "Start the workbench with --reference and the folder that holds them."),
    );
  }
  return h("p", { class: "note" }, `${plural(count, "reference")} from ${first} to ${last}${folder ? ` in ${folder}` : ", included in the program"}`);
}

async function start(context) {
  const { store, form: values } = context;
  if (values.year_from > values.year_to) {
    context.problem = "The earliest year must not be after the latest year.";
    context.update();
    return;
  }
  if ((values.latitude === null) !== (values.longitude === null)) {
    context.problem = "Enter both latitude and longitude, or leave both empty.";
    context.update();
    return;
  }
  context.problem = "";
  context.running = { message: "Saving", seconds: 0 };
  context.update();
  try {
    await store.settle();
    const { series: _, ring_count: count, ...rest } = values;
    const { job } = await api.post(`/api/samples/${store.id}/date`, {
      ...rest,
      series: chosenSeries(context).key,
      species: store.session.sample.wood || null,
      ring_count: count ?? ringCount(context),
    });
    await api.finish(job, (message, seconds) => {
      context.running = { message, seconds: Math.round(seconds) };
      context.update();
    });
    store.description = (await api.get(`/api/samples/${store.id}`)).description;
  } catch (error) {
    context.problem = error.message;
  }
  context.running = null;
  store.changed();
}

function running({ running: { message, seconds } }) {
  return h(
    "section",
    { class: "working", role: "status" },
    h("progress", { "aria-label": "Dating" }),
    h("p", {}, message),
    h("p", { class: "note" }, seconds > 2 ? `${plural(seconds, "second")} so far. You can go on working in the other steps.` : ""),
  );
}

const empty = () =>
  h(
    "section",
    { class: "empty" },
    h("h2", {}, "Not dated yet"),
    h("p", {}, "Trees of one region grow wide rings in good years and narrow rings in bad years. The same pattern in your timber and in dated trees shows when your timber grew. This is called cross-dating."),
    h("p", {}, "Check the entries on the right, then choose Date this sample."),
  );

function verdict(context, dating, probability, support) {
  const { store } = context;
  const { result, meaning } = dating;
  const { status, outer_ring_year: year } = result;
  const range = result.year_range;
  const figures = [
    ["Last dated ring", year],
    ["Exactly this year", result.probability === null ? null : percent(result.probability)],
    ["Within two years of it", result.placement_probability === null ? null : percent(result.placement_probability)],
    ["Range that is 95% certain", range && (range[0] === range[1] ? range[0] : `${range[0]} to ${range[1]}`)],
  ].filter(([, value]) => value !== null && value !== undefined);
  return [
    dating.stale &&
      notice("attention", "The rings changed after this result. Date the sample again. The result below belongs to the earlier rings."),
    h(
      "section",
      { class: "verdict" },
      statusBadge(status, dating.label),
      h("h2", {}, year === null ? "No reliable date" : (meaning?.headline ?? `Last ring: ${year}`)),
      h("p", { class: "summary" }, result.summary),
      result.next_step && h("div", { class: "next-step" }, h("h3", {}, "What to do next"), h("p", {}, result.next_step)),
      figures.length > 0 && h("dl", { class: "figures" }, figures.map(([label, value]) => h("div", {}, h("dt", {}, label), h("dd", {}, String(value))))),
    ),
    result.rings_to_check.length > 0 && ringsToCheck(context, dating),
    meaning &&
      h(
        "section",
        { class: "meaning" },
        h("h3", {}, "What this says about the tree"),
        h("p", {}, meaning.text),
        meaning.reasons.map((reason) => h("p", {}, reason)),
        year !== null && h("p", {}, BUILDING_NOTE),
        meaning.kind === "not_before" && h("p", {}, h("a", { href: context.link("edge") }, "Check the outer edge")),
      ),
    result.posterior?.length > 0 && h("section", { class: "charts" }, h("h3", {}, "How probable each year is"), probability.element),
    result.local_support.length > 0 &&
      h(
        "section",
        { class: "charts" },
        h("h3", {}, "Support along the rings"),
        h("p", { class: "note" }, "Each bar is a block of rings. A striped bar below the line speaks against the date, often because of a missed or a false ring."),
        support.element,
      ),
    result.evidence.length > 0 && evidence(result.evidence, context.references?.species ?? []),
    result.alternatives.length > 0 &&
      h(
        "section",
        {},
        h("h3", {}, "Other possible years"),
        h("ul", { class: "years" }, result.alternatives.map((item) => h("li", {}, h("strong", {}, String(item.year)), item.probability !== null && ` ${percent(item.probability)}`))),
      ),
    result.warnings.length > 0 && h("section", {}, h("h3", {}, "Warnings"), h("ul", {}, result.warnings.map((text) => h("li", {}, text)))),
    h("p", { class: "note" }, `Path ${dating.series_name ?? "no longer there"}, dated ${when(dating.at)} with ${result.engine}.`),
    store.description.open_points.length > 0 && h("p", {}, h("a", { href: context.link("report") }, `${plural(store.description.open_points.length, "point")} in this sample ${store.description.open_points.length === 1 ? "is" : "are"} still open`)),
  ];
}

/** What to look for in some rings: the words of the link, and the explanation above the strip. */
function question({ kind, count = 1, from_ring: from, to_ring: to }) {
  const rings = from === to ? `ring ${from}` : `rings ${from} to ${to}`;
  const several = count > 1;
  if (kind === "missing") {
    return [
      `${several ? `About ${count} rings` : "A ring"} may be missing near ${rings}`,
      several
        ? `The dating would fit better with about ${count} more rings here. Look for missed or absent rings.`
        : "The dating would fit better with one more ring here. Look for a missed or an absent ring.",
    ];
  }
  if (kind === "extra") {
    return [
      `${several ? `About ${count} marks` : "One mark"} may be too many near ${rings}`,
      several
        ? `The dating would fit better with about ${count} rings less here. Look for false marks.`
        : "The dating would fit better with one ring less here. Look for a false mark.",
    ];
  }
  return [`Count ${rings} again`, "The dating cannot show whether the number of rings here is right. Count them again on the strip and on the wood."];
}

function ringsToCheck(context, dating) {
  return h(
    "section",
    { class: "box" },
    h("h3", {}, "Rings to check"),
    h("p", {}, "If the ring count is wrong, the error is most likely near these rings. Choose a line to open them on the strip."),
    h(
      "ul",
      { class: "links" },
      dating.result.rings_to_check.map((item) => {
        const [what, why] = question(item);
        return h(
          "li",
          {},
          h("a", { href: context.link("rings", { series: dating.series, from: item.from_ring, to: item.to_ring, why }) }, what),
          h("span", { class: "note" }, ` Probability of an error: ${percent(item.probability)}. Grown from ${item.years[0]} to ${item.years[1]}.`),
        );
      }),
    ),
  );
}

function evidence(rows, species) {
  const wood = (code) => species.find((item) => item.code === code)?.name ?? code;
  const located = rows.some((row) => row.distance_km !== null);
  const columns = [["Reference"], ["Wood"], located && ["Distance", "number"], ["r", "number"], ["t", "number"], ["Shared years", "number"], ["Years covered"]];
  return h(
    "section",
    {},
    h("h3", {}, "Evidence"),
    h("p", { class: "note" }, "The most important references for this year. r is the correlation: 1 is a perfect match. t also counts the shared years. One t above 3.5 can be chance, because many years are tried. Several high values at the same year are strong evidence."),
    h(
      "div",
      { class: "table-place", tabIndex: 0, role: "region", "aria-label": "Evidence" },
      h(
        "table",
        {},
        h("thead", {}, h("tr", {}, columns.filter(Boolean).map(([name, kind = ""]) => h("th", { scope: "col", class: kind }, name)))),
        h(
          "tbody",
          {},
          rows.map((row) =>
            h(
              "tr",
              {},
              h("th", { scope: "row" }, row.name, h("span", { class: "note" }, ` ${row.reference}`)),
              h("td", {}, wood(row.species)),
              located && h("td", { class: "number" }, row.distance_km === null ? "not known" : `${Math.round(row.distance_km)} km`),
              h("td", { class: "number" }, row.correlation.toFixed(2)),
              h("td", { class: "number" }, row.t.toFixed(1)),
              h("td", { class: "number" }, String(row.overlap)),
              h("td", {}, `${row.first_year} to ${row.last_year}`),
            ),
          ),
        ),
      ),
    ),
  );
}
