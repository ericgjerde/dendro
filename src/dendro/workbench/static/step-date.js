// Step 6: compare the rings with trees whose years are known.

import * as api from "./api.js";
import { LAST_RINGS } from "./model.js";
import { Chart, badge, button, check, choices, complain, field, h, live, notice, numberField, percent, plural, when, working } from "./ui.js";

const RING_COUNTS = [
  ["verified", "Confirmed on two paths", "Two reviewed paths give the same number of rings."],
  ["reviewed", "Reviewed once", `You checked every ring on the path, and the last ${LAST_RINGS} one by one.`],
  ["automatic", "Automatic, not reviewed", "The review of a path is not finished."],
];
const BADGES = { recommended: "done", placed: "attention", candidate: "unsure", undated: "nothing" };
const SHORT_LABELS = { recommended: "Dated", placed: "Within two years", candidate: "Not confirmed", undated: "No date" };
const SHOWN_MATCHES = 5; // The relative dates of a large building beyond these stay closed.
export const BUILDING_NOTE =
  "A cutting date is not a building date. Builders often used fresh timber, but they also stored and reused it.";

export const statusBadge = (status, label) => badge(BADGES[status], label);

export const dateStep = {
  key: "date",
  title: "Date",

  state({ store }) {
    const { dating } = store.description;
    if (!dating) return ["open", "Not dated"];
    if (dating.stale) return ["attention", "Rings changed"];
    return [BADGES[dating.result.status], SHORT_LABELS[dating.result.status]];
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
      h("p", {}, "The program compares the ring widths with reference trees. These are many trees of the region whose years are known."),
      live(
        () => context.references?.problem,
        () => context.references?.problem && notice("attention", h("p", {}, "Nothing can be dated yet."), h("p", {}, context.references.problem)),
      ),
      live(
        () => [combination(context), context.form, store.session.sample.wood, context.references],
        () => form(context),
      ),
      live(
        () => context.references,
        () => context.references?.count > 0 && referenceText(context.references),
      ),
    ];
  },

  /** The main button stays in view below the form. */
  action(context) {
    const { store } = context;
    const ready = () => {
      const rings = combination(context);
      return Boolean(rings && !rings.problem && context.references && !context.references.problem);
    };
    return live(
      () => [ready(), store.description.dating?.at, store.description.dating?.stale, Boolean(context.running)],
      () => {
        const { dating } = store.description;
        const done = dating && !dating.stale;
        const name = context.running ? "Dating" : dating?.together ? "Date this sample alone" : dating ? "Date again" : "Date this sample";
        return ready() && button(name, () => start(context), { kind: done ? "" : "primary", disabled: Boolean(context.running) });
      },
    );
  },

  page(context) {
    const { store } = context;
    const curve = new Chart(200);
    const probability = new Chart(230);
    context.closing.push(() => (curve.close(), probability.close()));
    const result = live(
      () => [store.description.dating, context.running, context.problem, store.description.open_points.length, store.description.combined?.problem, context.references?.problem],
      () => {
        const { dating } = store.description;
        if (context.running) return working(context.running);
        if (context.problem) return notice("attention", context.problem);
        return dating ? verdict(context, dating, curve, probability) : empty(store.description.combined, context.references, store.description.dating_problem);
      },
    );
    context.onupdate = () => {
      result.update();
      const { dating } = store.description;
      if (!dating) return;
      curve.show(`/api/samples/${store.id}/chart/curve?at=${dating.at}`);
      probability.show(`/api/samples/${store.id}/chart/probability?at=${dating.at}`);
    };
    return [result];
  },
};

// ---------------------------------------------------------------------------
// What to date

function startForm({ store, project }) {
  const { dating } = store.description;
  const used = dating?.settings ?? {};
  const [latitude, longitude] = used.location ?? [project.place.latitude, project.place.longitude];
  return {
    without: used.without ?? [], // Paths that the user switched off
    latitude,
    longitude,
    year_from: used.year_from ?? project.years.from,
    year_to: used.year_to ?? project.years.to,
    // null follows the measurements. What the user said holds until a ring changes.
    ring_count: used.by_hand && !dating.stale ? used.ring_count : null,
  };
}

/** The paths that a date would rest on. Another selection of paths comes from the server. */
function combination(context) {
  const { store, form: values } = context;
  const { combined } = store.description;
  const without = values.without.filter((key) => combined?.series.some((item) => item.key === key));
  if (!without.length) return combined;
  const key = `${store.revision} ${without}`;
  if (context.selection?.key !== key) {
    const last = context.selection?.rings ?? combined;
    context.selection = { key, rings: last };
    api
      .get(`/api/samples/${store.id}/combined?without=${without}`)
      .then((rings) => {
        if (context.selection.key !== key) return;
        context.selection.rings = rings;
        context.update();
      })
      .catch(complain);
  }
  return context.selection.rings;
}

function form(context) {
  const { store, form: values, project } = context;
  const rings = combination(context);
  if (!store.description.combined) return notice("info", "Measure the rings first. ", h("a", { href: context.link("rings") }, "Go to Rings"));
  const set = (name) => (value) => {
    values[name] = value;
    context.update();
  };
  const automatic = rings?.ring_count ?? "automatic";
  const named = (key) => RING_COUNTS.find(([name]) => name === key)[1].toLowerCase();
  return [
    rings && !rings.problem && automatic === "automatic" && !values.ring_count && checkFirst(context, rings),
    store.description.combined.series.length > 1 && paths(context, rings, set("without")),
    rings === null && notice("info", "Choose at least one path."),
    rings?.problem && notice("attention", rings.problem),
    field("Kind of wood", woodList(context), {
      note: `Choose the species only when you are sure of it. A type of wood helps too.${context.references?.count ? " The number of reference sites is in parentheses." : ""}`,
    }),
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
    rings?.ring_count_note && !values.ring_count && h("p", { class: "note" }, rings.ring_count_note),
  ];
}

/** The engine allows for many errors in an unchecked count, so the user should know it before the calculation. */
function checkFirst({ store, link }, rings) {
  const ids = new Set(rings.series.filter((item) => item.used && !item.reviewed).map((item) => item.path));
  const open = [...ids].map((id) => store.path(id));
  const names = open.map((path) => path.name);
  return notice(
    "attention",
    h("p", {}, h("strong", {}, "Check the marks first.")),
    h("p", {}, `The review of ${names.length > 1 ? `paths ${names.slice(0, -1).join(", ")} and ${names.at(-1)}` : `path ${names[0]}`} is not finished. For an unchecked count the program allows for 2 to 42 errors in 100 rings, so it almost never gives an exact year.`),
    h("p", {}, h("a", { href: link("rings", { path: open[0].id }) }, `Go to the rings of path ${names[0]}`)),
  );
}

/** Every path that fits the longest one takes part. The user can switch these off. */
function paths(context, rings, set) {
  const { form: values, store } = context;
  const list = (rings ?? store.description.combined).series;
  return h(
    "fieldset",
    { class: "choices" },
    h("legend", {}, "Paths to use"),
    list.map((item) => {
      const off = values.without.includes(item.key);
      const change = (on) => set(on ? values.without.filter((key) => key !== item.key) : [...values.without, item.key]);
      return check(`Path ${item.name}, ${plural(item.rings, "ring")}`, item.used && !off, change, item.note || null, !item.used && !off);
    }),
    h("p", { class: "note" }, "The program dates the average of all paths that fit together. Random differences cancel out in the average, so it dates better than one path."),
  );
}

function woodList({ store, references }) {
  const { wood } = store.session.sample;
  const groups = references?.wood ?? [];
  const known = groups.some(({ choices: list }) => list.some((item) => item.value === wood));
  const option = (value, name) => h("option", { value, selected: value === wood }, name);
  return h(
    "select",
    { id: "wood", onchange: (event) => store.change("Changed the kind of wood", (draft) => void (draft.sample.wood = event.target.value)) },
    option("", "Not known, compare with every kind"),
    groups.map(({ title, choices: list }) => h("optgroup", { label: title }, list.map(({ value, name, count }) => option(value, count === null ? name : `${name} (${count})`)))),
    wood && !known && option(wood, references ? `${wood} (no references)` : wood),
  );
}

function referenceText({ count, file, first_year: first, last_year: last }) {
  return h("p", { class: "note" }, `${plural(count, "reference site")} from ${first} to ${last}, ${file ? "from the file " : "included in the program"}`, file && h("span", { class: "path", title: file }, file.split(/[\\/]/).pop()), ".");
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
    const { job } = await api.post(`/api/samples/${store.id}/date`, { ...values, species: store.session.sample.wood || null });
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

// ---------------------------------------------------------------------------
// The result

const empty = (rings, references, problem) =>
  h(
    "section",
    { class: "empty" },
    h("h2", {}, "Not dated yet"),
    problem && notice("attention", problem),
    h("p", {}, "Trees of one region grow wide rings in good years and narrow rings in bad years. The same pattern in your timber and in dated trees shows when your timber grew. This is called cross-dating."),
    h("p", {}, !rings ? "Measure the rings of this sample first." : rings.problem || references?.problem || "Check the entries on the right, then choose Date this sample."),
  );

function verdict(context, dating, curve, probability) {
  const { store } = context;
  const { result, meaning, company, checks } = dating;
  const { status, outer_ring_year: year } = result;
  const open = store.description.open_points.length;
  return [
    dating.stale &&
      notice("attention", "The rings changed after this result. Date the sample again. The result below belongs to the earlier rings."),
    dating.news && notice("info", `${dating.news} Date the sample again to use it.`),
    h(
      "section",
      { class: "verdict" },
      statusBadge(status, dating.label),
      h("h2", {}, year === null ? "No reliable date" : (meaning?.headline ?? `Last ring: ${dating.year_text}`)),
      h("p", { class: "summary" }, result.summary),
      nextStep(context, dating),
      year !== null && figures([["Last dated ring", dating.year_text], [`Exactly ${year}`, percent(result.probability)], [`From ${year - 2} to ${year + 2}`, percent(result.placement_probability)]]),
    ),
    h("section", {}, dating.basis.map((text) => h("p", {}, text))),
    checks.length > 0 && ringsToCheck(context, checks),
    company && otherTimbers(company),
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
    result.curve && signals(result, curve),
    year !== null && chances(context, dating, probability),
    result.evidence.length > 0 && evidence(result.evidence),
    dating.likely_wood.length > 0 &&
      h(
        "section",
        {},
        h("h3", {}, "Which kinds of wood fit best"),
        h("ul", { class: "years" }, dating.likely_wood.map((item) => h("li", {}, h("strong", {}, item.name), ` ${percent(item.probability)}`))),
        h("p", { class: "note" }, "This only ranks the references that fit. It does not identify the wood."),
      ),
    result.warnings.length > 0 && h("section", {}, h("h3", {}, "Warnings"), h("ul", {}, result.warnings.map((text) => h("li", {}, text)))),
    h("p", { class: "note" }, `Dated ${when(dating.at)} with the engine ${result.engine} and the references ${result.reference_bank.version}.`),
    open > 0 && h("p", {}, h("a", { href: context.link("report") }, `${plural(open, "point")} in this sample ${open === 1 ? "is" : "are"} still open`)),
  ];
}

const figures = (list) => h("dl", { class: "figures" }, list.map(([label, value]) => h("div", {}, h("dt", {}, label), h("dd", {}, value))));

/** The advice of the engine. A better year outside the search comes with a button that widens it. */
function nextStep(context, { result, outside }) {
  if (!result.next_step) return null;
  return h(
    "div",
    { class: "next-step" },
    h("h3", {}, "What to do next"),
    h("p", {}, result.next_step),
    outside?.probability >= 0.5 && wider(context, outside),
  );
}

const wider = (context, { year_from: from, year_to: to }) =>
  button(`Search from ${from} to ${to}`, () => {
    Object.assign(context.form, { year_from: from, year_to: to });
    start(context);
  }, { disabled: Boolean(context.running) });

const ringsToCheck = (context, checks) =>
  h(
    "section",
    { class: "box" },
    h("h3", {}, "Rings to check"),
    h("p", {}, "If the ring count is wrong, the error is most likely near these rings. Choose a line to open them on the strip."),
    h(
      "ul",
      { class: "links" },
      checks.map((item) =>
        h(
          "li",
          {},
          h("a", { href: context.link("rings", { series: item.series, from: item.from_ring, to: item.to_ring, why: item.why }) }, item.question),
          h("span", { class: "note" }, ` Probability of an error: ${percent(item.probability)}. Grown from ${item.years[0]} to ${item.years[1]}.`),
        ),
      ),
    ),
  );

export const relativeList = (matches) =>
  h("ul", { class: "relative" }, matches.map((match) => h("li", {}, match.text, h("span", { class: "note" }, ` Probability ${percent(match.text_probability)}`))));

const FACT = "They count as one witness."; // The end of a remark that asks for nothing.

/** What the program says about all timbers together. Only a remark that asks for something looks like a warning. */
export const remarks = (texts) =>
  ["attention", "info"].map((kind) => {
    const these = texts.filter((text) => text.endsWith(FACT) === (kind === "info"));
    return these.length > 0 && notice(kind, ...these.map((text) => h("p", {}, text)));
  });

/** The result of a joint dating: who supports the date, and the years between the timbers. */
const otherTimbers = ({ sentences, matches, warnings }) =>
  h(
    "section",
    { class: "box" },
    h("h3", {}, "Other timbers of the building"),
    h("p", {}, sentences.join(" ")),
    matches.length > 0 && relativeList(matches.slice(0, SHOWN_MATCHES)),
    matches.length > SHOWN_MATCHES && h("details", { class: "fold" }, h("summary", {}, `${matches.length - SHOWN_MATCHES} more`), relativeList(matches.slice(SHOWN_MATCHES))),
    remarks(warnings),
    h("p", {}, h("a", { href: "#/building" }, "See all timbers together")),
  );

function signals({ outer_ring_year: year, local_support: support }, chart) {
  const weak = support.some((block) => block.support < 0);
  return h(
    "section",
    { class: "charts" },
    h("h3", {}, "Your rings and the reference trees"),
    h(
      "p",
      { class: "note" },
      `The solid line shows the wide and narrow rings of this sample, with the last ring in ${year}. The dashed line shows what the reference trees predict for the same years. The closer both lines rise and fall together, the better the date.`,
      weak && " Striped stretches marked “weak” do not support this date.",
    ),
    chart.element,
  );
}

function chances(context, { result, outside }, chart) {
  const [first, last] = result.year_range ?? [];
  return h(
    "section",
    { class: "charts" },
    h("h3", {}, "How probable each year is"),
    chart.element,
    h("p", { class: "note" }, `The chance that the rings fit no year of the references is ${percent(result.undatable_probability)}.`, first < last && ` The years from ${first} to ${last} hold 95% of the probability.`),
    outside && outside.probability < 0.5 && h("p", {}, outside.text, " ", wider(context, outside)),
    result.alternatives.length > 0 && [
      h("h4", {}, "Other possible years"),
      h("ul", { class: "years" }, result.alternatives.map((item) => h("li", {}, h("strong", {}, String(item.year)), ` ${percent(item.probability)}`))),
    ],
  );
}

function evidence(rows) {
  const located = rows.some((row) => row.distance_km !== null);
  const columns = [["Reference site"], ["Wood"], located && ["Distance", "number"], ["r", "number"], ["t", "number"], ["Shared years", "number"], ["Years covered"]];
  return h(
    "section",
    {},
    h("h3", {}, "Evidence"),
    h(
      "p",
      { class: "note" },
      "The date rests on all reference sites together. These carried the most weight. r is the correlation between the site and the sample: 1 is a perfect match. t also counts the shared years: a higher value is stronger evidence.",
    ),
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
              h("th", { scope: "row" }, row.name, h("span", { class: "note" }, ` ${row.reference}${row.confirmed ? "" : ", no other site confirms its dates"}`)),
              h("td", { class: "wood" }, row.species_name),
              located && h("td", { class: "number" }, row.distance_km === null ? "not known" : `${row.distance_km} km`),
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
