// Step 5: two paths of one tree must show the same rings. The dating engine compares them.

import { Chart, badge, button, h, iconButton, live, notice, plural } from "./ui.js";

const measured = (store) => store.session.paths.filter((path) => path.boundaries.length > 1);

/** State and words for one comparison, from the most to the least urgent. */
const VERDICTS = [
  [(item) => item.status === "unmatched", "attention", "No match"],
  [(item) => item.status === "differ", "attention", "Counts differ"],
  [(item) => item.status === "agree" && item.open, "attention", "Ends differ"],
  [(item) => item.status === "unclear", "unsure", "Not certain"],
  [(item) => item.status === "agree", "done", "Same count"],
];

export const compareStep = {
  key: "compare",
  title: "Compare",

  state({ store }) {
    if (store.session.paths.length < 2) return ["none", "Needs two paths"];
    if (measured(store).length < 2) return ["open", "Not ready"];
    const { comparisons } = store.description;
    const found = VERDICTS.find(([fits]) => comparisons.some(fits));
    return found ? found.slice(1) : ["open", "Not ready"];
  },

  page(context) {
    const { store } = context;
    const pair = new Chart(300);
    const shifts = new Chart(190);
    context.pairIndex ??= 0;
    context.shift ??= null;
    context.closing.push(() => (pair.close(), shifts.close()));

    const current = () => store.description.comparisons[context.pairIndex] ?? store.description.comparisons[0];
    const shift = () => context.shift ?? current()?.offset ?? 0;
    const move = (value) => {
      context.shift = value;
      context.update();
    };

    const text = live(
      () => [store.description.comparisons, store.description.combined, measured(store).length, context.pairIndex],
      () => {
        const { comparisons, combined } = store.description;
        const item = current();
        if (!item) return nothing(context);
        return [
          comparisons.length > 1 &&
            h(
              "div",
              { class: "segments", role: "group", "aria-label": "Two paths" },
              comparisons.map((other, index) =>
                h(
                  "button",
                  {
                    type: "button",
                    "aria-pressed": String(other === item),
                    onclick: () => {
                      context.pairIndex = index;
                      move(null);
                    },
                  },
                  `${name(store, other.first)} and ${name(store, other.second)}`,
                ),
              ),
            ),
          h(
            "section",
            { class: "verdict" },
            badge(...VERDICTS.find(([fits]) => fits(item)).slice(1)),
            h("p", { class: "summary" }, item.text),
            places(context, item),
          ),
          h("p", {}, countText(context, combined, comparisons)),
          notCompared(combined),
        ];
      },
    );

    const controls = live(
      () => [context.shift, current()],
      () => {
        const item = current();
        if (!item?.shifts.length) return [];
        const now = shift();
        const [first, last] = [item.shifts[0].offset, item.shifts.at(-1).offset];
        const at = item.shifts.find((row) => row.offset === now);
        const [a, b] = [name(store, item.first), name(store, item.second)];
        const end =
          now === 0
            ? `Path ${b} ends at the same ring as path ${a}`
            : `Path ${b} ends ${plural(Math.abs(now), "ring")} ${now > 0 ? "later" : "earlier"} than path ${a}`;
        return h(
          "div",
          { class: "chart-tools" },
          h(
            "div",
            { class: "group", role: "group", "aria-label": `Shift path ${b}` },
            iconButton("minus", "One ring earlier", () => move(Math.max(first, now - 1)), { disabled: now <= first }),
            iconButton("plus", "One ring later", () => move(Math.min(last, now + 1)), { disabled: now >= last }),
            button("Back to the match", () => move(null), { kind: "plain", disabled: context.shift === null }),
          ),
          h("p", { "aria-live": "polite" }, h("strong", {}, `${end}. `), at && `r = ${at.correlation.toFixed(2)}, t = ${at.t.toFixed(1)}, ${plural(at.overlap, "shared ring")}.`),
        );
      },
    );

    const charts = h(
      "div",
      { class: "charts" },
      h("h3", {}, "Ring widths of both paths"),
      controls,
      pair.element,
      h("h3", {}, "How well each shift fits"),
      shifts.element,
      h(
        "p",
        { class: "note" },
        "r is the correlation of the year-to-year changes: 1 is a perfect match and 0 is no match. t also counts the shared rings. These values allow no missing or false ring. The sentence above does, so it can also match paths with a low r.",
      ),
    );

    context.onupdate = () => {
      const item = current();
      const usable = Boolean(item?.shifts.length);
      charts.hidden = !usable;
      text.update();
      controls.update();
      if (!usable) return;
      // The revision makes the address new after each saved change.
      const query = `first=${item.first}&second=${item.second}&shift=${shift()}&revision=${store.revision}`;
      pair.show(`/api/samples/${store.id}/chart/pair?${query}`);
      shifts.show(`/api/samples/${store.id}/chart/shifts?${query}&middle=${item.offset ?? 0}`);
    };

    return [
      h("h2", {}, "Compare the paths"),
      h("p", {}, "Paths of one tree show the same pattern of wide and narrow rings. Where the lines run apart, one path has a ring too many or too few."),
      text,
      charts,
    ];
  },
};

const name = (store, key) => store.description.combined.series.find((item) => item.key === key).name;

function nothing(context) {
  const { store } = context;
  const { paths } = store.session;
  const { combined } = store.description;
  const few = measured(store).length < 2;
  const bare = paths.length > 1 && paths.find((path) => path.boundaries.length < 2);
  const reason = "Two paths that show the same rings are the best check of a ring count.";
  const [text, step, title, query] = !few
    ? combined
      ? ["Two paths with at least 20 measured rings each are needed.", "rings", "Rings"]
      : ["Set the scale and mark the rings on both paths first.", "scale", "Scale"]
    : bare
      ? [`Mark the rings on path ${bare.name} first. ${reason}`, "rings", "Rings", { path: bare.id }]
      : [`Measure a second path on this sample. ${reason}`, "path", "Path"];
  return [
    notice("info", `${text} `, h("a", { href: context.link(step, query) }, `Go to ${title}`)),
    !few && combined && notCompared(combined),
  ];
}

/** Links to the rings that a person should look at, on both paths. */
function places(context, item) {
  const { store } = context;
  const link = (key, [from, to], why) =>
    h("li", {}, h("a", { href: context.link("rings", { series: key, from, to, why }) }, `Look at rings ${from} to ${to} of path ${name(store, key)}`));
  const list = item.differences.flatMap(({ longer, longer_rings: more, shorter, shorter_rings: fewer }) => [
    link(longer, more, `Path ${name(store, shorter)} has one ring less near here. Look for a mark that is not a ring edge.`),
    link(shorter, fewer, `Path ${name(store, longer)} has one ring more near here. Look for a ring without a mark, or an absent ring.`),
  ]);
  if (item.open && item.offset) {
    const [early, late] = item.offset < 0 ? [item.second, item.first] : [item.first, item.second];
    const why = `Path ${name(store, early)} ends ${plural(Math.abs(item.offset), "ring")} before path ${name(store, late)}. If both paths reach the same outer edge, one of them has a wrong count here.`;
    for (const key of [early, late]) {
      const { rings } = store.description.combined.series.find((series) => series.key === key);
      list.push(link(key, [Math.max(1, rings - 9), rings], why));
    }
  }
  return list.length > 0 && h("ul", { class: "links" }, list);
}

/** What the comparison means for the date. */
function countText({ link }, { ring_count: count, ring_count_note: note, series }, comparisons) {
  if (count === "verified") return "The ring count of this sample is confirmed on two paths.";
  const open = series.find((item) => item.used && !item.reviewed);
  if (open) {
    return [
      `The ring count of this sample is not confirmed yet, because the review of path ${open.name} is not finished. `,
      h("a", { href: link("rings", { path: open.path }) }, `Go to the rings of path ${open.name}`),
    ];
  }
  if (note) return `The ring count of this sample is not confirmed. ${note}`;
  if (comparisons.every((item) => item.status === "agree")) return "The ring count is not confirmed for the last rings, because only one path reaches them.";
  return "The ring count of this sample is not confirmed yet.";
}

/** Paths that the program could not compare. */
const notCompared = (combined) =>
  combined.series
    .filter((item) => ["gap", "short", "flat"].includes(item.role))
    .map((item) => h("p", { class: "note" }, `Path ${item.name}: ${item.note}.`));
