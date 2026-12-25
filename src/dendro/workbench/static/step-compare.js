// Step 5: two paths of one tree must show the same rings.

import { Chart, badge, button, h, iconButton, live, notice, plural } from "./ui.js";

const measured = (store) => store.session.paths.filter((path) => path.boundaries.length > 1);

export const compareStep = {
  key: "compare",
  title: "Compare",

  state({ store }) {
    if (measured(store).length < 2) return ["none", "Needs two paths"];
    const { comparisons } = store.description;
    if (!comparisons.length) return ["open", "Not ready"];
    return comparisons.every((item) => item.agrees) ? ["done", "Same count"] : ["attention", "Counts differ"];
  },

  page(context) {
    const { store } = context;
    const pair = new Chart(300);
    const shifts = new Chart(190);
    context.pairIndex ??= 0;
    context.shift ??= null;
    context.closing.push(() => (pair.close(), shifts.close()));

    const current = () => store.description.comparisons[context.pairIndex] ?? store.description.comparisons[0];
    const shift = () => context.shift ?? current()?.best_offset ?? 0;
    const name = (id) => store.path(id)?.name ?? id;
    const move = (value) => {
      context.shift = value;
      context.update();
    };

    const text = live(
      () => [store.description.comparisons, measured(store).length, context.pairIndex],
      () => {
        const item = current();
        if (!item) {
          return notice(
            "info",
            measured(store).length < 2
              ? "Measure a second path on this sample. Two paths that show the same rings are the best check of a ring count. "
              : "Set the scale and mark the rings on both paths first. ",
            h("a", { href: context.link(measured(store).length < 2 ? "path" : "rings") }, measured(store).length < 2 ? "Go to Path" : "Go to Rings"),
          );
        }
        return [
          store.description.comparisons.length > 1 &&
            h(
              "div",
              { class: "segments", role: "group", "aria-label": "Two paths" },
              store.description.comparisons.map((other, index) =>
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
                  `${name(other.a)} and ${name(other.b)}`,
                ),
              ),
            ),
          h(
            "section",
            { class: "verdict" },
            item.agrees ? badge("done", "Same ring count") : badge("attention", item.correlation === null ? "Not enough rings" : "Look again"),
            h("p", { class: "summary" }, item.text),
            item.steps.length > 0 &&
              h(
                "ul",
                { class: "links" },
                item.steps.flatMap((step) =>
                  [item.a, item.b].map((id, index) => {
                    const [from, to] = index ? step.rings_b : step.rings_a;
                    const series = store.description.paths[id].series.at(-1);
                    const more = step.more_on === "b" ? item.b : item.a;
                    const why = id === more
                      ? `The other path has ${plural(step.count, "ring")} less near here. Look for a false mark.`
                      : `The other path has ${plural(step.count, "ring")} more near here. Look for a missed ring or an absent one.`;
                    return h("li", {}, h("a", { href: context.link("rings", { series: series.key, from, to, why }) }, `Look at rings ${from} to ${to} of path ${name(id)}`));
                  }),
                ),
              ),
          ),
        ];
      },
    );

    const controls = live(
      () => [context.shift, current()],
      () => {
        const item = current();
        if (!item?.offsets.length) return [];
        const now = shift();
        const [first, last] = [item.offsets[0].offset, item.offsets.at(-1).offset];
        const at = item.offsets.find((offset) => offset.offset === now);
        const end =
          now === 0
            ? `Path ${name(item.b)} ends at the same ring as path ${name(item.a)}`
            : `Path ${name(item.b)} ends ${plural(Math.abs(now), "ring")} ${now > 0 ? "later" : "earlier"} than path ${name(item.a)}`;
        return h(
          "div",
          { class: "chart-tools" },
          h(
            "div",
            { class: "group", role: "group", "aria-label": `Shift path ${name(item.b)}` },
            iconButton("minus", "One ring earlier", () => move(Math.max(first, now - 1)), { disabled: now <= first }),
            iconButton("plus", "One ring later", () => move(Math.min(last, now + 1)), { disabled: now >= last }),
            button("Best fit", () => move(null), { kind: "plain", disabled: context.shift === null }),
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
        "r is the correlation of the year-to-year changes: 1 is a perfect match and 0 is no match. t also counts the shared rings. Two paths of one tree usually give a t far above 3.5.",
      ),
    );

    context.onupdate = () => {
      const item = current();
      const usable = Boolean(item?.offsets.length);
      charts.hidden = !usable;
      text.update();
      controls.update();
      if (!usable) return;
      // The revision makes the address new after each saved change.
      const query = `a=${item.a}&b=${item.b}&shift=${shift()}&revision=${store.revision}`;
      pair.show(`/api/samples/${store.id}/chart/pair?${query}`);
      shifts.show(`/api/samples/${store.id}/chart/shifts?${query}`);
    };

    return [
      h("h2", {}, "Compare the paths"),
      h("p", {}, "Paths of one tree show the same pattern of wide and narrow rings. Where the lines run apart, one path has a ring too many or too few."),
      text,
      charts,
    ];
  },
};
