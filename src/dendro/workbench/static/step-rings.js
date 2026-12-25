// Step 3: find the ring edges and correct them on the straightened strip.

import { endsInDoubt, errorsInWords, isReviewed, lastRings, needsNewSearch, removeAllMarks, ringRange, seriesOf } from "./model.js";
import { badge, button, check, choices, complain, h, iconButton, live, millimeters, notice, numberField, percent, plural } from "./ui.js";

/** Where a mark belongs. The panel says it once, at the place where the user decides about marks. */
const whereRingsEnd = () =>
  h(
    "p",
    { class: "note" },
    "Look from left to right. A ring ends where dark wood suddenly turns light. In oak, ash and chestnut, it ends where a row of large pores begins. A dark line that fades on both sides is not a ring edge. If rings run at a slant, judge each mark on the thin line in the middle.",
  );

export const ringsStep = {
  key: "rings",
  title: "Rings",
  arrange: ({ bench }) =>
    bench.arrange({ strip: true, edit: true, hint: "Drag a mark to move it. Double-click on a ring edge to add one." }),
  leave: ({ bench }) => {
    bench.band = null;
    bench.setTool(null);
  },

  /** Open the strip at the rings that another page asked for. */
  open({ bench, store }, query) {
    const key = query.get("series");
    if (!key) return;
    const path = store.session.paths.find((item) => key === item.id || key.startsWith(`${item.id}-`));
    const series = path && seriesOf(path, bench.mm ?? 1).find((item) => item.key === key);
    const [from, to] = [Number(query.get("from")), Number(query.get("to"))];
    const range = series && ringRange(series, from, to);
    if (!range) return;
    bench.band = { ...range, path: path.id, text: from === to ? `Ring ${from}` : `Rings ${from} to ${to}`, why: query.get("why") };
    bench.pickPath(path.id);
    // The strip has its size after the next layout.
    requestAnimationFrame(() => requestAnimationFrame(() => bench.showRange(range.start, range.end)));
  },

  state({ store }) {
    const { paths } = store.session;
    const measured = paths.filter((path) => path.boundaries.length > 1);
    if (!measured.length) return ["open", "Not measured"];
    const places = measured.reduce((sum, path) => sum + store.placesOf(path).length, 0);
    if (places) return ["attention", `${places} to check`];
    if (!measured.every(isReviewed)) return ["attention", "Review not finished"];
    const bare = paths.filter((path) => !measured.includes(path));
    if (bare.length) return ["open", bare.length === 1 ? `Path ${bare[0].name} not measured` : `${bare.length} paths not measured`];
    return ["done", "Reviewed"];
  },

  panel(context) {
    const { store, bench } = context;
    const path = () => bench.path;
    return [
      h("h2", {}, "Mark the rings"),
      pathPicker(context),
      live(() => [Boolean(path()), bench.mm], () => missing(context)),
      live(() => [bench.band?.text, bench.band?.path === bench.pathId], () => asked(context)),
      live(
        () => path() && bench.mm && [path().id, path().boundaries.length > 0, path().detection, isReviewed(path()), endsInDoubt(path()), needsNewSearch(path()), context.searching],
        () => (path() && bench.mm ? finding(context) : []),
      ),
      live(
        () => path() && [path().id, bench.places, bench.selection, path().boundaries.length > 1, needsNewSearch(path())],
        () => (path()?.boundaries.length > 1 ? checking(context) : []),
      ),
      live(
        () => path() && [bench.selection, chosen(bench), bench.mm],
        () => selected(context),
      ),
      live(
        () => path() && [path().id, path().reviewed, path().last_rings_checked, path().boundaries.length, path().gaps, bench.places.length, bench.walk],
        () => (path()?.boundaries.length > 1 ? review(context) : []),
      ),
    ];
  },
};

function chosen({ selection, path }) {
  if (selection?.type === "mark") return path.boundaries.slice(Math.max(0, selection.index - 1), selection.index + 1);
  if (selection?.type === "gap") return path.gaps[selection.index];
  return null;
}

/** Buttons to choose the path when a sample has more than one. */
export function pathPicker({ store, bench }) {
  return live(
    () => [bench.pathId, store.session.paths.map(({ id, name }) => [id, name])],
    () =>
      store.session.paths.length > 1 &&
      h(
        "div",
        { class: "segments", role: "group", "aria-label": "Path" },
        store.session.paths.map((path) =>
          h(
            "button",
            { type: "button", "aria-pressed": String(path.id === bench.pathId), onclick: () => bench.pickPath(path.id) },
            `Path ${path.name}`,
          ),
        ),
      ),
  );
}

function missing({ bench, link }) {
  if (!bench.path) return notice("info", "Draw a path across the rings first. ", h("a", { href: link("path") }, "Go to Path"));
  if (!bench.mm) return notice("info", "Set the scale first, so that the rings have widths. ", h("a", { href: link("scale") }, "Go to Scale"));
  return [];
}

function asked({ bench }) {
  const { band } = bench;
  if (!band || band.path !== bench.pathId) return [];
  return notice(
    "info",
    h("p", {}, h("strong", {}, `${band.text} of path ${bench.path.name}`)),
    band.why && h("p", {}, band.why),
    h("div", { class: "row" },
      button("Show these rings", () => bench.showRange(band.start, band.end)),
      button("Done", () => {
        bench.band = null;
        bench.refresh();
      }),
    ),
  );
}

function finding(context) {
  const { bench, store } = context;
  const { path } = bench;
  const usual = store.scan.detection;
  const settings = (context.settings ??= { ...usual, ...(path.detection && pick(path.detection)) });
  const has = path.boundaries.length > 0;
  const again = needsNewSearch(path);
  const { searching } = context;

  async function search() {
    context.searching = true;
    bench.tell();
    try {
      const count = await bench.findRings(settings);
      if (count) bench.stripView.reveal(bench.path.boundaries[0].position_px, { close: true });
    } catch (error) {
      complain(error);
    }
    context.searching = false;
    bench.tell();
    // The button that started the search is gone, so the keyboard goes on at the strip.
    if (path.id === bench.pathId) bench.focusStrip();
  }

  const sensitivity = h("input", {
    type: "range",
    id: "sensitivity",
    min: 0,
    max: 1,
    step: 0.05,
    value: settings.sensitivity,
    oninput: () => {
      settings.sensitivity = Number(sensitivity.value);
      level.textContent = levelText(settings.sensitivity, usual.sensitivity);
    },
  });
  const level = h("output", { for: "sensitivity" }, levelText(settings.sensitivity, usual.sensitivity));
  const controls = [
    h("div", { class: "field" }, h("label", { for: "sensitivity" }, "Sensitivity"), sensitivity, level),
    h(
      "div",
      { class: "pair" },
      numberField("Smallest ring", {
        value: settings.min_ring_width_mm,
        unit: "mm",
        low: 0.01,
        high: 50,
        onvalue: (value) => (settings.min_ring_width_mm = value),
      }),
      numberField("Widest ring", {
        value: settings.max_ring_width_mm,
        unit: "mm",
        low: 0.02,
        high: 100,
        onvalue: (value) => (settings.max_ring_width_mm = value),
      }),
    ),
    button(searching ? "Searching" : has ? "Find the rings again" : "Find the rings", search, {
      kind: has && !again ? "" : "primary",
      disabled: searching,
    }),
  ];
  const fold = h(
    "details",
    { class: "fold", open: again },
    h("summary", {}, "Find the rings again"),
    h("p", { class: "note" }, "This replaces every mark on this path. You can undo it."),
    controls,
  );
  if (has && again) return [notice("attention", "The ends of this path were swapped after the search. Find the rings again."), fold];
  const doubt = endsInDoubt(path);
  const open = !isReviewed(path);
  const expected = open && has && errorsInWords(path);
  return [
    has
      ? fold
      : [
          h("p", {}, "The program looks for the edge between one ring and the next. You then correct its result on the strip."),
          controls,
          !searching && [h("p", {}, "You can also mark the rings by hand. Double-click on the strip at each ring edge."), whereRingsEnd()],
        ],
    doubt &&
      notice(
        "attention",
        h("p", {}, "The rings look as if the pith side and the bark side are swapped. If you swap them, find the rings again."),
        h("p", {}, h("a", { href: context.link("path", { path: path.id }) }, `Check the ends of path ${path.name}`)),
      ),
    open && !again && (path.detection?.warnings ?? []).map((text) => notice("attention", text)),
    expected && (expected.advice ? manyErrors(context, expected, doubt) : h("p", {}, expected.text)),
  ];
}

function manyErrors(context, { text, advice, from }, doubt) {
  const { bench, store } = context;
  const { id, name } = bench.path;
  if (advice === "start" && !doubt) {
    return notice(
      "attention",
      h("p", {}, text),
      h("p", {}, `Most doubtful marks lie in the first ${millimeters(from * bench.mm)} of the path. If you see no clear rings there, let the path start after this part. A date can do without these rings.`),
      h("p", {}, h("a", { href: context.link("path", { path: id }) }, `Move the start of path ${name}`)),
    );
  }
  const finer = store.session.scale.dpi < 600 ? "A finer sanded surface and a scan with at least 600 DPI also help." : "A finer sanded surface also helps.";
  const clear = () => {
    bench.selection = null;
    store.changePath(id, `Removed all marks on path ${name}`, removeAllMarks);
    bench.focusStrip();
  };
  const start = doubt ? "Swapped ends can be the reason. If both ends are right, " : "";
  const help = {
    check: `${start ? `${start}check` : "Check"} each ring with special care, or mark the rings by hand.`,
    "by hand": `${start || "So many marks are doubtful that "}it is better to mark the rings by hand.`,
    start: `${start}look at the first marks with special care.`,
  }[advice];
  return notice(
    "attention",
    h("p", {}, text),
    h("p", {}, `${help} ${finer}`),
    advice === "by hand" && button("Remove all marks", clear, { symbol: "trash" }),
  );
}

const pick = ({ sensitivity, min_ring_width_mm, max_ring_width_mm }) => ({ sensitivity, min_ring_width_mm, max_ring_width_mm });

function levelText(value, usual) {
  if (value > usual) return "Higher than usual: finds fainter edges, with more false marks";
  if (value < usual) return "Lower than usual: finds only clear edges, and misses more rings";
  return "Usual: right for most sanded wood";
}

function checking({ bench }) {
  const { path, places, selection } = bench;
  const at = selection?.type === "mark" ? places.findIndex((place) => place.index === selection.index) : -1;
  if (!places.length) return badge("done", "No places left to check");
  const onward = selection?.type === "mark" ? "Go to the next place" : "Go to the first place";
  const go = (action) => () => {
    action();
    bench.focusStrip();
  };
  return h(
    "section",
    { class: "box" },
    h("h3", {}, at < 0 ? `${plural(places.length, "place")} to check` : `Place ${at + 1} of ${places.length} to check`),
    at < 0
      ? h("p", {}, "At these marks the program is not sure, an edge may be missing, or a ring has an unusual width.")
      : places[at].texts.map((text) => h("p", {}, text)),
    h(
      "div",
      { class: "row" },
      at >= 0 && button("Looks right", go(() => bench.accept()), { kind: "primary", symbol: "check", key: "Enter" }),
      button(at < 0 ? onward : "Skip", go(() => bench.next()), { kind: at < 0 && !needsNewSearch(path) ? "primary" : "", key: "N", repeat: true }),
      at >= 0 && button("Back", go(() => bench.next(-1)), { key: "Shift+N", repeat: true }),
    ),
    whereRingsEnd(),
  );
}

function selected(context) {
  const { bench } = context;
  const { selection, path } = bench;
  if (selection?.type === "gap" && path.gaps[selection.index]) return gapDetails(context);
  if (selection?.type !== "mark" || !path.boundaries[selection.index]) return [];
  const mark = path.boundaries[selection.index];
  const ring = bench.stripView.ringOfMark(selection.index);
  const origin = {
    manual: "Set by hand",
    imported: "From an earlier session",
    detected: mark.confidence === null ? "Found by the program" : `Found by the program, ${percent(mark.confidence)} sure`,
  }[mark.source];
  return h(
    "section",
    { class: "box" },
    h("h3", {}, ring ? `Outer edge of ring ${ring.number}` : "Start of the first ring"),
    h(
      "dl",
      { class: "facts" },
      ring && [h("dt", {}, "Width"), h("dd", {}, ring.kind === "missing" ? "none, because of the gap" : `${ring.width.toFixed(3)} mm`)],
      h("dt", {}, "Mark"),
      h("dd", {}, `${origin}${mark.checked && mark.source !== "manual" ? ", checked" : ""}`),
    ),
    check("I am not sure about this mark", mark.uncertain, (value) => bench.setUncertain(value)),
    selection.index > 0 && [
      h(
        "div",
        { class: "stepper" },
        h("span", {}, "Absent rings here"),
        iconButton("minus", "One absent ring less", () => bench.changeAbsent(-1), { disabled: !mark.absent }),
        h("output", {}, String(mark.absent)),
        iconButton("plus", "One absent ring more", () => bench.changeAbsent(1), { key: "A" }),
      ),
      h("p", { class: "note" }, "An absent ring grew elsewhere on the tree but not at this place. Another path or the dating can show that one is missing here."),
    ],
  );
}

function gapDetails({ bench, store }) {
  const { path, selection } = bench;
  const gap = path.gaps[selection.index];
  const { index } = selection;
  const mm = bench.mm ?? 1;
  const change = (action, edit) => store.changePath(path.id, `${action} on path ${path.name}`, (draft) => edit(draft.gaps[index], draft));
  const known = gap.rings !== null;
  return h(
    "section",
    { class: "box" },
    h("h3", {}, "Gap in the measurement"),
    h("p", {}, `This damaged zone is ${((gap.end_px - gap.start_px) * mm).toFixed(2)} mm wide. Its rings get no width. Drag its sides to change it.`),
    choices(
      "How many rings does it touch?",
      "gap-rings",
      [
        ["unknown", "I cannot tell", "The rings on its two sides become separate series."],
        ["known", "I know the number", "Count each ring that lies in it, also in part."],
      ],
      known ? "known" : "unknown",
      (key) => change("Changed a gap", (item) => void (item.rings = key === "known" ? 1 : null)),
    ),
    known &&
      numberField("Rings in the gap", {
        value: gap.rings,
        low: 1,
        high: 500,
        whole: true,
        note: "1 means that the gap lies inside one ring. 2 means that it hides one ring edge.",
        onvalue: (value) => change("Changed the rings of a gap", (item) => void (item.rings = value)),
      }),
    button("Delete the gap", () => bench.remove(), { symbol: "trash" }),
  );
}

/** The ring count is as good as this review. It ends with two answers, and the dating uses both. */
function review({ bench, store }) {
  const { path, places, walk } = bench;
  const { part, done, sawLast } = walk;
  const last = lastRings(path);
  const lastNames = last.rings === 1 ? "last ring" : `last ${last.rings} rings`;
  const answer = (name, what) => (checked) =>
    store.changePath(path.id, `${checked ? "Confirmed" : "Took back"} the check of ${what} of path ${path.name}`, (draft) => void (draft[name] = checked));
  return h(
    "section",
    { class: "box" },
    h("h3", {}, "Look at every ring"),
    h("p", {}, "The program can miss a ring without a sign. Go along the whole strip in parts, from the pith side to the bark side."),
    !places.length && whereRingsEnd(),
    h(
      "div",
      { class: "row" },
      button(!part ? "Show the first part" : part.last ? "Start again" : "Next part", () => bench.walkOn(), {
        id: "next-part",
        kind: places.length || path.reviewed || part?.last ? "" : "primary",
        key: "P",
      }),
      part && !part.first && button("Back", () => bench.walkOn(-1), { key: "Shift+P", repeat: true }),
    ),
    part && h("p", { class: "note", role: "status" }, bench.stripView.rangeText(part.start, part.end)),
    check(
      "I went along the whole strip and checked every ring",
      path.reviewed,
      answer("reviewed", "every ring"),
      path.reviewed ? null : !done ? "Go to the last part first." : places.length ? `${plural(places.length, "place")} still to check.` : null,
      !path.reviewed && !done,
    ),
    h("h3", {}, `The ${lastNames}`),
    h("p", {}, "A missed or false mark here moves the year of the last ring. The comparison with the references cannot show this error."),
    button(`Show the ${lastNames}`, () => bench.showLastRings(), { kind: path.reviewed && !path.last_rings_checked && !sawLast ? "primary" : "" }),
    check(
      `I have checked the ${lastNames}, one by one`,
      path.last_rings_checked,
      answer("last_rings_checked", "the last rings"),
      path.last_rings_checked || sawLast ? null : "Show them first.",
      !path.last_rings_checked && !sawLast,
    ),
  );
}
