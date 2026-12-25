// Step 4: what lies at the outer end. This decides what a date can say.

import { MIN_PATH_LENGTH, MIN_SPACING, pathLength } from "./model.js";
import { pathPicker } from "./step-rings.js";
import { button, check, choices, h, live, millimeters, notice, numberField } from "./ui.js";

const EDGES = {
  bark: "Bark edge",
  waney: "Waney edge",
  none: "Outer wood missing",
};

export const edgeStep = {
  key: "edge",
  title: "Outer edge",
  arrange: ({ bench }) => {
    bench.arrange({ strip: true, barkSide: true, hint: "The bark side of the path" });
    // The strip gets its size in the next frame.
    requestAnimationFrame(() => requestAnimationFrame(() => bench.showBarkSide()));
  },
  leave: ({ bench }) => bench.setTool(null),

  state({ store }) {
    const paths = store.session.paths.filter((path) => path.boundaries.length > 1);
    if (!paths.length || paths.some((path) => path.edge.outer_edge === "unknown")) return ["open", "Not recorded"];
    if (store.description.open_points.some((point) => point.step === "edge")) return ["attention", "Check the last ring"];
    const kinds = new Set(paths.map((path) => path.edge.outer_edge));
    return ["done", kinds.size === 1 ? EDGES[[...kinds][0]] : "Recorded"];
  },

  panel(context) {
    const { store, bench } = context;
    const path = () => bench.path;
    const change = (action, values) =>
      store.changePath(path().id, `${action} of path ${path().name}`, (draft) => void Object.assign(draft.edge, values));
    return [
      h("h2", {}, "Record the outer edge"),
      h("p", {}, "The outer edge decides what a date means. Only a sample that still has the last ring under the bark can give the year of cutting."),
      pathPicker(context),
      live(() => [Boolean(path()), path()?.boundaries.length > 1], () =>
        path()?.boundaries.length > 1 ? [] : notice("info", "Mark the rings first. ", h("a", { href: context.link("rings") }, "Go to Rings")),
      ),
      live(() => path() && [path().id, path().name, restAfterLastMark(context)], () => lastRing(context)),
      live(() => path() && [path().id, path().edge, path().boundaries.length > 1], () => (path()?.boundaries.length > 1 ? questions(context, change) : [])),
      live(() => path() && [path().id, path().sapwood_px, bench.tool, bench.mm], () => (path()?.boundaries.length > 1 ? sapwood(context) : [])),
    ];
  },

  // What the answers mean for a date stays in view while the answers change.
  action: (context) =>
    live(
      () => [oneOfSeveral(context), context.store.description.paths[context.bench.pathId]?.series.at(-1)?.meaning],
      () => meaning(context),
      "live statement",
    ),
};

function questions({ bench }, change) {
  const { edge } = bench.path;
  const beyond = edge.unmeasured_outer_rings;
  return [
    choices(
      "What is at the outer end of this path?",
      "outer-edge",
      [
        ["bark", "Bark edge", "Bark is there, or you are sure that the last ring lies directly under it."],
        ["waney", "Waney edge", "The rounded outer surface of the tree is there, but the bark is gone."],
        ["none", "Outer wood is missing", "The wood was sawn, hewn or worn, so rings are lost."],
        ["unknown", "I do not know"],
      ],
      edge.outer_edge,
      (key) => change("Recorded the outer edge", { outer_edge: key }),
    ),
    (edge.outer_edge === "bark" || edge.outer_edge === "waney") &&
      choices(
        "Is the last ring complete?",
        "last-ring",
        [
          ["yes", "Yes", "It ends with a dark band of latewood. The tree was cut in the cold months."],
          ["no", "No", "It has only light wood. The tree was cut while it was growing."],
          ["unknown", "I cannot tell"],
        ],
        edge.last_ring_complete,
        (key) => change("Recorded the last ring", { last_ring_complete: key }),
      ),
    h(
      "details",
      { class: "fold", open: beyond !== 0 },
      h("summary", {}, "Rings outside the last mark"),
      h("p", { class: "note" }, "Count rings that you can see but not measure, for example in crushed wood. They move the date later."),
      beyond !== null &&
        numberField("Counted rings", {
          value: beyond,
          low: 0,
          high: 1000,
          whole: true,
          onvalue: (value) => change("Counted the unmeasured outer rings", { unmeasured_outer_rings: value }),
        }),
      check("There are more, but I cannot count them", beyond === null, (checked) =>
        change("Recorded the unmeasured outer rings", { unmeasured_outer_rings: checked ? null : 0 }),
      ),
    ),
    choices(
      "Is the pith on this path?",
      "pith",
      [
        ["yes", "Yes", "The path starts at the center of the tree."],
        ["no", "No", "The center is outside this piece of wood."],
        ["unknown", "I do not know"],
      ],
      edge.pith,
      (key) => change("Recorded the pith", { pith: key }),
    ),
  ];
}

/** How far the path goes on after its last mark, in mm, when a ring can lie there. Otherwise null. */
function restAfterLastMark({ store, bench }) {
  const { path } = bench;
  const open = store.description.open_points.some((point) => point.path === path.id && point.last_ring);
  // Right after a change, the description still belongs to the marks before it.
  if (!open || !path.boundaries.length) return null;
  const rest = pathLength(path.points) - path.boundaries.at(-1).position_px;
  return rest > MIN_SPACING ? rest * bench.mm : null;
}

/** The program does not know whether wood or bark is there. A mark in the bark makes the date one year too late. */
function lastRing(context) {
  const { bench } = context;
  const rest = restAfterLastMark(context);
  if (rest === null) return [];
  return notice(
    "attention",
    h("p", {}, `Path ${bench.path.name} goes on for ${millimeters(rest)} after the last mark. Look at this piece on the strip.`),
    h("p", {}, "If you see wood there, the last ring is not counted yet, and the date will be one year too early. Double-click where the wood ends."),
    button("Add a mark at the end of the path", () => bench.addMark(pathLength(bench.path.points)), { symbol: "plus" }),
    h("p", {}, "If you see only bark or background there, all rings are counted."),
    bench.path.boundaries.at(-1).position_px >= MIN_PATH_LENGTH && button("End the path at the last mark", () => bench.endAtLastMark()),
  );
}

function sapwood({ bench }) {
  const { path } = bench;
  const placing = bench.tool === "sapwood";
  const marked = path.sapwood_px !== null;
  return h(
    "section",
    { class: "box" },
    h("h3", {}, "Sapwood"),
    h("p", {}, "Sapwood is the living outer wood of the tree. It is often lighter. Mark where it starts, if you can see it."),
    placing && notice("info", "Click on the strip where the sapwood starts."),
    h(
      "div",
      { class: "row" },
      placing
        ? button("Cancel", () => bench.setTool(null))
        : button(marked ? "Mark another place" : "Mark the start", () => bench.setTool("sapwood")),
      marked && !placing && button("Remove", () => bench.setSapwood(null), { symbol: "trash" }),
    ),
  );
}

/** The name of the path when the sample has others with rings. Another path can still give a cutting date. */
const oneOfSeveral = ({ store, bench }) => store.session.paths.filter((path) => path.boundaries.length > 1).length > 1 && bench.path?.name;

function meaning(context) {
  const { store, bench } = context;
  const series = store.description.paths[bench.pathId]?.series ?? [];
  const found = series.at(-1)?.meaning;
  if (!found) return [];
  const name = oneOfSeveral(context);
  return h(
    "section",
    { class: "meaning", "aria-live": "polite" },
    name && h("p", { class: "note" }, `Path ${name} alone:`),
    h("h3", {}, found.headline),
    h("p", {}, found.text),
    found.reasons.map((reason) => h("p", {}, reason)),
  );
}
