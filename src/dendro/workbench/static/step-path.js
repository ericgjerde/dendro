// Step 2: the line along which the rings are measured.

import * as model from "./model.js";
import { badge, button, check, field, h, iconButton, live, millimeters, notice, plural, toast } from "./ui.js";

export const pathStep = {
  key: "path",
  title: "Path",
  arrange: ({ bench }) =>
    bench.arrange({ strip: true, points: true, hint: "The path laid out straight. Its rings should stand upright here." }),
  leave({ bench }) {
    // Two points already make a path. Nobody should lose them because they went on without "Finish the path".
    if (bench.scanView.tool === "draw" && bench.scanView.draft.length > 1) bench.finishPath();
    bench.setScanTool(null);
  },

  state({ store }) {
    const { paths } = store.session;
    if (!paths.length) return ["open", "Not drawn"];
    if (paths.some((path) => !path.direction_confirmed)) return ["attention", "Check the ends"];
    return ["done", plural(paths.length, "path")];
  },

  panel(context) {
    const { store, bench } = context;
    const paths = () => store.session.paths;
    return [
      h("h2", {}, "Draw the measuring path"),
      h(
        "p",
        {},
        "Rings are measured along a line from the center of the tree, called the pith, to the bark. Let it cross the rings at a right angle. It must not cross the center.",
      ),
      live(
        () => [bench.scanView.tool, bench.scanView.draft.length, paths().length],
        () => (bench.scanView.tool === "draw" ? drawing(context) : start(context)),
      ),
      live(
        () => [bench.pathId, bench.mm, paths().map(({ id, name, points, boundaries }) => [id, name, points, boundaries.length])],
        () => list(context),
      ),
      live(
        () => {
          const { path } = bench;
          return path && [path.id, path.name, path.direction_confirmed, model.endsInDoubt(path), path.points, bench.pointIndex];
        },
        () => (bench.path ? details(context) : []),
      ),
    ];
  },
};

function start({ store, bench }) {
  const { paths } = store.session;
  const draw = (text, kind) => button(text, () => bench.setScanTool("draw"), { kind, symbol: "plus" });
  if (!paths.length) return [draw("Draw a path", "primary")];
  return [
    paths.length === 1 &&
      h(
        "p",
        {},
        "Draw a second path on another part of the sample, for example on the other side of the center. When both paths give the same number of rings, the count is much safer.",
      ),
    draw("Draw another path", ""),
  ];
}

function drawing({ bench }) {
  const count = bench.scanView.draft.length;
  const drop = () => {
    bench.scanView.dropLastPoint();
    // Enter, Escape and Backspace belong to the drawing again.
    bench.scanView.surface.marks.focus({ preventScroll: true });
  };
  return [
    notice(
      "info",
      [
        "Click on the scan where the path starts, on the side of the pith.",
        "Click where the path ends, on the bark side. If the path must bend around damaged wood, click on the way too.",
      ][count] ?? "Is the last point on the bark side? Then finish the path. To go on, click again.",
    ),
    h(
      "div",
      { class: "row" },
      button("Finish the path", () => bench.finishPath(), { kind: "primary", disabled: count < 2, key: "Enter" }),
      count > 0 && button("Remove the last point", drop, { repeat: true }),
      button("Cancel", () => bench.setScanTool(null), { key: "Escape" }),
    ),
  ];
}

function list({ store, bench }) {
  const { paths } = store.session;
  if (!paths.length) return [];
  return h(
    "section",
    { class: "box" },
    h("h3", {}, "Paths of this sample"),
    h(
      "ul",
      { class: "pick-list" },
      paths.map((path) => {
        const length = model.pathLength(path.points);
        const size = bench.mm ? millimeters(length * bench.mm, 1) : `${Math.round(length)} pixels`;
        const rings = path.boundaries.length > 1 ? plural(path.boundaries.length, "ring mark") : "no rings yet";
        return h(
          "li",
          {},
          h(
            "button",
            { type: "button", "aria-pressed": String(path.id === bench.pathId), onclick: () => bench.pickPath(path.id) },
            h("strong", {}, `Path ${path.name}`),
            h("span", {}, `${size} long, ${rings}`),
          ),
        );
      }),
    ),
  );
}

function details({ store, bench }) {
  const { path } = bench;
  const name = h("input", {
    type: "text",
    value: path.name,
    maxlength: 40,
    onchange: () => {
      const text = name.value.trim();
      const taken = store.session.paths.some((other) => other.id !== path.id && other.name === text);
      if (!text || taken) {
        name.value = path.name;
        return;
      }
      store.changePath(path.id, `Renamed path ${path.name} to ${text}`, (draft) => void (draft.name = text));
    },
  });
  return h(
    "section",
    { class: "box" },
    h("h3", {}, `Path ${path.name}`),
    check(
      "The ends are labeled correctly",
      path.direction_confirmed,
      (checked) =>
        store.changePath(path.id, checked ? `Confirmed the ends of path ${path.name}` : `Took back the check of path ${path.name}`, (draft) => {
          draft.direction_confirmed = checked;
        }),
      "“Pith side” must be nearer to the center of the tree. A path in the wrong direction cannot be dated.",
    ),
    !path.direction_confirmed &&
      (model.endsInDoubt(path)
        ? notice("attention", "The rings look as if the ends are swapped. Look at both ends on the scan.")
        : badge("attention", "Look at both ends on the scan")),
    h(
      "div",
      { class: "row" },
      button(
        "Swap the ends",
        () => {
          store.changePath(path.id, `Swapped the ends of path ${path.name}`, (draft) => {
            model.reversePath(draft);
            draft.direction_confirmed = false;
          });
          if (path.boundaries.some((mark) => mark.source === "detected" && !mark.checked)) {
            toast("The program found the marks with the ends the other way round. Find the rings again.");
          }
        },
        { symbol: "swap" },
      ),
      button("Delete the path", () => bench.removePath(path.id), { symbol: "trash" }),
    ),
    field("Name", name),
    h(
      "details",
      { class: "fold", open: bench.pointIndex >= 0 },
      h("summary", {}, `Points (${path.points.length})`),
      h("p", { class: "note" }, "Drag a square on the scan to move a point. Drag a small plus sign to add one."),
      h(
        "ul",
        { class: "pick-list" },
        path.points.map(([x, y], index) => {
          const end = index === 0 ? "pith side" : index === path.points.length - 1 ? "bark side" : "bend";
          return h(
            "li",
            { class: "with-action" },
            h(
              "button",
              {
                type: "button",
                "aria-pressed": String(index === bench.pointIndex),
                onclick: () => {
                  bench.selectPoint(index);
                  bench.scanView.reveal(x, y);
                  bench.scanView.surface.marks.focus({ preventScroll: true });
                },
              },
              h("strong", {}, `Point ${index + 1}`),
              h("span", {}, end),
            ),
            path.points.length > 2 && iconButton("trash", `Delete point ${index + 1}`, () => bench.removePoint(index)),
          );
        }),
      ),
    ),
  );
}
