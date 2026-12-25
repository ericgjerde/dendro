// Step 7: a report to print, and files for other programs.

import * as api from "./api.js";
import { STEP_TITLES } from "./step-names.js";
import { badge, button, complain, h, icon, live, plural } from "./ui.js";

const FILES = [
  ["csv", "Ring widths as a table", "A CSV file for each path, for a spreadsheet, and one for the average of all paths that fit together."],
  ["tucson", "Ring widths as Tucson file", "An .rwl file for dendrochronology programs such as COFECHA and CDendro."],
  ["session", "All measurements", "The session file with paths, marks and settings. It opens in this program again."],
];

export const reportStep = {
  key: "report",
  title: "Report",

  state({ store }) {
    const count = store.description.open_points.length;
    return count ? ["none", plural(count, "open point")] : ["none", "Ready"];
  },

  page(context) {
    const { store } = context;
    const files = (context.files ??= {});
    const points = live(
      () => store.description.open_points,
      () => {
        const list = store.description.open_points;
        if (!list.length) return badge("done", "Nothing is open");
        return [
          h("p", {}, "The report lists these points, because each of them can change the result."),
          h(
            "ul",
            { class: "points" },
            list.map((point) => h("li", {}, icon("alert"), h("span", {}, point.text, " ", h("a", { href: context.link(point.step, point.path ? { path: point.path } : null) }, `Go to ${STEP_TITLES[point.step]}`)))),
          ),
        ];
      },
    );
    const rows = live(
      () => files,
      () => [
        h(
          "section",
          { class: "make" },
          h("h3", {}, "Report"),
          h("p", {}, "One file with the scan, the path, the ring widths, the date and its evidence. It opens in every browser without the internet, and you can print it."),
          button("Create the report", () => create(context, "report"), { kind: "primary" }),
          made(files.report),
        ),
        h("h3", {}, "Files for other programs"),
        FILES.map(([kind, title, text]) =>
          h("section", { class: "make" }, h("h4", {}, title), h("p", {}, text), button("Create the file", () => create(context, kind), { "aria-label": `Create the file: ${title}` }), made(files[kind])),
        ),
        h("p", { class: "note" }, "The files have calendar years only when the date is certain and no ring count is in doubt. Otherwise they have ring numbers. Every file is also stored in the project folder."),
      ],
    );
    context.onupdate = () => {
      points.update();
      rows.update();
    };
    return [h("h2", {}, "Report and files"), h("section", {}, h("h3", {}, "Open points"), points), rows];
  },
};

const made = (files) =>
  files &&
  h(
    "ul",
    { class: "files" },
    files.map((item) =>
      h(
        "li",
        {},
        h("span", { class: "path" }, item.file),
        item.view && h("a", { href: item.view, target: "_blank", rel: "noopener" }, icon("open_page"), "Open"),
        h("a", { href: item.download, download: "" }, icon("download"), "Download"),
      ),
    ),
  );

async function create(context, kind) {
  const { store, files } = context;
  try {
    await store.settle();
    files[kind] = (await api.post(`/api/samples/${store.id}/export`, { kind })).files;
  } catch (error) {
    complain(error);
  }
  context.update();
}
