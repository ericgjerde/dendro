// The bar at the top of every page, the theme, and dialogs that every page can open.

import { forgetThemeColors } from "./surface.js";
import { dialog, h, iconButton } from "./ui.js";

const THEME = "dendro-theme";

export function applyTheme() {
  const chosen = localStorage.getItem(THEME);
  if (chosen) document.documentElement.dataset.theme = chosen;
  else delete document.documentElement.dataset.theme;
  forgetThemeColors();
  dispatchEvent(new Event("resize"));
  dispatchEvent(new Event("themechange"));
}

const isDark = () =>
  (document.documentElement.dataset.theme ?? (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light")) === "dark";

function switchTheme() {
  localStorage.setItem(THEME, isDark() ? "light" : "dark");
  applyTheme();
}

matchMedia("(prefers-color-scheme: dark)").addEventListener("change", applyTheme);

/** The bar with the project name, the title of the page and its tools. */
export function topBar(project, { title = [], tools = [] } = {}) {
  const name = title.length > 0 && (title[0].querySelector("h1") ?? title[0]).textContent; // A sample has a button beside its name.
  document.title = name ? `${name}, ${project.name}` : `${project.name}, Dendro workbench`;
  return h(
    "header",
    { class: "top" },
    h("a", { class: "brand", href: "#/", title: "All samples of this project" }, h("img", { src: "/static/icon.svg", alt: "", width: 28, height: 28 }), h("span", {}, project.name)),
    title.length > 0 && h("div", { class: "page-title" }, title),
    h("div", { class: "top-tools" }, tools, iconButton("sun", "Light or dark", switchTheme), iconButton("help", "Help", showHelp, { key: "?" })),
  );
}

const KEYS = [
  [
    "On the strip",
    [
      ["Left, Right", "Go to the previous or the next mark"],
      ["Shift + Left, Right", "Move the mark by one pixel. With Option or Alt: by ten"],
      ["N, Shift + N", "Go to the next or the previous place to check"],
      ["Enter", "This mark looks right, go to the next place"],
      ["P, Shift + P", "Go along the strip: show the next or the previous part"],
      ["B", "Add a mark at the chosen place, or in the middle of the ring"],
      ["Delete", "Delete the mark or the gap"],
      ["U", "I am not sure about this mark"],
      ["A, Shift + A", "One absent ring more or less"],
      ["G", "Mark a gap"],
      ["S", "Sapwood starts at this mark"],
      ["Home, End", "Go to the first or the last mark"],
    ],
  ],
  [
    "On the scan",
    [
      ["Arrow keys", "Move the view, or the crosshair while you draw"],
      ["Space, Enter", "While you draw: place a point, finish the path"],
      ["Backspace", "While you draw: remove the last point"],
      ["Shift + arrow keys", "Move the chosen point by one pixel. With Option or Alt: by ten"],
    ],
  ],
  [
    "Everywhere",
    [
      ["+, -, 0", "Zoom in, zoom out, show everything"],
      ["Escape", "Stop a tool or clear the choice"],
      ["Ctrl or Cmd + Z", "Undo. With Shift: do it again"],
      ["Mouse wheel", "Zoom at the pointer. On the strip, sideways or with Shift: move along"],
    ],
  ],
];

const WORDS = [
  ["Ring", "The wood that a tree adds in one year. Light earlywood grows in spring, dark latewood in summer."],
  ["Ring edge", "The place where a ring ends. Dark wood suddenly turns light there. In oak, ash and chestnut, a row of large pores begins there."],
  ["Pith", "The center of the tree."],
  ["Radius", "A line from the pith to the bark. One measuring path follows one radius."],
  ["Absent ring", "A ring that did not grow at one place of the trunk, although it grew elsewhere. It counts as a year with width 0."],
  ["Gap", "A crack or damaged zone where rings cannot be measured."],
  ["Sapwood", "The living outer wood of a tree. Inside it is the heartwood."],
  ["Bark edge", "The surface directly under the bark. It proves that the last ring is there."],
  ["Waney edge", "The rounded outer surface of a timber without bark."],
  ["Cross-dating", "Finding the years of a sample by comparing its ring pattern with dated trees."],
  ["Reference site", "A place with many trees whose years are known. The program compares your rings with all sites together."],
  ["r and t", "Two numbers for the quality of a match. r is the correlation, from -1 to 1. t also counts the shared rings."],
  ["Dots above the rings", "One dot marks every 10th ring, two dots every 50th and three dots every 100th."],
  ["Line below the rings", "The brightness of the wood along the path. It falls in dark wood and jumps up at a ring edge."],
];

export function showHelp() {
  dialog(
    "Help",
    [
      h("p", {}, "Every change is saved at once. The program keeps earlier versions of each sample and never changes a scan."),
      h("h3", {}, "Keyboard"),
      h("p", { class: "note" }, "Click on the strip or the scan first. All tools also have buttons."),
      h(
        "div",
        { class: "key-lists" },
        KEYS.map(([title, rows]) =>
          h("section", {}, h("h4", {}, title), h("dl", { class: "keys" }, rows.map(([key, text]) => [h("dt", {}, key), h("dd", {}, text)]))),
        ),
      ),
      h("h3", {}, "Words"),
      h("dl", { class: "words" }, WORDS.map(([word, text]) => [h("dt", {}, word), h("dd", {}, text)])),
    ],
    [["Close", null, "primary"]],
    { wide: true },
  );
}

document.addEventListener("keydown", (event) => {
  if (event.key !== "?" || event.target.closest("input, textarea, select, dialog")) return;
  event.preventDefault();
  showHelp();
});
