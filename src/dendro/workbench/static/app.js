// Shows the page that belongs to the address.

import * as api from "./api.js";
import { BuildingPage } from "./building.js";
import { applyTheme } from "./frame.js";
import { ProjectPage } from "./project.js";
import { SamplePage } from "./sample.js";
import { button, h, replace } from "./ui.js";

const root = document.getElementById("app");
let page = null;
let turn = 0;

// The pages:
//   #/                      all samples
//   #/building              all timbers together
//   #/sample/<id>/<step>    one sample
async function route() {
  api.takeToken();
  const [path, query = ""] = location.hash.slice(1).split("?");
  const [, kind, id, step] = path.split("/");
  if (kind === "sample" && page instanceof SamplePage && page.store.id === id) {
    page.show(step, new URLSearchParams(query));
    return;
  }
  const mine = ++turn;
  try {
    await page?.close();
    page = null;
    let next;
    if (kind === "sample") {
      next = await SamplePage.open(root, id, await api.get("/api/project"));
      next.show(step, new URLSearchParams(query));
    } else if (kind === "building") next = await BuildingPage.open(root, await api.get("/api/project"));
    else next = await ProjectPage.open(root);
    if (mine === turn) page = next;
    else next.close();
  } catch (error) {
    if (mine === turn) showProblem(error);
  }
}

function showProblem(error) {
  if (!error.status && error.code !== "offline") console.error(error);
  replace(
    root,
    h(
      "main",
      { class: "opening" },
      h("h1", {}, error.code === "token" ? "Open the workbench again" : "This page cannot be shown"),
      h("p", {}, error.message),
      error.code === "token" && h("p", {}, "The terminal in which the workbench runs shows the right address."),
      h("div", { class: "row" }, button("Try again", route, { kind: "primary" }), error.code !== "token" && h("a", { class: "button", href: "#/" }, "All samples")),
    ),
  );
}

// A file that is dropped beside the target must not replace the page.
for (const name of ["dragover", "drop"]) addEventListener(name, (event) => event.preventDefault());
addEventListener("hashchange", route);
applyTheme();
route();
