// The first page: the timbers of the project and the way to add scans.

import * as api from "./api.js";
import { topBar } from "./frame.js";
import { statusBadge } from "./step-date.js";
import { badge, button, bytes, complain, dialog, field, h, icon, iconButton, nameIn, notice, numberField, plural, replace, toast } from "./ui.js";

// Small pictures of the scans. They are kept while the page is open.
const pictures = new Map();

export class ProjectPage {
  static async open(root) {
    const page = new ProjectPage(root);
    await page.load();
    api
      .get("/api/references")
      .then((references) => {
        page.references = references;
        page.build();
      })
      .catch(complain);
    return page;
  }

  constructor(root) {
    this.root = root;
    this.uploads = [];
    this.enter = (event) => {
      if (event.dataTransfer?.types.includes("Files")) root.classList.add("dropping");
    };
    this.exit = (event) => {
      if (!event.relatedTarget) root.classList.remove("dropping");
    };
    this.drop = (event) => {
      root.classList.remove("dropping");
      this.addFiles([...(event.dataTransfer?.files ?? [])]);
    };
    document.addEventListener("dragenter", this.enter);
    document.addEventListener("dragleave", this.exit);
    document.addEventListener("drop", this.drop);
  }

  close() {
    document.removeEventListener("dragenter", this.enter);
    document.removeEventListener("dragleave", this.exit);
    document.removeEventListener("drop", this.drop);
    this.root.classList.remove("dropping");
    this.closed = true;
  }

  async load() {
    this.project = await api.get("/api/project");
    this.build();
  }

  build() {
    if (this.closed) return;
    const { project } = this;
    const used = new Set(project.samples.map((sample) => sample.scan_id));
    const free = project.scans.filter((scan) => !used.has(scan.id));
    const empty = !project.samples.length && !free.length && !project.unlisted.length;
    const measured = project.samples.filter((sample) => sample.rings > 0).length;
    replace(
      this.root,
      topBar(project, { tools: [button("Project settings", () => this.showSettings(), { kind: "plain" })] }),
      h(
        "main",
        { class: `project ${empty ? "first-run" : ""}` },
        project.notices.map((text) => notice("attention", text)),
        h(
          "div",
          { class: "project-head" },
          h("h1", {}, empty ? "Date the timbers of a building" : "Samples"),
          empty
            ? h("p", { class: "lead" }, "Add a flatbed scan of a sanded piece of wood. The program finds its rings, you check them, and it looks for the years in which they grew.")
            : h("p", {}, this.placeText()),
          measured > 1 && h("p", {}, h("a", { class: "button", href: "#/building" }, "Date all timbers together")),
        ),
        h("div", { class: "project-body" }, project.samples.length > 0 && h("ul", { class: "samples" }, project.samples.map((sample) => this.buildSample(sample))), this.buildAdd(free, empty)),
        this.buildFoot(),
      ),
    );
  }

  placeText() {
    const { place, years } = this.project;
    return `${place.name ? `${place.name}. ` : ""}The last rings can lie from ${years.from} to ${years.to}.`;
  }

  buildSample(sample) {
    if (sample.problem) return h("li", { class: "sample broken" }, notice("attention", h("strong", {}, sample.name), h("p", {}, sample.problem)));
    const { dating } = sample;
    const link = `#/sample/${sample.id}/${nextStep(sample)}`;
    return h(
      "li",
      { class: "sample" },
      h("a", { href: link, class: "sample-picture", tabIndex: -1, "aria-hidden": "true" }, this.picture(sample.scan_available && sample.scan_id)),
      h(
        "div",
        { class: "sample-text" },
        h("h2", {}, h("a", { href: link }, sample.name)),
        h("p", {}, sample.rings ? `${this.woodName(sample.wood)}${plural(sample.rings, "ring")} on ${sample.path_count === 1 ? "one path" : `${sample.path_count} paths`}` : "Not measured yet"),
        !sample.scan_available && h("p", { class: "note" }, `The scan ${sample.scan_name} is not in its place.`),
      ),
      h(
        "div",
        { class: "sample-date" },
        dating ? [statusBadge(dating.status, dating.label), dating.status !== "undated" && h("p", { class: "headline" }, dating.headline), dating.stale && badge("attention", "Rings changed since then")] : badge("open", "Not dated"),
        sample.open_points > 0 && h("p", { class: "note" }, `${plural(sample.open_points, "open point")}`),
      ),
    );
  }

  /** The name of a kind of wood. A type of wood has a long name, so only its first words are shown. */
  woodName(wood) {
    if (!wood) return "";
    const known = this.references?.wood.flatMap((group) => group.choices).find((item) => item.value === wood);
    return `${(known?.name ?? wood).split(/[:,]/)[0]}, `;
  }

  /** A small picture of a scan. Large scans take some seconds the first time. */
  picture(scanId) {
    const image = h("img", { alt: "", hidden: true });
    const place = h("span", { class: "picture-place" }, image);
    if (!scanId) return place;
    if (!pictures.has(scanId)) pictures.set(scanId, api.pictureAddress(`/api/scans/${scanId}/thumbnail`));
    pictures.get(scanId).then(
      (address) => {
        image.src = address;
        image.hidden = false;
      },
      () => pictures.delete(scanId), // The next visit tries again.
    );
    return place;
  }

  // -------------------------------------------------------------------------
  // Scans

  buildAdd(free, empty) {
    const file = h("input", {
      type: "file",
      multiple: true,
      accept: ".tif,.tiff,.png,.jpg,.jpeg,.bmp",
      id: "scan-files",
      class: "unseen",
      onchange: () => this.addFiles([...file.files]),
    });
    const location = h("input", { type: "text", autocomplete: "off", spellcheck: "false", placeholder: "/Users/…/scan.tif", onkeydown: (event) => event.key === "Enter" && link() });
    const link = () => this.addKnown(api.post("/api/scans/link", { path: location.value }));
    return h(
      "section",
      { class: "add", "aria-label": "Add scans" },
      h(
        "div",
        { class: "drop" },
        h("h2", {}, empty ? "Drop a scan here" : "Add a scan"),
        h("p", {}, empty ? "TIFF, PNG, JPEG and BMP files work. A TIFF file with 1,200 DPI or more is best." : "Drop files anywhere on this page, or choose them."),
        file,
        h("label", { class: `button ${empty ? "primary" : ""}`, for: "scan-files" }, icon("plus"), h("span", {}, "Choose files")),
        this.uploads.map((upload) => h("div", { class: "upload" }, h("span", {}, upload.name), upload.bar)),
        h("p", { class: "note" }, "A copy goes into the project folder."),
      ),
      h(
        "details",
        { class: "fold" },
        h("summary", {}, "Use a scan without a copy"),
        h("p", { class: "note" }, "For large files. The scan stays where it is, and the program only reads it."),
        field("Full location of the file", location),
        button("Use this scan", link),
      ),
      free.length > 0 && [h("h3", {}, "Scans without a sample"), h("ul", { class: "scans" }, free.map((scan) => this.buildScan(scan)))],
      this.project.unlisted.length > 0 && [
        h("h3", {}, "New images in the project folder"),
        h(
          "ul",
          { class: "scans" },
          this.project.unlisted.map((item) =>
            h("li", {}, h("span", {}, item.file_name, h("span", { class: "note" }, ` ${bytes(item.size)}`)), button("Use this scan", () => this.addKnown(api.post("/api/scans/unlisted", { path: item.path })))),
          ),
        ),
      ],
    );
  }

  buildScan(scan) {
    return h(
      "li",
      {},
      this.picture(scan.available && scan.id),
      h("span", {}, scan.file_name, h("span", { class: "note" }, ` ${scan.width} × ${scan.height}, ${scan.available ? bytes(scan.size) : "not in its place"}`)),
      button("Start a sample", () => this.startSample(scan)),
      iconButton("trash", `Take ${scan.file_name} out of the project`, () => this.removeScan(scan)),
    );
  }

  async removeScan(scan) {
    const sure = await dialog(
      `Take ${scan.file_name} out of the project?`,
      h("p", {}, scan.linked ? "The file stays where it is." : "The copy moves to the folder scans/removed, so nothing is lost."),
      [["Cancel", false], ["Take it out", true, "primary"]],
    );
    if (!sure) return;
    try {
      await api.post(`/api/scans/${scan.id}/remove`);
      await this.load();
    } catch (error) {
      complain(error);
    }
  }

  /** Upload files one after the other. One new scan starts its sample at once. */
  async addFiles(files) {
    if (!files.length) return;
    const added = [];
    const refused = [];
    this.uploads = files.map((file) => ({ file, name: file.name, bar: h("progress", { max: 1, value: 0, "aria-label": `Adding ${file.name}` }) }));
    this.build();
    for (const { file, bar } of this.uploads) {
      try {
        added.push(await api.upload(file, (share) => (bar.value = share)));
      } catch (error) {
        refused.push(error.message);
      }
    }
    this.uploads = [];
    await this.load().catch(complain);
    if (refused.length) toast(refused.join(" "), { seconds: 12 });
    if (added.length === 1) this.startSample(added[0]);
  }

  async addKnown(request) {
    try {
      const scan = await request;
      await this.load();
      this.startSample(scan);
    } catch (error) {
      complain(error);
    }
  }

  async startSample(scan) {
    const name = h("input", { type: "text", maxlength: 120, value: scan.file_name.replace(/\.[^.]+$/, "").replace(/[_-]+/g, " ") });
    const earlier = h("input", { type: "file", accept: ".json" });
    const answer = await dialog(
      "Name this sample",
      [
        h("p", {}, `Give the timber in ${scan.file_name} a name that you will know later, for example “North sill”.`),
        field("Name", name),
        h("details", { class: "fold" }, h("summary", {}, "Use marks from an earlier session file"), field("Session file", earlier, { note: "A .json file that this program or the old viewer saved for this scan." })),
      ],
      [["Cancel", null], ["Start", () => nameIn(name), "primary"]],
    );
    if (!answer) return;
    try {
      let session;
      if (earlier.files.length) {
        try {
          session = JSON.parse(await earlier.files[0].text());
        } catch {
          throw new api.ApiError(400, "invalid", `${earlier.files[0].name} is not a session file.`);
        }
      }
      const wanted = { scan_id: scan.id, name: answer, session };
      const sample = await api.post("/api/samples", wanted).catch(async (error) => {
        if (error.code !== "other_scan_name") throw error;
        const same = await dialog(
          "Is this the same scan?",
          [h("p", {}, error.message), h("p", {}, "Use the marks only if the scan has a new name now. On another scan they would be wrong.")],
          [["Cancel", false, "primary"], ["It is the same scan", true]],
        );
        return same ? api.post("/api/samples", { ...wanted, same_scan: true }) : null;
      });
      if (sample) location.hash = `#/sample/${sample.session.sample.id}/scale`;
    } catch (error) {
      complain(error);
    }
  }

  // -------------------------------------------------------------------------
  // Settings and the end of the page

  async showSettings() {
    const { project } = this;
    const values = structuredClone({ name: project.name, place: project.place, years: project.years });
    const name = h("input", { type: "text", value: values.name, maxlength: 120, onchange: () => (values.name = name.value) });
    const place = h("input", { type: "text", value: values.place.name, maxlength: 120, onchange: () => (values.place.name = place.value) });
    const saved = await dialog(
      "Project settings",
      [
        field("Project name", name),
        field("Place", place, { note: "Where the building stands. References from trees nearby fit best." }),
        h(
          "div",
          { class: "pair" },
          numberField("Latitude", { value: values.place.latitude, low: -90, high: 90, optional: true, onvalue: (value) => (values.place.latitude = value) }),
          numberField("Longitude", { value: values.place.longitude, low: -180, high: 180, optional: true, onvalue: (value) => (values.place.longitude = value) }),
        ),
        h("p", { class: "note" }, "West is negative. Walpole, New Hampshire, is 43.08 and -72.43."),
        h(
          "div",
          { class: "pair" },
          numberField("Earliest year", { value: values.years.from, low: 1, high: 3000, whole: true, onvalue: (value) => (values.years.from = value) }),
          numberField("Latest year", { value: values.years.to, low: 1, high: 3000, whole: true, onvalue: (value) => (values.years.to = value) }),
        ),
        h("p", { class: "note" }, "Years in which the last ring of a timber could have grown. New dates start with these values."),
      ],
      [["Cancel", null], ["Save", () => api.put("/api/project", values), "primary"]],
    );
    if (saved) await this.load().catch(complain);
  }

  buildFoot() {
    const { references, project } = this;
    return h(
      "footer",
      { class: "foot" },
      references &&
        (references.problem
          ? h("p", {}, `Samples can be measured but not dated. ${references.problem}`)
          : h("p", {}, `${plural(references.count, "reference site")} from ${references.first_year} to ${references.last_year}, `, references.file ? ["from the file ", h("span", { class: "path" }, references.file)] : "included in the program", ".")),
      h("p", {}, "Project folder: ", h("span", { class: "path" }, project.folder), ". Copy this folder to make a backup."),
      h("p", {}, `${project.software}. It runs on this computer only. `, button("Stop the workbench", () => this.quit(), { kind: "small" })),
    );
  }

  async quit() {
    const sure = await dialog("Stop the workbench?", h("p", {}, "Everything is saved. To start again, run dendro workbench in the terminal."), [["Cancel", false], ["Stop", true, "primary"]]);
    if (!sure) return;
    try {
      await api.post("/api/quit");
      this.close();
      replace(this.root, h("main", { class: "opening" }, h("h1", {}, "The workbench has stopped"), h("p", {}, "You can close this page.")));
    } catch (error) {
      complain(error);
    }
  }
}

/** The step at which a person goes on with a sample. */
function nextStep(sample) {
  if (sample.dating) return "date";
  if (sample.rings) return "rings";
  return sample.path_count ? "path" : "scale";
}
