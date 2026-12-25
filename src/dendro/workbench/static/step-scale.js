// Step 1: how many pixels are one millimeter.

import { MM_PER_INCH } from "./model.js";
import { badge, button, field, h, live, notice, numberIn } from "./ui.js";

const PIXELS_PER_RING = 5; // The same values are in summary.py.
const COARSE_DPI = 600;
/** Whether the file names a value that programs write when they do not know the real one. */
const isSuspect = (dpi) => [72, 96].some((usual) => Math.abs(dpi - usual) < 1);
const number = (value) => value.toLocaleString("en-US", { maximumFractionDigits: 1 });

export const scaleStep = {
  key: "scale",
  title: "Scale",
  arrange: ({ bench }) => bench.arrange({ strip: false }),
  leave: ({ bench }) => {
    bench.pair = [];
    bench.scanView.pair = [];
    bench.setScanTool(null);
  },

  state({ store }) {
    const { dpi, confirmed } = store.session.scale;
    if (!dpi) return ["open", "Not set"];
    if (!confirmed) return ["attention", "Not confirmed"];
    return disagreement(store.session.scale) ? ["attention", "Differs from the file"] : ["done", `${number(dpi)} DPI`];
  },

  panel(context) {
    const { store } = context;
    return [
      h("h2", {}, "Set the scale"),
      h(
        "p",
        {},
        "The scale turns pixels into millimeters. A scanner writes it into the file as DPI, the number of dots per inch. Every ring width depends on it.",
      ),
      live(() => store.session.scale, () => enteredScale(context)),
      live(() => [context.bench.pair, context.bench.scanView.tool], () => h("section", { class: "box" }, calibration(context))),
    ];
  },
};

/** The same rule as `scale_disagreement` in summary.py. */
function disagreement({ dpi, metadata_dpi: stated, source }) {
  if (!dpi || !stated || Math.abs(dpi / stated - 1) <= 0.01) return "";
  if (source === "calibrated" && isSuspect(stated)) return "";
  const factor = (Math.max(dpi, stated) / Math.min(dpi, stated)).toFixed(2);
  const other = source === "calibrated" ? `your two points give ${number(dpi)} DPI` : `you entered ${number(dpi)} DPI`;
  return `The file says ${number(stated)} DPI, but ${other}. If the file is right, every width will be wrong by a factor of ${factor}.`;
}

/** What a coarse scan cannot show. The same rule as `coarse_scan` in summary.py. */
function coarse(dpi) {
  if (dpi >= COARSE_DPI) return "";
  const width = ((PIXELS_PER_RING * MM_PER_INCH) / dpi).toFixed(1);
  return `This scan is coarse. Rings narrower than ${width} mm are easily missed on it. If you can, scan the wood again with 1,200 DPI.`;
}

function enteredScale({ store }) {
  const { scale } = store.session;
  const { width, height, dpi_x: across, dpi_y: down } = store.scan;
  const stated = scale.metadata_dpi;
  const size = h("p", { class: "note", "aria-live": "polite" });
  const warning = h("div", { class: "warnings" });
  const use = button("Use this value", () => save(numberIn(input)), { kind: "primary" });
  const input = h("input", {
    type: "text",
    inputmode: "decimal",
    autocomplete: "off",
    value: scale.dpi ? String(scale.dpi) : "",
    oninput: () => describe(),
    onkeydown: (event) => event.key === "Enter" && !use.disabled && use.click(),
  });

  const valid = (dpi) => dpi !== null && dpi >= 10 && dpi <= 50000;

  function describe() {
    const dpi = numberIn(input);
    const known = scale.confirmed && valid(dpi) && Math.abs(dpi - scale.dpi) < 0.05;
    use.disabled = !valid(dpi) || known;
    use.querySelector("span").textContent = valid(dpi) ? `Use ${number(dpi)} DPI` : "Use this value";
    if (valid(dpi)) {
      const inches = [width, height].map((pixels) => (pixels / dpi).toFixed(1)).join(" × ");
      const mm = [width, height].map((pixels) => Math.round((pixels / dpi) * MM_PER_INCH)).join(" × ");
      size.textContent = `The scan is then ${inches} inches, or ${mm} mm. Compare this with the real piece of wood.`;
    } else size.textContent = "Enter a number from 10 to 50,000.";
    const texts = valid(dpi) ? [disagreement({ dpi, metadata_dpi: stated, source: known ? scale.source : "entered" }), coarse(dpi)] : [];
    warning.replaceChildren(...texts.filter(Boolean).map((text) => notice("attention", text)));
  }

  function save(dpi) {
    const same = stated && Math.abs(dpi - stated) < 0.05;
    store.change(`Confirmed the scale of ${number(dpi)} DPI`, (draft) => {
      draft.scale = {
        ...draft.scale,
        dpi: same ? stated : dpi,
        source: same ? "metadata" : "entered",
        confirmed: true,
        calibration: null,
      };
    });
  }

  let source;
  if (!stated) {
    source = notice(
      "attention",
      "This file gives no DPI value that the program can use. Enter the value that was set in the scanner program, or measure a known distance below.",
    );
  } else if (isSuspect(stated)) {
    source = notice(
      "attention",
      `The file says ${number(stated)} DPI. Many programs write this number when they do not know the real one. Check it before you use it.`,
    );
  } else source = h("p", {}, `The scan file says ${number(stated)} DPI.`);
  const uneven = across && down && Math.abs(across / down - 1) > 0.01;
  describe();
  return [
    source,
    uneven &&
      notice(
        "attention",
        `The file gives ${number(across)} DPI across and ${number(down)} DPI down. Widths are right only when both are the same. Scan the sample again if you can.`,
      ),
    h("div", { class: "field-row" }, field("Dots per inch", input, { unit: "DPI" }), use),
    size,
    warning,
    scale.confirmed
      ? badge("done", scale.source === "calibrated" ? `${number(scale.dpi)} DPI, measured on the scan` : `${number(scale.dpi)} DPI confirmed`)
      : badge("attention", "Not confirmed yet"),
  ];
}

function calibration(context) {
  const { store, bench } = context;
  const { pair } = bench;
  const known = (context.known ??= { distance: "", unit: 1 }); // Stays when a point moves.
  const active = bench.scanView.tool === "pair";
  const heading = h("h3", {}, "Measure a known distance");
  if (!active) {
    return [
      heading,
      h("p", {}, "Use this when a ruler is on the scan, or when you know the size of the wood."),
      button("Choose two points", () => {
        context.known = null;
        bench.pair = [];
        bench.scanView.pair = [];
        bench.setScanTool("pair");
      }),
    ];
  }
  const stop = button("Stop", () => {
    bench.pair = [];
    bench.scanView.pair = [];
    bench.setScanTool(null);
  });
  if (pair.length < 2) {
    return [
      heading,
      notice("info", pair.length ? "Now click on the second point." : "Click on the first point in the scan. Zoom in for a more exact point."),
      stop,
    ];
  }
  const pixels = Math.hypot(pair[1][0] - pair[0][0], pair[1][1] - pair[0][1]);
  const result = h("p", { class: "note", "aria-live": "polite" });
  const distance = h("input", {
    type: "text",
    inputmode: "decimal",
    autocomplete: "off",
    value: known.distance,
    oninput: () => describe(),
    onkeydown: (event) => event.key === "Enter" && !use.disabled && use.click(),
  });
  const unit = h(
    "select",
    { "aria-label": "Unit", onchange: () => describe() },
    [[1, "mm"], [MM_PER_INCH, "inches"]].map(([value, text]) => h("option", { value, selected: value === known.unit }, text)),
  );
  const use = button("Use this scale", () => save(), { kind: "primary", disabled: true });

  function values() {
    const given = numberIn(distance);
    if (given === null || given <= 0) return null;
    const mm = given * Number(unit.value);
    return { mm, dpi: Math.round((pixels / mm) * MM_PER_INCH * 10) / 10 };
  }
  function describe() {
    Object.assign(known, { distance: distance.value, unit: Number(unit.value) });
    const found = values();
    use.disabled = !found || found.dpi < 10 || found.dpi > 50000;
    if (!found) result.textContent = distance.value.trim() ? "Enter only the number. Choose the unit beside it." : "";
    else {
      const doubt = use.disabled ? " That cannot be right. Check the distance and the unit." : "";
      result.textContent = `The points are ${number(pixels)} pixels apart. This gives ${number(found.dpi)} DPI.${doubt}`;
    }
  }
  function save() {
    const { mm, dpi } = values();
    bench.pair = [];
    bench.scanView.pair = [];
    bench.setScanTool(null);
    store.change(`Measured the scale: ${number(dpi)} DPI`, (draft) => {
      draft.scale = {
        ...draft.scale,
        dpi,
        source: "calibrated",
        confirmed: true,
        calibration: { points: pair, distance_mm: mm },
      };
    });
  }
  describe();
  // The scan still has the keyboard. A number that is typed there would start new points.
  if (!known.distance) requestAnimationFrame(() => distance.focus());
  return [
    heading,
    h("p", {}, "Drag a point to correct it."),
    h("div", { class: "field-row" }, field("Real distance", distance), unit),
    result,
    h("div", { class: "row" }, use, stop),
  ];
}
