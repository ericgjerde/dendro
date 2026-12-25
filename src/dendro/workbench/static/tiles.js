// Pictures of a scan or a strip, loaded in square tiles.
//
// Level n is reduced by 2**n. Its pixel k covers k * 2**n - 0.5 to
// (k + 1) * 2**n - 0.5 in scan pixels, as on the server.

import * as api from "./api.js";

const TILE = 512;
const PARALLEL = 6;
const KEPT = 500;

export class Tiles {
  /**
   * `address(level, column, row)` gives the address of a tile. `size` holds the
   * width and height in scan pixels. `top` is the row of pixels at which tile row 0
   * starts: 0 for a scan, -256 for a strip that is centered on its path.
   */
  constructor({ address, width, rows, levels, top = 0, onload }) {
    Object.assign(this, { address, width, rows, levels, top, onload });
    this.tiles = new Map();
    this.waiting = new Map();
    this.loading = 0;
    this.frame = 0;
    this.stopped = new AbortController();
  }

  columns(level) {
    return Math.ceil(Math.ceil(this.width / 2 ** level) / TILE);
  }

  /** The level that is at least as fine as the screen. */
  levelFor(scale) {
    const level = Math.floor(Math.log2(1 / scale) + 0.01);
    return Math.min(Math.max(level, 0), this.levels - 1);
  }

  /** Draw the part of the picture that the view shows. Coarser tiles fill in while finer ones load. */
  draw(context, view, width, height, ratio) {
    this.frame += 1;
    const best = this.levelFor(view.scale * ratio);
    context.imageSmoothingEnabled = view.scale * ratio < 4;
    context.imageSmoothingQuality = "high";
    for (let level = this.levels - 1; level >= best; level--) {
      const step = 2 ** level;
      const side = TILE * step;
      const top = this.top * step - 0.5;
      const firstColumn = Math.max(0, Math.floor((view.x + 0.5) / side));
      const lastColumn = Math.min(this.columns(level) - 1, Math.floor((view.x + width / view.scale + 0.5) / side));
      const [low, high] = this.rows(level);
      const firstRow = Math.max(low, Math.floor((view.y - top) / side));
      const lastRow = Math.min(high, Math.floor((view.y + height / view.scale - top) / side));
      const wanted = level === best || level === this.levels - 1;
      for (let row = firstRow; row <= lastRow; row++) {
        for (let column = firstColumn; column <= lastColumn; column++) {
          const image = this.get(level, column, row, wanted);
          if (!image) continue;
          // Whole screen pixels leave no seams between tiles.
          const x0 = Math.round((column * side - 0.5 - view.x) * view.scale * ratio);
          const x1 = Math.round((column * side - 0.5 + image.width * step - view.x) * view.scale * ratio);
          const y0 = Math.round((row * side + top - view.y) * view.scale * ratio);
          const y1 = Math.round((row * side + top + image.height * step - view.y) * view.scale * ratio);
          context.drawImage(image, x0, y0, x1 - x0, y1 - y0);
        }
      }
    }
    this.load();
  }

  get(level, column, row, wanted) {
    const key = `${level}/${column}/${row}`;
    const image = this.tiles.get(key);
    if (image) {
      this.tiles.delete(key);
      this.tiles.set(key, image);
      return image === "missing" ? null : image;
    }
    if (wanted) this.waiting.set(key, this.frame);
    return null;
  }

  /** Load the tiles of the present view first and forget those of earlier views. */
  load() {
    for (const [key, frame] of this.waiting) {
      if (this.loading >= PARALLEL) return;
      if (frame === "loading") continue;
      if (frame < this.frame) {
        this.waiting.delete(key);
        continue;
      }
      this.waiting.set(key, "loading");
      this.loading += 1;
      api
        .picture(this.address(...key.split("/")), { signal: this.stopped.signal })
        .catch((error) => {
          if (error.name === "AbortError" || error.status === 0) return null;
          return "missing";
        })
        .then((image) => {
          this.loading -= 1;
          this.waiting.delete(key);
          if (this.stopped.signal.aborted) return image?.close?.();
          if (image) this.keep(key, image);
          this.onload();
        });
    }
  }

  keep(key, image) {
    this.tiles.set(key, image);
    for (const [old, picture] of this.tiles) {
      if (this.tiles.size <= KEPT) break;
      this.tiles.delete(old);
      picture.close?.();
    }
  }

  close() {
    this.stopped.abort();
    for (const image of this.tiles.values()) image.close?.();
    this.tiles.clear();
  }
}

export function scanTiles(scan, onload) {
  return new Tiles({
    address: (level, column, row) => `/api/scans/${scan.id}/tile/${level}/${column}/${row}`,
    width: scan.width,
    rows: (level) => [0, Math.ceil(Math.ceil(scan.height / 2 ** level) / TILE) - 1],
    levels: scan.levels,
    onload,
  });
}

export function stripTiles(scan, points, length, onload) {
  const line = points.map(([x, y]) => `${x},${y}`).join(";");
  return new Tiles({
    address: (level, column, row) => `/api/scans/${scan.id}/strip/${level}/${column}/${row}?points=${line}`,
    width: length + 1,
    rows: () => [-8, 8],
    levels: scan.levels,
    top: -TILE / 2,
    onload,
  });
}
