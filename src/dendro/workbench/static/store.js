// One open sample: its present state, undo, and saving after each change.
//
// Sessions are never changed in place. Each change works on a copy, so undo
// only has to remember the earlier objects.

import * as api from "./api.js";
import { mmPerPx, placesToCheck, replacePoints } from "./model.js";

const UNDO_STEPS = 400;
const SAVE_DELAY = 250;
const MERGE_TIME = 1500;
const PRESENCE_TIME = 5000;

export class SampleStore extends EventTarget {
  static async open(id) {
    const store = new SampleStore(id);
    await store.reload();
    store.recover();
    store.watch();
    return store;
  }

  constructor(id) {
    super();
    this.id = id;
    this.window = crypto.randomUUID();
    this.others = 0;
    this.closed = false;
    this.places = new WeakMap();
  }

  /** Take the saved version from the server and forget everything local. */
  async reload() {
    this.take(await api.get(`/api/samples/${this.id}`));
  }

  take({ session, scan, description, notice }) {
    this.session = session;
    this.scan = scan;
    this.description = description;
    this.notice = notice;
    this.revision = session.revision;
    this.savedAt = session.saved_at;
    this.past = [];
    this.future = [];
    this.dirty = false;
    this.state = "saved"; // saved, saving, waiting, failed or conflict
    this.message = "";
    this.outdated = false;
    this.changed();
  }

  changed() {
    this.dispatchEvent(new Event("change"));
  }

  /** The server has not answered for some seconds. */
  get lost() {
    return this.state === "waiting" && this.delay > 2000;
  }

  path(id) {
    return this.session.paths.find((path) => path.id === id) ?? null;
  }

  /** Marks of a path that a person should look at. A path never changes in place, so the answer is kept. */
  placesOf(path) {
    const scale = mmPerPx(this.session);
    const kept = this.places.get(path);
    if (kept?.scale === scale) return kept.list;
    const list = placesToCheck(path, scale);
    this.places.set(path, { scale, list });
    return list;
  }

  // -------------------------------------------------------------------------
  // Changes

  /**
   * Change the session. `edit` receives a copy and may return false to cancel.
   * Changes with the same `merge` name in quick succession become one step.
   */
  change(action, edit, merge = "") {
    const draft = structuredClone(this.session);
    if (edit(draft) === false) return false;
    const now = Date.now();
    const last = this.past[this.past.length - 1];
    const joins = merge && last?.merge === merge && now - last.time < MERGE_TIME && !this.future.length;
    if (joins) {
      last.time = now;
      draft.log.pop();
    } else {
      this.past.push({ session: this.session, action, merge, time: now });
      if (this.past.length > UNDO_STEPS) this.past.shift();
    }
    this.future = [];
    this.set(draft, action);
    return true;
  }

  changePath(id, action, edit, merge = "") {
    return this.change(action, (draft) => edit(draft.paths.find((path) => path.id === id), draft), merge && `${id}:${merge}`);
  }

  /**
   * Lead a path through other points. Its marks stay on their places in the scan. Says how many marks
   * lie on other wood now, and how many are gone. Steps with the same `merge` name, one after the
   * other, count from the line before the first one. Otherwise a mark could creep along unseen.
   */
  changePoints(id, action, points, merge = "") {
    let first = this.past.length;
    while (merge && first > 0 && this.past[first - 1].merge === `${id}:${merge}`) first -= 1;
    const before = this.past[first]?.session.paths.find((path) => path.id === id);
    let result;
    const lead = (path) => void (result = replacePoints(before ? Object.assign(path, structuredClone(before)) : path, points));
    this.changePath(id, action, lead, merge);
    return result;
  }

  undo() {
    const step = this.past.pop();
    if (!step) return null;
    this.future.push({ session: this.session, action: step.action });
    this.set({ ...step.session, log: [...this.session.log] }, `Undid: ${step.action}`);
    return step.action;
  }

  redo() {
    const step = this.future.pop();
    if (!step) return null;
    this.past.push({ session: this.session, action: step.action, merge: "", time: 0 });
    this.set({ ...step.session, log: [...this.session.log] }, `Did again: ${step.action}`);
    return step.action;
  }

  set(session, action) {
    session.log.push({ at: new Date().toISOString(), action: action.slice(0, 300) });
    if (session.log.length > 2000) session.log.splice(0, session.log.length - 2000);
    this.session = session;
    this.dirty = true;
    this.keepJournal();
    if (this.state !== "conflict") {
      this.state = "saving";
      clearTimeout(this.timer);
      this.timer = setTimeout(() => this.save(), SAVE_DELAY);
    }
    this.changed();
  }

  // -------------------------------------------------------------------------
  // Saving

  /** Save until nothing is left. Two saves never run at the same time. */
  save() {
    clearTimeout(this.timer);
    this.running ??= this.saveAll().finally(() => (this.running = null));
    return this.running;
  }

  async saveAll() {
    while (this.dirty && this.state !== "conflict") {
      const session = this.session;
      try {
        const reply = await api.put(`/api/samples/${this.id}`, { base_revision: this.revision, session });
        this.revision = reply.revision;
        this.savedAt = reply.saved_at;
        this.description = reply.description;
        this.dirty = this.session !== session;
        this.state = this.dirty ? "saving" : "saved";
        this.message = "";
        this.delay = 0;
        if (!this.dirty) this.dropJournal();
      } catch (error) {
        this.message = error.message;
        if (error.code === "conflict") {
          this.state = "conflict";
          this.dispatchEvent(new Event("conflict"));
        } else if (error.status === 0 || error.status >= 500 || error.status === 401) {
          // The change stays in this browser until the server takes it.
          this.state = "waiting";
          this.delay = Math.min((this.delay || 1000) * 2, 15000);
          this.timer = setTimeout(() => this.save(), this.delay);
        } else {
          this.state = "failed";
        }
        this.changed();
        return;
      }
      this.changed();
    }
  }

  /** Wait until the present state is on disk. Exports and dating read the saved file. */
  async settle() {
    await this.save();
    if (this.dirty) throw new api.ApiError(0, "unsaved", `Your last changes are not saved yet. ${this.message}`);
  }

  // -------------------------------------------------------------------------
  // The journal: changes that the server has not confirmed

  get journalKey() {
    return `dendro-journal:${this.id}:${this.session.created_at}`;
  }

  keepJournal() {
    try {
      localStorage.setItem(this.journalKey, JSON.stringify({ revision: this.revision, session: this.session }));
    } catch {
      // The browser has no space left. The server still receives every change.
    }
  }

  dropJournal() {
    localStorage.removeItem(this.journalKey);
  }

  /** Bring back changes that a crash or a closed tab left behind. */
  recover() {
    let journal;
    try {
      journal = JSON.parse(localStorage.getItem(this.journalKey));
    } catch {
      this.dropJournal();
    }
    if (!journal) return;
    if (contents(journal.session) === contents(this.session)) {
      this.dropJournal();
      return;
    }
    this.past.push({ session: this.session, action: "Recovered unsaved changes", merge: "", time: 0 });
    if (journal.revision === this.revision) {
      this.notice = "The last changes were not saved before. They have been recovered from this browser.";
      this.set({ ...journal.session, log: [...journal.session.log] }, "Recovered unsaved changes");
    } else {
      this.session = journal.session;
      this.dirty = true;
      this.state = "conflict";
    }
  }

  /** Answer to a conflict: go on with the state of this window or with the saved one. The other one becomes an earlier version. */
  async resolve(keepMine) {
    const other = await api.get(`/api/samples/${this.id}`);
    this.revision = other.session.revision;
    this.state = "saving";
    const action = keepMine ? "Kept the changes of this window" : "Set aside the changes of this window";
    this.set({ ...this.session, log: [...this.session.log] }, action);
    await this.settle();
    if (keepMine) return;
    this.set(other.session, "Loaded the version of the other window");
    await this.settle();
    await this.reload();
  }

  // -------------------------------------------------------------------------
  // Other windows

  watch() {
    this.greet();
    this.presence = setInterval(() => this.greet(), PRESENCE_TIME);
    this.leave = () => {
      if (document.visibilityState === "hidden") this.save();
    };
    this.part = () => this.say({ leaving: true }, true);
    this.warn = (event) => {
      if (!this.dirty) return;
      this.save();
      event.preventDefault();
    };
    document.addEventListener("visibilitychange", this.leave);
    addEventListener("pagehide", this.part);
    addEventListener("beforeunload", this.warn);
  }

  say(values, keepalive = false) {
    return api.post(`/api/samples/${this.id}/presence`, { window: this.window, ...values }, { keepalive });
  }

  async greet() {
    try {
      const { others, revision } = await this.say({});
      if (this.closed) return;
      const outdated = revision > this.revision && !this.dirty && !this.running;
      if (others === this.others && outdated === this.outdated) return;
      this.others = others;
      this.outdated = outdated;
      this.changed();
    } catch {
      // Saving reports a server that does not answer.
    }
  }

  /** Leave the sample. Unsaved changes are sent first. */
  async close() {
    this.closed = true;
    clearInterval(this.presence);
    document.removeEventListener("visibilitychange", this.leave);
    removeEventListener("pagehide", this.part);
    removeEventListener("beforeunload", this.warn);
    if (this.dirty && this.state !== "conflict") await this.save();
    this.say({ leaving: true }).catch(() => {});
  }
}

/** What the user has entered, as text with a fixed order, for comparing two versions. */
function contents(session) {
  const ordered = (value) =>
    Array.isArray(value)
      ? value.map(ordered)
      : value && typeof value === "object"
        ? Object.fromEntries(Object.keys(value).sort().map((key) => [key, ordered(value[key])]))
        : value;
  const { sample, scale, paths } = session;
  return JSON.stringify(ordered({ sample, scale, paths }));
}
