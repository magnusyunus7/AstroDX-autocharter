// Sections step: the analyzer's first draft of the song's sections, fixed by
// hand on a ribbon above the waveform, and used to pace the generated chart.
//
// Click a part to pick it (playback jumps to its start). With a part picked:
// 1-8 rename it, Shift+Left/Right move its start one bar, Delete joins it to
// the part before, Tab / Shift+Tab step through parts, Esc lets go. With no
// part picked, 1-8 start a new section at the bar being played.

import { api } from "./api.js";

const $ = (id) => document.getElementById(id);
export const SECTION_COLORS = {
  intro: "#7a8699", break: "#4b5563", low: "#4f8fc7", mid: "#3fb6a8",
  build: "#c9a227", high: "#e07b39", peak: "#e0457b", outro: "#8a7fb5",
};
const BAND_H = 14;

export class SectionsPanel {
  constructor(player, timeline) {
    this.player = player;
    this.tl = timeline;
    this.project = null;
    this.state = null;        // what the server last said
    this.sections = [];       // the list being edited: [{name, start_bar}]
    this.picked = -1;
    this.undo = [];
    this.poll = 0;
    this.onChange = () => {};
    timeline.overlays.push((g, v) => this._drawBand(g, v));

    $("s-analyse").onclick = () => this.analyse();
    $("s-reset").onclick = () => this.reset();
    $("s-prev").onclick = () => this.move(-1);
    $("s-next").onclick = () => this.move(1);
    $("s-join").onclick = () => this.join();
    $("s-undo").onclick = () => this.undoLast();
    $("s-ribbon").onclick = (e) => {
      const part = e.target.closest("[data-part]");
      if (part) this.pick(+part.dataset.part, true);
    };
    document.addEventListener("keydown", (e) => this._key(e), true);
  }

  get ready() { return !!this.state?.draft; }
  get names() { return this.state?.names ?? Object.keys(SECTION_COLORS); }
  /** True when a generated chart should be paced by these sections. */
  get pacing() { return this.ready && $("g-use-sections").checked; }

  async load(project) {
    clearTimeout(this.poll);
    this.project = project;
    this.state = null;
    this.sections = [];
    this.picked = -1;
    this.undo = [];
    this._render();
    try { this._take(await api.sections(project.id), project); }
    catch (e) { this._status(e.message, "bad-text"); }
  }

  _take(state, project) {
    if (this.project !== project) return;
    const wasReady = this.ready;
    this.state = state;
    if (state.draft) {
      this.sections = (state.yours ?? state.draft).map((s) => ({ ...s }));
      if (!wasReady) $("g-use-sections").checked = true;
    } else {
      this.sections = [];
    }
    this.picked = Math.min(this.picked, this.sections.length - 1);
    clearTimeout(this.poll);
    if (state.state === "running") {
      this.poll = setTimeout(async () => {
        try { this._take(await api.sections(project.id), project); } catch (e) { console.warn(e); }
      }, 3000);
    }
    this._render();
    this.onChange();
  }

  async analyse() {
    const p = this.project;
    try { this._take(await api.analyseSections(p.id), p); }
    catch (e) { this._status(e.message, "bad-text"); }
  }

  async reset() {
    const p = this.project;
    if (!this.state?.yours || !confirm("Throw away your changes and go back to the analyzer's sections?")) return;
    try { this.undo = []; this.picked = -1; this._take(await api.resetSections(p.id), p); }
    catch (e) { this._status(e.message, "bad-text"); }
  }

  barAt(t) {
    const starts = this.state.bar_starts;
    let lo = 0, hi = starts.length - 1;
    while (lo < hi) { const mid = (lo + hi + 1) >> 1; if (starts[mid] <= t + 1e-6) lo = mid; else hi = mid - 1; }
    return lo;
  }

  startOf(i) { return Math.max(0, this.state.bar_starts[this.sections[i].start_bar]); }
  endOf(i) {
    return i + 1 < this.sections.length ? this.state.bar_starts[this.sections[i + 1].start_bar]
      : this.project.duration;
  }

  pick(i, play = false) {
    this.picked = i;
    if (i >= 0 && play) { this.player.seek(this.startOf(i)); this.tl.centerOn(this.startOf(i)); }
    this._render();
  }

  _change(edit) {
    this.undo.push({ sections: this.sections.map((s) => ({ ...s })), picked: this.picked });
    if (this.undo.length > 200) this.undo.shift();
    edit();
    this._save();
  }

  undoLast() {
    const last = this.undo.pop();
    if (!last) return;
    this.sections = last.sections;
    this.picked = last.picked;
    this._save();
  }

  /** Name key: rename the picked part, or start a section at the bar being played. */
  name(name) {
    if (!this.ready) return;
    if (this.picked >= 0) {
      if (this.sections[this.picked].name === name) return;
      this._change(() => { this.sections[this.picked].name = name; });
      return;
    }
    const bar = this.barAt(this.player.time);
    const at = this.sections.findIndex((s) => s.start_bar === bar);
    this._change(() => {
      if (at >= 0) this.sections[at].name = name;
      else {
        this.sections.push({ name, start_bar: bar });
        this.sections.sort((a, b) => a.start_bar - b.start_bar);
      }
    });
  }

  move(delta) {
    const i = this.picked;
    if (!this.ready || i < 1) return;       // the first part always starts the song
    const bar = this.sections[i].start_bar + delta;
    const low = this.sections[i - 1].start_bar + 1;
    const high = (i + 1 < this.sections.length ? this.sections[i + 1].start_bar : this.state.bar_starts.length) - 1;
    if (bar < low || bar > high) return;
    this._change(() => { this.sections[i].start_bar = bar; });
    this.player.seek(this.startOf(i));
  }

  join() {
    const i = this.picked;
    if (!this.ready || i < 1) return;
    this._change(() => { this.sections.splice(i, 1); this.picked = i - 1; });
  }

  async _save() {
    this._render();
    this.tl.draw();
    const p = this.project, sent = JSON.stringify(this.sections);
    try {
      const state = await api.putSections(p.id, { sections: this.sections });
      if (this.project !== p || JSON.stringify(this.sections) !== sent) return;   // edited again meanwhile
      this.state = state;
      this._render();
      this.onChange();
    } catch (e) { this._status("Not saved: " + e.message, "bad-text"); }
  }

  _key(e) {
    if (!this.ready || $("view-project").hidden) return;
    const tag = e.target.tagName;
    if (tag === "SELECT" || tag === "TEXTAREA"
        || (tag === "INPUT" && !["checkbox", "range", "button"].includes(e.target.type))) return;
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "z" && this.undo.length) { this.undoLast(); }
    else if (e.ctrlKey || e.metaKey || e.altKey) return;
    else if (/^[1-8]$/.test(e.key) && !e.shiftKey) this.name(this.names[+e.key - 1]);
    else if (this.picked < 0) return;
    else if (e.shiftKey && e.key === "ArrowLeft") this.move(-1);
    else if (e.shiftKey && e.key === "ArrowRight") this.move(1);
    else if (e.key === "Delete" || e.key === "Backspace") this.join();
    else if (e.key === "Tab") {
      const next = this.picked + (e.shiftKey ? -1 : 1);
      if (next >= 0 && next < this.sections.length) this.pick(next, true);
    }
    else if (e.key === "Escape") this.pick(-1);
    else return;
    e.preventDefault();
    e.stopImmediatePropagation();     // the player's own arrow keys must not also fire
  }

  _status(text, cls) {
    const el = $("s-status");
    el.textContent = text;
    el.className = "small " + (cls || "hint");
  }

  _render() {
    const state = this.state, ready = this.ready;
    const running = state?.state === "running";
    $("s-analyse").disabled = !state || running || !state.can_analyse;
    $("s-analyse").textContent = ready ? "Analyse again" : "Analyse sections";
    $("s-tools").hidden = !ready;
    $("s-ribbon").hidden = !ready;
    $("s-pace").hidden = !ready;
    $("s-reset").disabled = !state?.yours;
    $("s-undo").disabled = !this.undo.length;
    for (const id of ["s-prev", "s-next", "s-join"]) $(id).disabled = this.picked < 1;

    if (!state) this._status("");
    else if (running) this._status("Analysing the song… this takes a few minutes the first time.");
    else if (state.state === "failed") this._status("Analysis failed: " + state.message, "bad-text");
    else if (!state.can_analyse) this._status("Confirm the timing (one constant BPM) to analyse sections.");
    else if (!ready) {
      const missing = Object.entries(state.setup).filter(([name, ok]) => !ok && name !== "hype_model");
      this._status(missing.length ? "The analyzer's models are not installed (see the README)."
        : "Not analysed yet. The analyzer gives a first draft for you to fix.");
    } else {
      const picked = this.picked >= 0 ? ` · picked: ${this.sections[this.picked].name}, bar ${this.sections[this.picked].start_bar + 1}` : "";
      this._status((state.yours ? "Your sections (saved)" : "The analyzer's first draft") + picked,
        state.yours ? "ok-text" : "");
    }

    const names = $("s-names");
    if (ready && !names.childElementCount) {
      this.names.forEach((name, n) => {
        const b = document.createElement("button");
        b.type = "button"; b.className = "small-btn"; b.dataset.name = name;
        b.title = "Rename the picked part, or start a section at the playhead";
        const dot = document.createElement("i");
        dot.className = "sec-dot"; dot.style.background = SECTION_COLORS[name];
        b.append(dot, `${n + 1} ${name}`);
        b.onclick = () => this.name(name);
        names.append(b);
      });
    }

    const ribbon = $("s-ribbon");
    ribbon.replaceChildren();
    if (!ready) return;
    const duration = this.project.duration;
    this.sections.forEach((section, i) => {
      const start = this.startOf(i), end = this.endOf(i);
      const part = document.createElement("div");
      part.className = "sec-part" + (i === this.picked ? " picked" : "");
      part.dataset.part = i;
      part.style.left = (100 * start / duration) + "%";
      part.style.width = (100 * Math.max(0, end - start) / duration) + "%";
      part.style.background = SECTION_COLORS[section.name];
      part.title = `${section.name} · bar ${section.start_bar + 1} · ${start.toFixed(1)} s`;
      part.textContent = section.name;
      ribbon.append(part);
    });
  }

  // a thin band under the ruler of the zoomed waveform, so the part being heard is visible
  _drawBand(g, { w, rulerH, tl }) {
    if (!this.ready) return;
    g.font = "10px ui-monospace, Consolas, monospace";
    g.textBaseline = "middle";
    this.sections.forEach((section, i) => {
      const x0 = tl.timeToX(this.startOf(i)), x1 = tl.timeToX(this.endOf(i));
      if (x1 < 0 || x0 > w) return;
      g.globalAlpha = 0.85;
      g.fillStyle = SECTION_COLORS[section.name];
      g.fillRect(x0 + 1, rulerH, x1 - x0 - 2, BAND_H);
      g.globalAlpha = 1;
      if (i === this.picked) { g.strokeStyle = "#ffffff"; g.lineWidth = 2; g.strokeRect(x0 + 2, rulerH + 1, x1 - x0 - 4, BAND_H - 2); }
      g.fillStyle = "#0b0c0f";
      if (x1 - Math.max(x0, 0) > 40) g.fillText(section.name, Math.max(x0, 0) + 5, rulerH + BAND_H / 2 + 0.5);
    });
  }
}
