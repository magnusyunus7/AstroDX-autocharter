// Timing controls: BPM, offset (time of a downbeat), beat grid drawing,
// metronome, playback speed, tap tempo, and saving to the project.
//
// With an imported tempo map, first is the audio time of chart beat zero.

import { api, fmtTime } from "./api.js";
import { Metronome } from "./metronome.js";
import { tempoGrid } from "./tempo-grid.js";

const BEATS_PER_BAR = 4;
const $ = (id) => document.getElementById(id);

export class TimingControls {
  constructor(player, timeline) {
    this.player = player;
    this.tl = timeline;
    this.project = null;
    this.bpm = 120;
    this.first = 0;
    this.tempoMap = null;
    this.saved = null;
    this.grid = tempoGrid(this.bpm, this.first, this.tempoMap, BEATS_PER_BAR);
    this.taps = [];
    this.edits = 0;
    this.onConfirmed = () => {};  // set by the project view
    this.onChange = () => {};     // called whenever bpm/offset/saved state changes        // bumps on every user change (so detection won't overwrite them)
    this.metronome = new Metronome(player, () => this.grid);

    timeline.overlays.push((g, v) => this._drawGrid(g, v));
    timeline.onShiftDrag = (dt, phase) => {
      if (phase === "start") this._dragFirst = this.first;
      else this.setFirst(this._dragFirst + dt);
    };
    this._bindUI();
  }

  get beat() { return 60 / this.bpm; }
  get bar() { return this.beat * BEATS_PER_BAR; }
  get dirty() {
    return !this.saved || this.saved.bpm !== this.bpm || this.saved.first !== this.first
      || (this.saved.tempo_map ?? null) !== this.tempoMap;
  }

  load(project, meta) {
    this.project = project;
    this.edits++;
    this.tempoMap = project.timing?.tempo_map ?? null;
    this.importError = "";
    this.detected = null;
    $("t-import-slot").value = "";
    this._renderDetected();
    if (project.timing) {
      this.bpm = project.timing.bpm;
      this.first = project.timing.first;
      this.saved = project.timing.confirmed ? project.timing : null;
      this._refresh();
      if (!this.tempoMap) this.detect({ apply: false });
    } else {
      // placeholder until detection finishes, then apply its result
      this.bpm = 120;
      this.first = meta.first_sound || 0;
      this.saved = null;
      this._refresh();
      this.detect({ apply: true });
    }
  }

  async importMaidata(file) {
    const id = this.project.id;
    const button = $("t-import");
    const edits = this.edits;
    button.disabled = true;
    this.importError = "";
    $("t-map-status").textContent = "Reading maidata timing…";
    try {
      const imported = await api.importTiming(id, file, $("t-import-slot").value);
      if (this.project?.id !== id || this.edits !== edits) return;
      this.edits++;
      this.bpm = imported.bpm;
      this.first = imported.first;
      this.tempoMap = imported.tempo_map;
    } catch (error) {
      if (this.project?.id === id) this.importError = error.message;
    } finally {
      button.disabled = false;
      this._refresh();
    }
  }

  /** Run (or fetch cached) detection. apply: also set BPM/offset from it. */
  async detect({ apply = true, force = false } = {}) {
    if (this.tempoMap) return;
    const pid = this.project.id;
    const editsBefore = this.edits;
    const btn = $("t-detect");
    this.detecting = true;
    btn.disabled = true;
    $("detect-info").textContent = "Detecting… (about 15 s for a 3-minute song, only the first time)";
    try {
      const d = await api.detectTiming(pid, force);
      if (this.project?.id !== pid) return;   // user switched projects meanwhile
      this.detected = d;
      // don't overwrite anything the user changed while detection was running
      if (apply && this.edits === editsBefore) { this.bpm = d.bpm; this.first = d.first; }
      this._renderDetected();
      this._refresh();
    } catch (e) {
      $("detect-info").textContent = "Detection failed: " + e.message;
    } finally {
      this.detecting = false;
      btn.disabled = !!this.tempoMap;
    }
  }

  _renderDetected() {
    const box = $("bpm-chips");
    const d = this.detected;
    if (!d) { box.replaceChildren(); if (!this.project) $("detect-info").textContent = ""; return; }
    const pct = (x) => `${Math.round((x ?? 0) * 100)}%`;
    // real songs score 0.5-0.7; beatless audio (drones, silence, ambient) well below
    const weak = (d.confidence.tempo ?? 0) < 0.4;
    $("detect-info").textContent = weak
      ? `⚠ No clear beat found (tempo ${pct(d.confidence.tempo)}). Best guess ${d.bpm} BPM; set the timing by hand.`
      : `Detected ${d.bpm} BPM, beat 1 at ${d.first.toFixed(4)} s · confidence: tempo ${pct(d.confidence.tempo)}, ` +
        `beat 1 ${pct(d.confidence.downbeat)}`;
    $("detect-info").classList.toggle("warn-text", weak);
    const label = document.createElement("span");
    label.className = "hint"; label.textContent = "BPM candidates:";
    const chips = d.candidates.map((c) => {
      const b = document.createElement("button");
      b.className = "chip";
      b.dataset.bpm = c.bpm;
      b.innerHTML = `${+c.bpm.toFixed(4)}<span class="rel">${c.relation === "chosen" ? "★" : c.relation}</span>`;
      b.onclick = () => this.setBpm(c.bpm);
      return b;
    });
    const reset = Object.assign(document.createElement("button"), { textContent: "Use detected values" });
    reset.onclick = () => {
      this.edits++;
      this.bpm = d.bpm;
      this.first = d.first;
      this._refresh();
    };
    box.replaceChildren(label, ...chips, reset);
  }

  // ------------------------------------------------------------ setters
  setBpm(bpm) {
    if (this.tempoMap || !isFinite(bpm) || bpm <= 10 || bpm > 1000) return;
    this.edits++;
    this.bpm = Math.round(bpm * 10000) / 10000;
    this._refresh();
  }

  setFirst(t) {
    if (!isFinite(t)) return;
    this.edits++;
    const dur = this.project?.duration ?? Infinity;
    if (this.tempoMap) {
      if (t >= dur) return;
    } else {
      // With constant timing, keep the anchor inside the song by wrapping bars.
      if (t < 0) t += Math.ceil(-t / this.bar) * this.bar;
      if (t >= dur) t -= Math.min(Math.floor(t / this.bar), 1 + Math.floor((t - dur) / this.bar)) * this.bar;
    }
    this.first = Math.round(t * 10000) / 10000;
    this._refresh();
  }

  nudge(sec) { this.setFirst(this.first + sec); }

  /** Make the playhead position a downbeat. */
  firstFromPlayhead() { this.setFirst(this.player.time); }

  tap() {
    if (this.tempoMap) return;
    const now = performance.now() / 1000;
    if (this.taps.length && now - this.taps[this.taps.length - 1] > 2) this.taps = [];
    this.taps.push(now);
    if (this.taps.length > 9) this.taps.shift();
    const n = this.taps.length;
    $("tap-info").textContent = n < 2 ? "tap…" : `${n} taps`;
    if (n >= 4) {
      const avg = (this.taps[n - 1] - this.taps[0]) / (n - 1);
      this.setBpm(Math.round(60 / avg * 100) / 100);
    }
  }

  async save() {
    const btn = $("btn-confirm");
    btn.disabled = true;
    try {
      const id = this.project.id;
      const edits = this.edits;
      const project = await api.putTiming(id, { bpm: this.bpm, first: this.first,
                                               confirmed: true, tempo_map: this.tempoMap });
      if (this.project?.id !== id) return;
      this.project = project;
      this.saved = project.timing;
      if (this.edits === edits) {
        this.bpm = this.saved.bpm;
        this.first = this.saved.first;
        this.tempoMap = this.saved.tempo_map ?? null;
      }
      this.onConfirmed(this.project);
    } catch (e) {
      alert("Couldn't save timing: " + e.message);
    } finally {
      btn.disabled = false;
      this._refresh();
    }
  }

  // ------------------------------------------------------------ UI
  _bindUI() {
    const bpm = $("t-bpm"), first = $("t-first");
    bpm.addEventListener("change", () => this.setBpm(parseFloat(bpm.value)));
    first.addEventListener("change", () => this.setFirst(parseFloat(first.value)));
    $("t-x2").onclick = () => this.setBpm(this.bpm * 2);
    $("t-half").onclick = () => this.setBpm(this.bpm / 2);
    for (const btn of document.querySelectorAll("[data-nudge]")) {
      btn.onclick = () => this.nudge(parseFloat(btn.dataset.nudge) / 1000);
    }
    $("t-here").onclick = () => this.firstFromPlayhead();
    $("t-beat-prev").onclick = () => this.nudge(-this.beat);
    $("t-beat-next").onclick = () => this.nudge(this.beat);
    $("t-detect").onclick = () => this.detect({ apply: true, force: true });
    const maidata = $("t-maidata");
    $("t-import").onclick = () => maidata.click();
    maidata.onchange = () => {
      const file = maidata.files[0];
      maidata.value = "";
      if (file) this.importMaidata(file);
    };
    $("t-constant").onclick = () => {
      this.edits++;
      this.tempoMap = null;
      this.importError = "";
      this.bpm = this.bpm > 10 ? this.bpm : 120;
      this.setFirst(this.first);
    };
    $("t-tap").onclick = () => this.tap();
    $("t-metro").onchange = (e) => this.metronome.setEnabled(e.target.checked);
    $("t-metro-vol").oninput = (e) => { this.metronome.volume = +e.target.value; };
    $("t-speed").onchange = (e) => this.player.setRate(parseFloat(e.target.value));
    $("btn-confirm").onclick = () => this.save();

    document.addEventListener("keydown", (e) => {
      if ($("view-project").hidden || e.target.tagName === "INPUT" && e.target.type !== "checkbox"
          && e.target.type !== "range") return;
      if (e.ctrlKey || e.metaKey || e.altKey) return;
      const k = e.key.toLowerCase();
      if (k === "m") { const c = $("t-metro"); c.checked = !c.checked; c.onchange({ target: c }); }
      else if (k === "t") this.tap();
      else if (k === "o") this.firstFromPlayhead();
      else if (e.key === ",") this.nudge(-this.beat);
      else if (e.key === ".") this.nudge(this.beat);
      else if (e.key === "[" || e.key === "{") this.nudge(e.shiftKey ? -0.01 : -0.001);
      else if (e.key === "]" || e.key === "}") this.nudge(e.shiftKey ? 0.01 : 0.001);
      else return;
      e.preventDefault();
    });
  }

  _refresh() {
    const bpm = $("t-bpm"), first = $("t-first");
    if (document.activeElement !== bpm) bpm.value = this.bpm;
    if (document.activeElement !== first) first.value = this.first.toFixed(4);
    const st = $("t-status");
    if (this.saved && !this.dirty) {
      st.textContent = "✓ confirmed"; st.className = "status ok";
    } else {
      st.textContent = this.saved ? "● unsaved changes" : "● not confirmed"; st.className = "status warn";
    }
    for (const c of document.querySelectorAll("#bpm-chips .chip")) {
      c.classList.toggle("active", Math.abs(+c.dataset.bpm - this.bpm) < 1e-3);
    }
    this.grid = tempoGrid(this.bpm, this.first, this.tempoMap, BEATS_PER_BAR);
    const imported = !!this.tempoMap;
    if (imported) first.removeAttribute("min");
    else first.min = "0";
    for (const id of ["t-bpm", "t-x2", "t-half", "t-tap"]) $(id).disabled = imported;
    $("t-detect").disabled = imported || !!this.detecting;
    $("bpm-chips").hidden = imported;
    $("detect-info").hidden = imported;
    $("t-constant").hidden = !imported;
    $("t-map-status").textContent = this.importError || (imported && this.dirty
      ? "Review the beat grid and confirm timing to use this map." : "");
    const changes = this.tempoMap ? this.tempoMap.length - 1 : 0;
    $("timing-summary").textContent = imported
      ? `Initial BPM ${this.bpm} · ${changes} tempo change${changes === 1 ? "" : "s"} · chart starts at ${fmtTime(this.first)}`
      : `BPM ${this.bpm} · beat ${(this.beat * 1000).toFixed(1)} ms · bar ${(this.bar * 1000).toFixed(1)} ms · ` +
        `downbeat at ${fmtTime(this.first)}`;
    this.onChange();
    this.tl.draw();
  }

  _drawGrid(g, { w, h, rulerH, tl }) {
    const t0 = Math.max(0, tl.start), t1 = Math.min(tl.duration, tl.start + tl.viewSec);
    g.font = "11px ui-monospace, Consolas, monospace";
    g.textBaseline = "top";
    for (const { time, beat, isBeat, isBar, pxBeat } of this.grid.lines(t0, t1, tl.pxPerSec)) {
      if (pxBeat * BEATS_PER_BAR < 6) continue;
      const x = Math.round(tl.timeToX(time)) + 0.5;
      if (!isBeat && pxBeat < 40) continue;
      if (!isBar && pxBeat < 8) continue;
      g.strokeStyle = isBar ? "#ff4f86" : isBeat ? "#ffffffb0" : "#ffffff40";
      g.lineWidth = isBar ? 2 : 1;
      g.beginPath(); g.moveTo(x, rulerH); g.lineTo(x, h); g.stroke();
      if (isBar) {
        // bar number tag just under the ruler
        const label = String(Math.floor(beat / BEATS_PER_BAR) + 1);
        const tw = g.measureText(label).width + 6;
        g.fillStyle = "#ff4f86";
        g.fillRect(x, rulerH, tw, 14);
        g.fillStyle = "#0d0e11";
        g.fillText(label, x + 3, rulerH + 1);
      }
    }
    for (const marker of this.grid.markers) {
      if (marker.time < t0 || marker.time > t1) continue;
      const x = Math.round(tl.timeToX(marker.time)) + 0.5;
      g.fillStyle = g.strokeStyle = "#ffc675";
      g.lineWidth = 1;
      g.beginPath(); g.moveTo(x, rulerH); g.lineTo(x, h); g.stroke();
      g.fillText(`${marker.bpm} BPM`, x + 3, rulerH + 15);
    }
    g.lineWidth = 1;
  }
}