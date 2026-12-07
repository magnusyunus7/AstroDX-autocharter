// Timing controls: BPM, offset (time of a downbeat), beat grid drawing,
// metronome, playback speed, tap tempo, and saving to the project.
//
// With a tempo map, first is the audio time of chart beat zero.

import { api, fmtTime } from "./api.js";
import { Metronome } from "./metronome.js";
import { beatNumber, tempoGrid } from "./tempo-grid.js";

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
    this.reviewGrid = null;
    this.grid = tempoGrid(this.bpm, this.first, this.tempoMap, BEATS_PER_BAR);
    this.taps = [];
    this.edits = 0;
    this.onConfirmed = () => {};  // set by the project view
    this.onChange = () => {};     // called whenever bpm/offset/saved state changes        // bumps on every user change (so detection won't overwrite them)
    this.metronome = new Metronome(player, () => this.playbackGrid);

    timeline.overlays.push((g, v) => this._drawGrid(g, v));
    timeline.onShiftDrag = (dt, phase) => {
      if (phase === "start") this._dragFirst = this.first;
      else this.setFirst(this._dragFirst + dt);
    };
    this._bindUI();
  }

  get playbackGrid() { return this.reviewGrid ?? this.grid; }

  setReviewedTiming(timing) {
    const previousKey = this.playbackGrid.key;
    this.reviewGrid = timing ? tempoGrid(timing.bpm, timing.first, timing.tempo_map, BEATS_PER_BAR) : null;
    if (this.playbackGrid.key !== previousKey) this.metronome.clearPending();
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
    this.markerError = "";
    this._resetTempoForm();
    this.scanRequest = null;
    $("t-scan-tempo").disabled = false;
    $("t-scan-status").textContent = "";
    $("t-scan-results").replaceChildren();
    this.clearTempoReview();
    this.passageRequest = null;
    $("t-passage-form").reset();
    $("t-passage-status").textContent = "";
    $("t-passage-candidates").replaceChildren();
    $("t-passage-run").disabled = false;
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
      this.markerError = "";
      this._resetTempoForm();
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

  async scanTempoChanges() {
    const status = $("t-scan-status");
    const results = $("t-scan-results");
    const button = $("t-scan-tempo");
    const request = {};
    this.scanRequest = request;
    button.disabled = true;
    status.textContent = "Scanning the song…";
    results.replaceChildren();
    this.clearTempoReview();
    this.tl.draw();
    try {
      const { suggestions } = await api.suggestTempoChanges(this.project.id);
      if (this.scanRequest !== request) return;
      status.textContent = suggestions.length
        ? "Review a range by ear and choose the chart beat where the new BPM begins."
        : "No sustained tempo changes found.";
      for (const change of suggestions) {
        const review = document.createElement("button");
        review.type = "button";
        review.className = "chip";
        review.setAttribute("aria-pressed", "false");
        const span = fmtTime(change.start).slice(0, -2) + "–" + fmtTime(change.end).slice(0, -2);
        review.textContent = `Review ${span} · ${change.before_bpm} → ${change.after_bpm} BPM`;
        review.onclick = () => {
          this.clearTempoReview();
          this.reviewButton = review;
          review.classList.add("active");
          review.setAttribute("aria-pressed", "true");
          this.tl.highlightedRange = change;
          $("t-scan-review").hidden = false;
          this.seekTempoReview(change.start);
          const field = $("t-marker-bpm");
          field.value = change.after_bpm;
          field.focus();
        };
        results.append(review);
      }
    } catch (error) {
      if (this.scanRequest === request) status.textContent = error.message;
    } finally {
      if (this.scanRequest === request) button.disabled = false;
    }
  }

  seekTempoReview(time) {
    const { start, end } = this.tl.highlightedRange;
    this.tl.fitRange(start, end);
    this.player.seek(time);
  }

  clearTempoReview() {
    this.reviewButton?.classList.remove("active");
    this.reviewButton?.setAttribute("aria-pressed", "false");
    this.reviewButton = null;
    this.tl.highlightedRange = null;
    $("t-scan-review").hidden = true;
  }

  async measurePassage() {
    const start = $("t-passage-start").valueAsNumber;
    const end = $("t-passage-end").valueAsNumber;
    const status = $("t-passage-status");
    const results = $("t-passage-candidates");
    const button = $("t-passage-run");
    results.replaceChildren();
    if (!(start >= 0 && end - start >= 5 && end <= this.project.duration)) {
      status.textContent = "Choose a passage of at least 5 seconds inside the song.";
      return;
    }
    const request = {};
    this.passageRequest = request;
    button.disabled = true;
    status.textContent = "Measuring BPM…";
    try {
      const measured = await api.detectPassageTempo(this.project.id, start, end);
      if (this.passageRequest !== request) return;
      const usedRange = fmtTime(measured.start) + "–" + fmtTime(measured.end);
      const estimate = measured.confidence < 0.4 ? "Weak estimate" : "Suggested tempo";
      status.textContent = `${usedRange} · ${estimate} ${measured.bpm} BPM`;
      results.replaceChildren(...measured.candidates.map((candidate) => {
        const pick = document.createElement("button");
        pick.type = "button";
        pick.className = "chip";
        pick.textContent = candidate.bpm + " BPM";
        pick.onclick = () => {
          const field = $("t-marker-bpm");
          field.value = candidate.bpm;
          field.focus();
        };
        return pick;
      }));
    } catch (error) {
      if (this.passageRequest === request) status.textContent = error.message;
    } finally {
      if (this.passageRequest === request) button.disabled = false;
    }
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
      // When dragging past the audio end, keep the equivalent downbeat in range.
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

  setTempoMarker(value, bpm) {
    const beat = value.trim();
    const position = beatNumber(beat);
    const valid = /^(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+|[0-9]+\/[1-9][0-9]*)$/.test(beat);
    if (!valid || !Number.isFinite(position) || !Number.isFinite(bpm) || bpm <= 0 || bpm > 1000) {
      this.markerError = "Enter a chart beat of 0 or greater and a BPM above 0 and at most 1000.";
      this._refresh();
      return;
    }
    const points = this.tempoMap ?? [{ beat: "0", bpm: this.bpm }];
    const existing = points.find(point => beatNumber(point.beat) === position);
    const moved = this.editingTempoBeat !== null && position !== this.editingTempoBeat;
    if (moved && existing) {
      this.markerError = "A tempo change already exists at that beat.";
      this._refresh();
      return;
    }
    if (existing?.bpm === bpm) {
      this.markerError = "";
      this._resetTempoForm();
      this._refresh();
      return;
    }
    const marker = { beat: position === 0 ? "0" : beat, bpm };
    const map = [...points.filter(point => point !== existing && beatNumber(point.beat) !== this.editingTempoBeat), marker]
      .sort((a, b) => beatNumber(a.beat) - beatNumber(b.beat));
    const grid = tempoGrid(map[0].bpm, this.first, map, BEATS_PER_BAR);
    const entry = grid.markers.find(point => point.beat === position);
    if (map.length > 2000 || (entry && (!Number.isFinite(entry.time) || entry.time >= this.project.duration))) {
      this.markerError = map.length > 2000 ? "A project supports up to 2000 tempo markers."
        : "Place the tempo change before the end of the song.";
      this._refresh();
      return;
    }
    this._updateTempoMap(map);
  }

  _resetTempoForm() {
    this.editingTempoBeat = null;
    $("t-marker-beat").value = "";
    $("t-marker-bpm").value = "";
  }

  _updateTempoMap(map) {
    this.edits++;
    this.markerError = "";
    this.importError = "";
    this._resetTempoForm();
    this.bpm = map[0].bpm;
    this.tempoMap = map.length > 1 || this.bpm <= 10 ? map : null;
    this._refresh();
  }

  _renderTempoMarkers() {
    const list = $("t-marker-list");
    const items = (this.tempoMap ?? []).slice(1).map((point, i) => {
      const item = document.createElement("li");
      const label = document.createElement("span");
      const marker = this.grid.markers[i];
      label.textContent = `Beat ${point.beat} · ${point.bpm} BPM · ${fmtTime(marker.time)}`;
      const edit = Object.assign(document.createElement("button"), { type: "button", textContent: "Edit" });
      edit.setAttribute("aria-label", `Edit tempo change at beat ${point.beat}`);
      edit.onclick = () => {
        this.editingTempoBeat = beatNumber(point.beat);
        $("t-marker-beat").value = point.beat;
        $("t-marker-bpm").value = point.bpm;
        $("t-marker-bpm").focus();
      };
      const remove = Object.assign(document.createElement("button"), { type: "button", textContent: "Remove" });
      remove.setAttribute("aria-label", `Remove tempo change at beat ${point.beat}`);
      remove.onclick = () => this._updateTempoMap(this.tempoMap.filter(entry => entry !== point));
      item.append(label, edit, remove);
      return item;
    });
    list.replaceChildren(...items);
    $("t-marker-status").textContent = this.markerError;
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
    $("t-tempo-form").onsubmit = (event) => {
      event.preventDefault();
      this.setTempoMarker($("t-marker-beat").value, Number($("t-marker-bpm").value));
    };
    $("t-scan-tempo").onclick = () => this.scanTempoChanges();
    $("t-scan-start").onclick = () => this.seekTempoReview(this.tl.highlightedRange.start);
    $("t-scan-end").onclick = () => this.seekTempoReview(this.tl.highlightedRange.end);
    $("t-scan-clear").onclick = () => {
      this.reviewButton?.focus();
      this.clearTempoReview();
      this.tl.draw();
    };
    $("t-passage-form").onsubmit = (event) => {
      event.preventDefault();
      this.measurePassage();
    };
    for (const button of document.querySelectorAll("[data-tempo-playhead]")) {
      button.onclick = () => {
        const at = Math.max(0, Math.min(this.player.time, this.project.duration));
        $("t-passage-" + button.dataset.tempoPlayhead).value = at.toFixed(3);
      };
    }
    $("t-marker-here").onclick = () => {
      const current = this.grid.position(this.player.time);
      const subdivision = Number($("t-marker-snap").value);
      const steps = Math.max(0, Math.round(current.beat * subdivision));
      $("t-marker-beat").value = steps % subdivision === 0
        ? String(steps / subdivision)
        : `${steps}/${subdivision}`;
      if (!$("t-marker-bpm").value) $("t-marker-bpm").value = current.bpm;
      $("t-marker-bpm").focus();
    };
    $("t-constant").onclick = () => {
      this.edits++;
      this.tempoMap = null;
      this.importError = "";
      this.markerError = "";
      this._resetTempoForm();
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
    const mapped = !!this.tempoMap;
    for (const id of ["t-bpm", "t-x2", "t-half", "t-tap"]) $(id).disabled = mapped;
    $("t-detect").disabled = mapped || !!this.detecting;
    $("bpm-chips").hidden = mapped;
    $("detect-info").hidden = mapped;
    $("t-constant").hidden = !mapped;
    this._renderTempoMarkers();
    $("t-map-status").textContent = this.importError || (mapped && this.dirty
      ? "Review the beat grid and confirm timing to use this map." : "");
    const changes = this.tempoMap ? this.tempoMap.length - 1 : 0;
    $("timing-summary").textContent = mapped
      ? `Initial BPM ${this.bpm} · ${changes} tempo change${changes === 1 ? "" : "s"} · chart starts at ${fmtTime(this.first)}`
      : `BPM ${this.bpm} · beat ${(this.beat * 1000).toFixed(1)} ms · bar ${(this.bar * 1000).toFixed(1)} ms · ` +
        `downbeat at ${fmtTime(this.first)}`;
    this.onChange();
    this.tl.draw();
  }

  _drawGrid(g, { w, h, rulerH, tl }) {
    const t0 = Math.max(0, tl.start), t1 = Math.min(tl.duration, tl.start + tl.viewSec);
    const grid = this.playbackGrid;
    g.font = "11px ui-monospace, Consolas, monospace";
    g.textBaseline = "top";
    for (const { time, beat, isBeat, isBar, pxBeat } of grid.lines(t0, t1, tl.pxPerSec)) {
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
    for (const marker of grid.markers) {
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
