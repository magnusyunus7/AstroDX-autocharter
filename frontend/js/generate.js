// Generate panel: level / difficulty, Generate / Reroll / Export, the
// generated notes drawn as a lane in the music bar, and hit sounds on
// playback (scheduled on the audio clock, like the metronome).

import { api, fmtTime } from "./api.js";
import { PlayabilityPanel } from "./playability.js";

const $ = (id) => document.getElementById(id);
const LOOKAHEAD = 0.12;
const LANE_H = 16;

export class GeneratePanel {
  constructor(player, timeline, timing, sections) {
    this.sections = sections;
    this.player = player;
    this.tl = timeline;
    this.timing = timing;
    this.project = null;
    this.result = null;
    this.reviewPreview = null;
    this.previewRequest = null;
    this.seed = null;
    this.generationAttempt = 0;
    this.densityRanges = [];
    this.feedback = [];
    this.setup = null;
    this.engines = null;
    this.playability = new PlayabilityPanel(player, timeline);
    this.showNotes = true;
    this.hitSounds = false;
    this.hitVolume = 0.5;
    this._epoch = -1;
    this._lastCt = 0;
    this._pending = [];
    timeline.overlays.push((g, v) => this._draw(g, v));
    setInterval(() => this._tick(), 25);

    $("g-generate").onclick = () => this.generate();
    $("g-reroll").onclick = () => this.generate({ reroll: true });
    $("g-review-save").onclick = () => this.saveFeedback();
    $("g-close-draft-preview").onclick = () => this._closeDraftPreview();
    $("g-timing-method").onchange = () => this._showSetup();
    $("g-festival").onchange = () => this._showSetup();
    $("g-engine").onchange = () => this._showSetup();
    $("g-pacing-form").onsubmit = (event) => { event.preventDefault(); this.addDensityRange(); };
    for (const button of document.querySelectorAll("[data-pacing-playhead]")) {
      button.onclick = () => {
        const end = Math.floor((this.project?.duration ?? 0) * 1000) / 1000;
        $(button.dataset.pacingPlayhead).value = Math.min(end, Math.max(0, this.player.time)).toFixed(3);
      };
    }
    $("show-notes").onchange = (e) => { this.showNotes = e.target.checked; this.tl.draw(); };
    $("hit-sounds").onchange = (e) => { this.hitSounds = e.target.checked; if (!this.hitSounds) this._cancel(); };
  }

  async load(project) {
    this.project = project;
    this.result = null;
    this._closeDraftPreview();
    this.seed = null;
    this.densityRanges = [];
    $("g-pacing-form").reset();
    this._renderDensityRanges();
    this._info("");
    $("g-engine").value = "composer";
    $("g-timing-method").value = "auto";
    $("g-festival").checked = false;
    $("g-slide-patterns").checked = false;
    $("g-review-note").value = "";
    $("g-review-status").textContent = "";
    $("g-review-save").disabled = false;
    this.feedbackSave = null;
    this.feedbackAudioReady = false;
    this.feedback = [];
    $("g-feedback").open = false;
    this._renderFeedback("");
    this._loadFeedback();
    this._showSetup();
    this._loadSetup();
    try {
      const last = await api.lastGenerated(project.id);        // null: nothing generated yet
      if (last && this.project === project) {
        this.result = last;
        this.seed = last.seed;
        this.densityRanges = last.density_ranges ?? [];
        this._renderDensityRanges();
        $("g-level").value = last.level;
        $("g-slot").value = String(last.slot);
        $("g-engine").value = last.engine ?? "composer";
        $("g-timing-method").value = last.timing_method ?? "auto";
        $("g-festival").checked = !!last.festival;
        $("g-slide-patterns").checked = !!last.slide_patterns;
        this._summary();
        this._renderFeedback();
        this._showSetup();
      }
    } catch (e) { console.warn(e); }
    this.sync();
    this.tl.draw();
  }

  async _loadSetup() {
    try {
      [this.setup, this.engines] = await Promise.all([api.generationSetup(), api.engines()]);
      this._showSetup();
    } catch (error) {
      console.warn(error);
    }
  }

  _showSetup() {
    const setup = this.setup;
    const festival = $("g-festival").checked;
    const method = $("g-timing-method").value;
    const engine = this.engines?.autochart;
    const autochart = $("g-engine").value === "autochart";
    for (const id of ["g-timing-method", "g-festival", "g-slide-patterns"]) $(id).disabled = autochart;
    let message = "";
    if (autochart && engine && !engine.ready) {
      message = "Autochart needs a pattern library built from your own charts. See docs/ENGINE.md.";
    } else if (autochart) {
      message = "Autochart makes levels 13 to 15 at one constant BPM. Sections and phrase pacing apply to the composer.";
    } else if (setup && !setup.composer_installed) {
      message = "Install the composer with python -m pip install -r requirements.txt from the repository root.";
    } else if (setup && festival && !setup.festival_library) {
      message = "Build the Festival slide motif library before using Festival slides.";
    } else if (setup && method === "trained" && !setup.trained_timing) {
      message = "Choose Automatic or Audio rules to generate without a trained timing model.";
    }
    const status = $("g-setup");
    status.textContent = message;
    status.hidden = !message;
  }

  audioReady() {
    this.feedbackAudioReady = true;
    this._renderFeedback();
  }

  useConfirmedTiming(project) {
    const changed = JSON.stringify(this.project?.timing) !== JSON.stringify(project.timing);
    this.project = project;
    if (changed && this.result) {
      this.result = null;
      this.seed = null;
      $("g-review-status").textContent = "";
      this._renderFeedback();
      this._info("Timing changed. Generate a new chart.");
      this._cancel();
      this.tl.draw();
    }
    this.sync();
    if (!this.result) this._restoreDraft(project);
  }

  async _restoreDraft(project) {
    const attempt = this.generationAttempt;
    try {
      const draft = await api.lastGenerated(project.id);
      if (!draft || this.project !== project || this.generationAttempt !== attempt || this.result) return;
      this.result = draft;
      this.seed = draft.seed;
      this._summary();
      this._renderFeedback();
      this.sync();
      this.tl.draw();
    } catch (error) {
      console.warn(error);
    }
  }

  /** Enable controls only with confirmed, unchanged timing. */
  sync() {
    const ok = !!this.project?.timing?.confirmed && !this.timing.dirty;
    $("g-generate").disabled = !ok;
    $("g-reroll").disabled = !ok || !this.result;
    $("g-export").textContent = this.reviewPreview ? "Export current ADX" : "Export ADX";
    $("g-export").classList.toggle("disabled", !this.result);
    if (this.result) $("g-export").href = api.exportUrl(this.project.id);
    else $("g-export").removeAttribute("href");
    const review = !!this.result?.draft_id && !this.reviewPreview;
    $("g-review-tools").hidden = !review;
    if (review) {
      $("g-report").href = api.generationReportUrl(this.project.id);
      $("g-watch").href = api.playerUrl(this.project.id);
    }
    this.playability.show(this.project, this.result);
    if (!ok && !this.result) this._info("Confirm the timing to generate a chart.");
  }

  addDensityRange() {
    const value = (name) => $("g-pacing-" + name).valueAsNumber;
    const start = value("start"), end = value("end");
    const begin = value("begin") / 100, finish = value("finish") / 100;
    if (!(0 <= start && start < end && end <= this.project.duration)) {
      $("g-pacing-status").textContent = "Enter a start and a later end inside the song.";
      return;
    }
    this.densityRanges.push({ start, end, begin, finish });
    this._renderDensityRanges("Generate to apply the new range.");
  }

  _renderDensityRanges(status = "") {
    const rows = this.densityRanges.map(({ start, end, begin, finish }, index) => {
      const row = document.createElement("li");
      const label = document.createElement("span");
      const density = (x) => Math.round(100 * x) + "%";
      label.textContent = fmtTime(start) + "–" + fmtTime(end) + " · " +
        (begin === finish ? density(begin) : density(begin) + " → " + density(finish));
      const remove = document.createElement("button");
      remove.type = "button";
      remove.className = "small-btn";
      remove.textContent = "Remove";
      remove.setAttribute("aria-label", "Remove density range starting at " + fmtTime(start));
      remove.onclick = () => {
        this.densityRanges.splice(index, 1);
        this._renderDensityRanges("Generate to apply this change.");
      };
      row.append(label, remove);
      return row;
    });
    $("g-pacing-list").replaceChildren(...rows);
    $("g-pacing-status").textContent = status;
  }

  async generate({ reroll = false } = {}) {
    this.generationAttempt++;
    const p = this.timing.project ?? this.project;
    this.project = p;
    const level = $("g-level").value, slot = +$("g-slot").value;
    const timing_method = $("g-timing-method").value;
    const engine = $("g-engine").value, autochart = engine === "autochart";
    const festival = !autochart && $("g-festival").checked;
    const slide_patterns = !autochart && $("g-slide-patterns").checked;
    const seed = reroll ? (this.seed ?? 0) + 1 : null;
    $("g-generate").disabled = $("g-reroll").disabled = true;
    this._info(autochart ? "Autochart is working… this can take a few minutes." : this.sections.pacing ? "Generating by sections… this can take a few minutes." : "Generating…");
    try {
      const density_ranges = autochart ? [] : this.densityRanges.slice();
      const use_sections = !autochart && this.sections.pacing;
      const next = await api.generate(p.id, { engine, level, slot, seed, festival, slide_patterns, density_ranges, timing_method, use_sections });
      if (this.project !== p) return;
      this.result = next;
      this.seed = next.seed;
      this._closeDraftPreview();
      if (autochart || JSON.stringify(this.densityRanges) === JSON.stringify(density_ranges)) this._renderDensityRanges();
      $("g-review-status").textContent = "";
      this._summary();
      this._renderFeedback();
    } catch (e) {
      if (this.project?.id === p.id) {
        this._info("Generation failed: " + e.message, "bad-text");
        this._loadSetup();
      }
    } finally {
      if (this.project?.id === p.id) {
        this.sync();
        this._cancel();
        this.tl.draw();
      }
    }
  }

  async _loadFeedback() {
    const request = {};
    this.feedbackRequest = request;
    try {
      const notes = await api.generationFeedback(this.project.id);
      if (this.feedbackRequest !== request) return;
      this.feedback = notes;
      this._renderFeedback("");
    } catch (error) {
      if (this.feedbackRequest === request) this._renderFeedback("Could not load playtest notes. " + error.message);
    }
  }

  _renderFeedback(message = $("g-feedback-status").textContent) {
    $("g-feedback").hidden = !this.feedback.length && !message;
    $("g-feedback-status").textContent = message;
    const current = this.result?.draft_id;
    const rows = this.feedback.map((entry) => {
      const row = document.createElement("li");
      const jump = document.createElement("button");
      jump.type = "button";
      jump.className = "small-btn";
      jump.disabled = !this.feedbackAudioReady;
      jump.textContent = fmtTime(entry.seconds);
      jump.setAttribute("aria-label", "Jump to " + jump.textContent);
      jump.onclick = () => {
        this.tl.centerOn(entry.seconds);
        this.player.seek(entry.seconds);
      };
      const draft = document.createElement("span");
      draft.className = "small hint";
      const slot = { 4: "Expert", 5: "Master", 6: "Re:Master" }[entry.slot] ?? "Slot " + entry.slot;
      draft.textContent = ` · Lv ${entry.level} ${slot} · Seed ${entry.seed} · Draft ${entry.draft_id.slice(0, 8)}` +
        (entry.draft_id === current ? " · Current draft" : "");
      const note = document.createElement("p");
      note.textContent = entry.note;
      row.append(jump, draft);
      if (entry.draft_available) {
        if (entry.draft_id !== current) {
          const preview = document.createElement("button");
          preview.type = "button";
          preview.className = "small-btn";
          preview.disabled = !this.feedbackAudioReady;
          preview.textContent = "Preview draft";
          preview.onclick = () => this._previewReviewed(entry);
          row.append(" · ", preview);
        }
        const download = document.createElement("a");
        download.className = "small";
        download.href = api.reviewedDraftUrl(this.project.id, entry.draft_id);
        download.download = "";
        download.textContent = "Download draft";
        download.setAttribute("aria-label", `Download draft ${entry.draft_id.slice(0, 8)}`);
        row.append(" · ", download);
      }
      row.append(note);
      return row;
    });
    $("g-feedback-list").replaceChildren(...rows);
  }

  async _previewReviewed(entry) {
    const request = {};
    this.previewRequest = request;
    const status = $("g-draft-preview-status");
    $("g-draft-preview").hidden = false;
    status.textContent = "Loading reviewed draft…";
    try {
      const preview = await api.reviewedDraft(this.project.id, entry.draft_id);
      if (this.previewRequest !== request) return;
      this.reviewPreview = preview;
      this.timing.setReviewedTiming(preview.timing);
      const bpmLabel = (preview.timing.tempo_map ? "Starts at " : "") + preview.timing.bpm + " BPM";
      status.textContent = `Reviewed chart preview · Lv ${preview.level} · Seed ${preview.seed} · Draft ${preview.draft_id.slice(0, 8)} · ${bpmLabel}`;
      this._cancel();
      this.sync();
      this.tl.centerOn(entry.seconds);
      this.player.seek(entry.seconds);
    } catch (error) {
      if (this.previewRequest === request) status.textContent = error.message;
    }
  }

  _closeDraftPreview() {
    this.previewRequest = null;
    this.reviewPreview = null;
    this.timing.setReviewedTiming(null);
    $("g-draft-preview").hidden = true;
    this._cancel();
    this.sync();
    this.tl.draw();
  }

  async saveFeedback() {
    const input = $("g-review-note");
    const status = $("g-review-status");
    const button = $("g-review-save");
    const note = input.value.trim();
    if (this.reviewPreview) return;
    if (!this.result?.draft_id || !note) {
      status.textContent = "Enter a playtest note first.";
      return;
    }
    const project = this.project;
    const draft_id = this.result.draft_id;
    const seconds = Math.max(0, Math.min(project.duration, this.player.time || 0));
    const request = {};
    this.feedbackSave = request;
    button.disabled = true;
    try {
      const saved = await api.saveGenerationFeedback(project.id, { draft_id, seconds, note });
      if (this.feedbackSave !== request) return;
      if (input.value.trim() === note && this.result?.draft_id === draft_id) input.value = "";
      status.textContent = "Saved at " + fmtTime(saved.seconds);
      this._loadFeedback();
    } catch (e) {
      if (this.feedbackSave === request) status.textContent = e.message;
    } finally {
      if (this.feedbackSave === request) button.disabled = false;
    }
  }

  _summary() {
    const s = this.result.stats, t = this.result.targets;
    const report = this.result.report;
    if (report) {
      const notes = `${s.notes} notes · ${s.nps.toFixed(1)} notes/s`;
      const types = `${report.note_types.hold || 0} holds · ${report.note_types.slide || 0} slides`;
      const touches = report.note_types.touch ? ` · ${report.note_types.touch} touches` : "";
      const chains = this.result.festival ? " · " + (report.festival_slides || 0) + " festival slides" : "";
      if (report.engine === "autochart") {
        const from = report.borrowed_from?.length ? " · borrows from " + report.borrowed_from.slice(0, 3).join(", ") : "";
        this._info(`Lv ${this.result.level} · ${notes} · ${types}${touches} · autochart${from}`, "ok-text");
        return;
      }
      const candidates = report.candidates.filter((candidate) => !candidate.error).length;
      const warning = report.level_in_training_range === false ? " · level outside the timing model’s training range" : "";
      const method = report.timing_method === "audio_rules" ? " · audio rules" :
        report.timing_method === "trained" ? " · trained timing" : "";
      const fallback = {
        outside_training_range: " (level outside model range)",
        model_pacing: " (model pacing differed substantially)",
      }[report.timing_fallback] ?? "";
      const paced = this.result.sections === "yours" ? " · paced by your sections"
        : this.result.sections === "draft" ? " · paced by the draft sections" : "";
      this._info(`Lv ${this.result.level} · ${notes} · ${types}${touches}${chains} · ${candidates} checked drafts${method}${fallback}${warning}${paced}`, "ok-text");
      return;
    }
    const slotName = { 4: "Expert", 5: "Master", 6: "Re:Master" }[this.result.slot];
    const pct = (v) => (v ?? 0).toFixed(0) + "%";
    this._info(`${slotName} ${this.result.level} · ${s.notes} notes · ${s.nps.toFixed(1)} notes/s ` +
      `(target ${t.nps}) · busiest 4 s ${s.peak_nps.toFixed(1)} (${t.peak_nps}) · EACH ${pct(s.each_pct)} ` +
      `· holds ${pct(s.hold_pct)} · slides ${(s.slide_pm ?? 0).toFixed(0)}/min · touch ${pct(s.touch_pct)} ` +
      `· BREAK ${pct(s.break_pct)} · longest stream ${s.longest_stream} · seed ${this.result.seed}`, "ok-text");
  }

  _info(text, cls) {
    const el = $("g-info");
    el.textContent = text;
    el.className = "small " + (cls || "hint");
  }

  // ------------------------------------------------------------ notes lane
  _draw(g, { w, h, tl }) {
    const chart = this.reviewPreview ?? this.result;
    if (!chart || !this.showNotes) return;
    const y0 = h - LANE_H - 4;                       // lane at the bottom of the waveform
    g.fillStyle = "#0d0e11cc";
    g.fillRect(0, y0 - 2, w, LANE_H + 4);
    g.font = "10px ui-monospace, Consolas, monospace";
    g.textBaseline = "middle";
    g.fillStyle = "#ff8ad8";
    g.fillText(this.reviewPreview ? "reviewed" : "chart", 4, y0 + LANE_H / 2);
    const t0 = tl.start, t1 = tl.start + tl.viewSec;
    for (const n of chart.notes) {
      const end = n.end ?? n.t;
      if (end < t0 - 0.1 || n.t > t1 + 0.1) continue;
      const x = Math.round(tl.timeToX(n.t));
      const kinds = n.kinds ?? ["tap"];
      const each = n.buttons.length > 1;
      const color = n.break ? "#ffab40" : kinds.includes("slide") ? "#5ec8ff"
        : kinds.includes("touch") ? "#9dff8a" : each ? "#ffe066" : "#ff8ad8";
      g.fillStyle = color;
      // holds / slides: a thin bar for as long as the hand is busy
      if (end > n.t + 0.01) {
        const x1 = Math.round(tl.timeToX(end));
        g.globalAlpha = 0.55;
        g.fillRect(x, y0 + LANE_H * 0.35, Math.max(1, x1 - x), kinds.includes("slide") ? 3 : 5);
        g.globalAlpha = 1;
      }
      const hh = each ? LANE_H : LANE_H * 0.65;
      g.fillRect(x - 1, y0 + LANE_H - hh, 3, hh);
    }
  }

  // ------------------------------------------------------------ hit sounds
  _cancel() {
    const now = this.player.ctx?.currentTime ?? 0;
    for (const o of this._pending) { try { o.stop(now); } catch {} }
    this._pending = [];
    this._lastCt = 0;
  }

  _tick() {
    const p = this.player;
    const chart = this.reviewPreview ?? this.result;
    if (!this.hitSounds || !chart || !p.playing || !p.ctx) return;
    if (p.epoch !== this._epoch) { this._cancel(); this._epoch = p.epoch; }
    const now = p.ctx.currentTime, horizon = now + LOOKAHEAD;
    const tNow = p.scheduledTime;
    const notes = chart.notes;
    let lo = 0, hi = notes.length;                    // first note at/after tNow
    while (lo < hi) { const m = (lo + hi) >> 1; if (notes[m].t < tNow - 0.01) lo = m + 1; else hi = m; }
    this._pending = this._pending.filter((o) => o._end > now);
    for (let i = lo; i < notes.length; i++) {
      const ct = p.ctxTimeAt(notes[i].t);
      if (ct > horizon) break;
      if (ct < now - 0.002 || ct <= this._lastCt + 1e-4) continue;
      this._hit(ct, notes[i].buttons.length > 1 || notes[i].break);
      this._lastCt = ct;
    }
  }

  _hit(when, strong) {
    // short filtered noise burst: a "tap" sound that sits on top of the music
    const ctx = this.player.ctx;
    const len = Math.floor(ctx.sampleRate * 0.03);
    this._noise ??= (() => {
      const b = ctx.createBuffer(1, len, ctx.sampleRate);
      const d = b.getChannelData(0);
      for (let i = 0; i < len; i++) d[i] = (Math.random() * 2 - 1) * Math.exp(-i / (len / 5));
      return b;
    })();
    const src = ctx.createBufferSource();
    src.buffer = this._noise;
    const hp = ctx.createBiquadFilter();
    hp.type = "highpass"; hp.frequency.value = 2500;
    const gain = ctx.createGain();
    gain.gain.value = this.hitVolume * (strong ? 1.0 : 0.7);
    src.connect(hp).connect(gain).connect(ctx.destination);
    src.start(when);
    src._end = when + 0.04;
    this._pending.push(src);
  }
}
