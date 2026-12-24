// What the checks say about the generated chart: how hard it plays, where hands
// get no rest, where the chart goes against the music. Times jump the playhead.

import { api, fmtTime } from "./api.js";

const $ = (id) => document.getElementById(id);

export class PlayabilityPanel {
  constructor(player, timeline) {
    this.player = player;
    this.tl = timeline;
    this.request = null;
    $("g-play-check").onclick = () => this.check();
  }

  /** A new draft, another song, or none: forget the old report. */
  show(project, result) {
    if (this.project === project && this.draft === result?.draft_id) return;
    this.project = project;
    this.draft = result?.draft_id;
    this.request = null;
    $("g-play").hidden = true;
    $("g-play-status").textContent = "";
    $("g-play-check").disabled = false;
  }

  async check() {
    const request = {};
    this.request = request;
    $("g-play-check").disabled = true;
    $("g-play-status").textContent = "Playing the chart with two hands…";
    try {
      const report = await api.playability(this.project.id);
      if (this.request !== request) return;
      this._render(report);
      $("g-play-status").textContent = "";
    } catch (error) {
      if (this.request === request) $("g-play-status").textContent = "Could not check the chart. " + error.message;
    } finally {
      if (this.request === request) $("g-play-check").disabled = false;
    }
  }

  _jump(seconds) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "small-btn";
    button.textContent = fmtTime(seconds);
    button.setAttribute("aria-label", "Jump to " + button.textContent);
    button.onclick = () => { this.tl.centerOn(seconds); this.player.seek(seconds); };
    return button;
  }

  _render(report) {
    const rows = [];
    const add = (text, times = [], cls = "") => {
      const row = document.createElement("li");
      const words = document.createElement("span");
      words.textContent = text;
      if (cls) words.className = cls;
      row.append(words, ...times.flatMap((t) => [" ", this._jump(t)]));
      rows.push(row);
    };
    const checks = report.checks, spins = report.spins, sound = report.sound;
    for (const x of report.tiring ?? [])
      add(`Tiring: ${x.label} ${x.value} (popular charts of this level: about ${x.typical})`);
    for (const x of report.no_rest ?? []) add(`No light moment for ${x.seconds} s, from`, [x.t]);
    if (sound) {
      const range = ([a, b]) => `${a} to ${b}`;
      add(`Follows the music ${sound.follows} (official charts ${range(sound.official_follows)}); ` +
        `loudest quarter ${sound.ratio}× the quietest (official ${range(sound.official_ratio)})`);
      const up = sound.against.filter((x) => x.rises), down = sound.against.filter((x) => !x.rises);
      if (up.length) add("The music rises and the chart gets lighter at", up.map((x) => x.t));
      if (down.length) add("The music calms and the chart gets heavier at", down.map((x) => x.t));
    }
    if (spins?.count) add(`${spins.count} spins, ${spins.transfer} of them force the other hand to take over`, spins.places.slice(0, 12));
    if (checks) {
      for (const x of checks.rules)
        add(`${x.count} × ${x.text}${x.serious ? "" : " (minor)"}`, x.serious ? checks.issues.filter((i) => i.rule === x.rule).slice(0, 8).map((i) => i.t + (report.first ?? 0)) : [],
          x.serious ? "bad-text" : "");
      for (const x of checks.rows.filter((r) => !r.inside)) add(`${x.label}: ${x.value} (typical ${x.typical}, official ${x.range})`);
    }
    for (const x of report.skipped) add(`Not checked: ${x.part} (${x.why})`, [], "hint");
    const level = report.plays_like ?? report.estimate;
    const parts = [];
    if (level != null) parts.push(`plays like ${level.toFixed(1)}`);
    if (checks) parts.push(checks.serious ? `${checks.serious} rule problem${checks.serious > 1 ? "s" : ""}` : "no rule problems",
      `${checks.outside} of ${checks.rows.length} measures outside the official range` +
      (checks.outside_ref ? ` (official charts: about ${Math.round(checks.outside_ref.median)})` : ""));
    if (report.compared_with !== report.level) parts.push(`compared with level ${report.compared_with} charts`);
    $("g-play-summary").textContent = "Playability: " + parts.join(" · ");
    $("g-play-list").replaceChildren(...rows);
    $("g-play").hidden = false;
    $("g-play").open = true;
  }
}
