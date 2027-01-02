/* Writes the open chart being played, start to end, to an mp4.  Every picture is drawn for its own moment (60 a second), so
   nothing depends on how fast this machine is; the pictures go to the local app, which adds the song and the hit sounds. */
async function makeFilm(s, say, from = 0, to = null) {
  const FPS = 60, H = 1080, WIDE = 1620, X0 = (WIDE - H) / 2, a = $("audio"), url = chartUrl(s.id), end = Math.min(to || 1e9, s.info.duration);
  const post = async (step, body) => { const r = await fetch(url + "/film/" + step, { method: "POST", body }); const j = await r.json(); if (!r.ok) throw new Error(j.error || j.detail); return j; };
  say("Reading the background film…");
  let shots = null;
  if (s.video) { const b = new Uint8Array(await (await fetch(url + "/backdrop")).arrayBuffer()); shots = []; let i = 0;      // jpeg after jpeg
    for (let k = 2; k < b.length - 1; k++) if (b[k] === 0xff && b[k + 1] === 0xd9) { shots.push(b.subarray(i, k + 2)); i = k + 2; k += 3; } }
  say("Drawing…");
  const c = new OffscreenCanvas(WIDE, H), x = c.getContext("2d"), total = Math.round((end - from) * FPS);
  let parts = [], size = 0, failed = null;
  const enc = new VideoEncoder({ output: k => { const u = new Uint8Array(k.byteLength); k.copyTo(u); parts.push(u); size += u.length; }, error: e => failed = e });
  enc.configure({ codec: "avc1.64002a", width: WIDE, height: H, framerate: FPS, bitrate: 16e6, avc: { format: "annexb" }, hardwareAcceleration: "prefer-hardware", latencyMode: "quality" });
  await post("start");
  const text = (t, px, py, size, col, align = "left", w = 700) => { x.font = w + " " + size + "px 'Segoe UI', system-ui"; x.textAlign = align; x.fillStyle = col; x.fillText(t, px, py); };
  resetPlay(from); let shot = -1;
  for (let f = 0; f < total; f++) {
    const now = from + f / FPS, k = Math.floor(now * 30);
    if (shots && k !== shot) { if (k < shots.length) { const b = await createImageBitmap(new Blob([shots[k]], { type: "image/jpeg" })); if (back.still && back.still.close) back.still.close(); back.still = b; } else back.still = back.ok ? back.img : null; shot = k; }
    if (!shots) back.still = back.ok ? back.img : null;
    engine(now); draw(now);
    x.fillStyle = "#000"; x.fillRect(0, 0, WIDE, H); x.imageSmoothingQuality = "high"; x.drawImage(cv, X0, 0, H, H);
    // corners: what is being played, and how it stands
    text(s.title || "", 28, 54, 34, "#fff"); text(s.info.artist || "", 28, 88, 21, "#a8abbd", "left", 500); text("Level " + s.info.level, 28, 126, 24, "#c07bff");
    text(fmt(now) + " / " + fmt(s.info.duration), 28, H - 30, 24, "#a8abbd", "left", 600);
    text("" + stats.combo, WIDE - 28, 66, 50, "#fff", "right", 800); text("combo", WIDE - 28, 94, 20, "#a8abbd", "right", 500); text(achieved().toFixed(4) + "%", WIDE - 28, 136, 28, "#ffb347", "right"); text("achievement", WIDE - 28, 162, 20, "#a8abbd", "right", 500);
    if ($("fing").checked) for (const h of [0, 1]) { x.lineWidth = 4; x.strokeStyle = HAND[h]; x.fillStyle = "#c9c9ce"; x.beginPath(); x.arc(WIDE - 42, H - 74 + h * 36, 10, 0, 7); x.fill(); x.stroke(); text(h ? "right finger" : "left finger", WIDE - 62, H - 67 + h * 36, 20, "#a8abbd", "right", 500); }
    if (finished && clearType()) { text(clearType(), WIDE - 28, 214, 25, "#ffe27a", "right", 800); text(rank(achieved()), WIDE - 28, 252, 34, "#ffe27a", "right", 800); }
    const v = new VideoFrame(c, { timestamp: Math.round(f * 1e6 / FPS), duration: Math.round(1e6 / FPS) }); enc.encode(v, { keyFrame: f % 120 === 0 }); v.close();
    if (failed) throw failed;
    while (enc.encodeQueueSize > 6) await new Promise(r => { const m = new MessageChannel(); m.port1.onmessage = r; m.port2.postMessage(0); });
    if (size > 12e6) { const b = new Blob(parts); parts = []; size = 0; await post("frames", b); }
    if (f % 30 === 0) { say("Drawing " + Math.round(100 * f / total) + "%"); window.filmAt = f / total; await new Promise(r => { const m = new MessageChannel(); m.port1.onmessage = r; m.port2.postMessage(0); }); }
  }
  await enc.flush(); enc.close(); await post("frames", new Blob(parts));
  say("Adding the sound…");
  // ten seconds at a time: with every hit of a song in one go the browser needs minutes
  const RATE = 44100, STEP = 10, d = new Float32Array(Math.ceil((end - from) * RATE));
  if ($("tick").checked) for (let t0 = from; t0 < end; t0 += STEP) {
    const some = sounds.filter(e => e.t >= t0 && e.t < Math.min(end, t0 + STEP)); if (!some.length) continue;
    const octx = new OfflineAudioContext(1, (STEP + 1) * RATE, RATE); for (const e of some) hitSound(octx, e.k, e.t - t0);
    const part = (await octx.startRendering()).getChannelData(0), o = Math.round((t0 - from) * RATE);
    for (let i = 0; i < part.length && o + i < d.length; i++) d[o + i] += part[i];
  }
  const w = new DataView(new ArrayBuffer(44 + d.length * 2)), str = (o, t) => [...t].forEach((ch, i) => w.setUint8(o + i, ch.charCodeAt(0)));
  str(0, "RIFF"); w.setUint32(4, 36 + d.length * 2, true); str(8, "WAVEfmt "); w.setUint32(16, 16, true); w.setUint16(20, 1, true); w.setUint16(22, 1, true); w.setUint32(24, 44100, true); w.setUint32(28, 88200, true); w.setUint16(32, 2, true); w.setUint16(34, 16, true); str(36, "data"); w.setUint32(40, d.length * 2, true);
  for (let i = 0; i < d.length; i++) w.setInt16(44 + i * 2, Math.max(-1, Math.min(1, d[i])) * 32767, true);
  await post("sound", w.buffer); back.still = null;
  say("Writing the file…"); return await post("finish?from=" + from);
}
window.makeFilm = makeFilm;
