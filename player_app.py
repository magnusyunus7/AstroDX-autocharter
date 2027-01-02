"""The autochart engine's own page:  python player_app.py   then open http://127.0.0.1:8765

Drop in a song, pick a level, get an AstroDX-ready .adx, watch it being played or play it yourself.  Making charts needs
the pattern library (docs/ENGINE.md); opening and watching charts in out/ does not.
Everything runs on this machine; nothing is uploaded anywhere.
"""
import json
import os
import re
import sys
import threading
import traceback
import uuid
import warnings
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, unquote, urlparse

warnings.filterwarnings("ignore")
os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 4))
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
from autochart import corpus, playback  # noqa: E402

OUT = os.path.join(ROOT, "out")
JOBS = os.path.join(OUT, "jobs")
PORT = int(os.environ.get("PORT", 8765))
_gen, _lock, _jobs = [], threading.Lock(), {}
MIME = {".html": "text/html; charset=utf-8", ".js": "text/javascript", ".css": "text/css", ".mp3": "audio/mpeg",
        ".ogg": "audio/ogg", ".wav": "audio/wav", ".flac": "audio/flac", ".m4a": "audio/mp4", ".adx": "application/zip",
        ".txt": "text/plain; charset=utf-8", ".png": "image/png", ".mp4": "video/mp4"}


_gen_lock = threading.Lock()


def generator():
    if not os.path.exists(os.path.join(corpus.DATA, "library.pkl")):
        raise RuntimeError("Making charts needs the pattern library, which is built from your own charts (docs/ENGINE.md). Watching charts works without it.")
    with _gen_lock:
        if not _gen:
            from autochart import generate
            _gen.append(generate.Generator())
    return _gen[0]


_lib = {}


def library():
    """Charts already on disk (made from the command line or earlier in the app)."""
    import glob
    import hashlib
    items = []
    paths = glob.glob(os.path.join(OUT, "*", "maidata.txt")) + glob.glob(os.path.join(ROOT, "recharted", "*", "maidata.txt")) + glob.glob(os.path.join(JOBS, "*", "*", "maidata.txt"))
    for p in sorted(paths, key=os.path.getmtime, reverse=True):
        d = os.path.dirname(p)
        track = next((os.path.join(d, f) for f in ("track.mp3", "track.ogg") if os.path.exists(os.path.join(d, f))), None)
        if not track:
            continue
        lid = hashlib.md5(d.encode("utf-8")).hexdigest()[:12]
        _lib[lid] = (d, track)
        items.append({"id": lid, "name": os.path.basename(d)})
    return items


def open_library(lid):
    from autochart import simai, difficulty
    d, track = _lib[lid]
    md = simai.read_maidata(os.path.join(d, "maidata.txt"))
    k = next(i for i in (5, 6, 4, 3, 2) if md.get("inote_%d" % i))
    notes, pinfo = simai.parse_chart(md["inote_%d" % k])
    try:
        import soundfile as sf
        duration = sf.info(track).duration
    except Exception:
        duration = pinfo["end_sec"] + 3
    info = {"bpm": pinfo["bpms"][0][1] if pinfo["bpms"] else 120.0, "offset": float(md.get("first", 0) or 0),
            "duration": duration, "artist": md.get("artist", ""), "level": md.get("lv_%d" % k, "?"), "notes": len(notes),
            "counts": simai.count_notes(notes), "sources": [], "n_sources": 0,
            "est_level": difficulty.estimate(notes) if len(notes) > 60 else None}
    from autochart import check
    lv = info["level"] if info["level"] in ("13", "13+", "14", "14+", "15") else "13+"
    info["play"] = check.report(notes, lv)
    jid = uuid.uuid4().hex[:12]
    adx = d + ".adx"
    _jobs[jid] = {"id": jid, "dir": os.path.dirname(d), "folder": d, "audio": track, "adx": adx if os.path.exists(adx) else None,
                  "maidata": open(os.path.join(d, "maidata.txt"), encoding="utf-8").read(),
                  "result": {"id": jid, "info": info, "notes": playback.page_notes(notes, info), "title": md.get("title", ""), "video": os.path.exists(os.path.join(d, "pv.mp4")),
                             "adx_name": os.path.basename(adx)}}
    return jid


def run_job(job, audio_path, q):
    from autochart import generate, export
    g = generator()
    level = q.get("level", "13+")
    title = q.get("title") or "Untitled"

    def num(k):
        v = q.get(k, "")
        return float(v) if v not in ("", None) else None
    notes, info = g.generate(audio_path, level=level, density=num("density"),
                             seed=int(num("seed") or 0), bpm=num("bpm"), offset=num("offset"),
                             progress=lambda s: job.update(stage=s))
    md = generate.to_maidata(notes, info, title=title, artist=q.get("artist", ""))
    shown = info.get("shown_level") or level
    adx = export.make_adx(audio_path, md, "%s [%s]" % (title, shown), job["dir"])
    info.pop("tempo_candidates", None)
    from autochart import check
    info["play"] = check.report(notes, shown)
    job.update(folder=os.path.splitext(adx)[0], adx=adx, audio=audio_path, maidata=md, result={
        "id": job["id"], "info": info, "notes": playback.page_notes(notes, info), "adx_name": os.path.basename(adx)})


def film_dir(job):
    d = os.path.join(JOBS, "film_" + job["id"])
    os.makedirs(d, exist_ok=True)
    return d


class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def send(self, code, body, ctype="application/json", extra=None):
        if isinstance(body, (dict, list)):
            body = json.dumps(body, default=lambda o: o.item() if hasattr(o, "item") else str(o)).encode()
        elif isinstance(body, str):
            body = body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def send_file(self, path, download=None):
        size = os.path.getsize(path)
        ctype = MIME.get(os.path.splitext(path)[1].lower(), "application/octet-stream")
        rng = self.headers.get("Range")
        start, end = 0, size - 1
        code = 200
        m = re.match(r"bytes=(\d*)-(\d*)", rng or "")
        if m and (m.group(1) or m.group(2)):
            if m.group(1):
                start = int(m.group(1))
                end = int(m.group(2)) if m.group(2) else size - 1
            else:
                start = max(0, size - int(m.group(2)))
            end = min(end, size - 1)
            code = 206
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(end - start + 1))
        if code == 206:
            self.send_header("Content-Range", "bytes %d-%d/%d" % (start, end, size))
        if download:
            self.send_header("Content-Disposition", "attachment; filename*=UTF-8''" +
                             __import__("urllib.parse").parse.quote(download))
        self.end_headers()
        with open(path, "rb") as f:
            f.seek(start)
            left = end - start + 1
            while left > 0:
                b = f.read(min(1 << 16, left))
                if not b:
                    break
                try:
                    self.wfile.write(b)
                except (ConnectionError, OSError):
                    return
                left -= len(b)

    def do_GET(self):
        u = urlparse(self.path)
        if u.path == "/":
            return self.send_file(os.path.join(ROOT, "player", "index.html"))
        if u.path == "/film.js":
            return self.send_file(os.path.join(ROOT, "player", "film.js"))
        if u.path == "/api/library":
            return self.send(200, library())
        m = re.match(r"^/api/library/([0-9a-f]+)/open$", u.path)
        if m and (m.group(1) in _lib or any(x["id"] == m.group(1) for x in library())):
            return self.send(200, {"id": open_library(m.group(1))})
        m = re.match(r"^/api/job/([0-9a-f]+)(?:/(\w+))?$", u.path)
        if m and m.group(1) in _jobs:
            job, what = _jobs[m.group(1)], m.group(2)
            if what is None:
                if job.get("error"):
                    return self.send(200, {"state": "error", "error": job["error"]})
                if job.get("result"):
                    return self.send(200, {"state": "done", **job["result"]})
                return self.send(200, {"state": "running", "stage": job.get("stage", "Starting")})
            if what == "audio" and job.get("audio"):
                return self.send_file(job["audio"])
            if what == "adx" and job.get("adx"):
                return self.send_file(job["adx"], download=os.path.basename(job["adx"]))
            if what in ("picture", "video") and job.get("folder"):      # behind the notes, as in the game
                f = os.path.join(job["folder"], "bg.png" if what == "picture" else "pv.mp4")
                if os.path.exists(f):
                    return self.send_file(f)
            if what == "backdrop" and job.get("folder"):
                if not os.path.exists(os.path.join(job["folder"], "pv.mp4")):
                    return self.send(404, {"error": "no video"})
                return self.send_file(playback.backdrop(os.path.join(job["folder"], "pv.mp4"), film_dir(job)))
            if what == "film" and job.get("film"):
                return self.send_file(job["film"], download=os.path.basename(job["film"]))
            if what == "maidata" and job.get("maidata"):
                return self.send(200, job["maidata"], "text/plain; charset=utf-8")
        self.send(404, {"error": "not found"})

    def do_POST(self):
        u = urlparse(self.path)
        m = re.match(r"^/api/job/([0-9a-f]+)/cover$", u.path)
        if m:                                              # picture to use as the song jacket
            job = _jobs.get(m.group(1))
            n = int(self.headers.get("Content-Length", 0))
            if not job or not job.get("folder") or not 100 < n < 30_000_000:
                return self.send(400, {"error": "No chart or no picture."})
            data = self.rfile.read(n)
            try:
                from autochart import export
                export.set_cover(job["folder"], data)
                open(os.path.join(job["folder"], "cover.keep"), "w").close()
                job["adx"] = export.pack(job["folder"])
            except Exception as e:
                return self.send(400, {"error": "Could not read that picture: %s" % e})
            return self.send(200, {"ok": True})
        m = re.match(r"^/api/job/([0-9a-f]+)/film/(start|frames|sound|finish)$", u.path)
        if m:                                              # a playthrough sent by the browser, kept on this machine
            job, step = _jobs.get(m.group(1)), m.group(2)
            n = int(self.headers.get("Content-Length", 0))
            data = self.rfile.read(n) if n else b""
            if not job or not job.get("folder"):
                return self.send(400, {"error": "No chart is open."})
            d = film_dir(job)
            try:
                if step != "finish":
                    playback.film_step(d, step, data)
                else:
                    job["film"] = playback.finish_film(d, job["audio"], os.path.join(job["dir"], os.path.basename(job["folder"]) + " (played).mp4"),
                                                          start=max(0.0, float(parse_qs(u.query).get("from", ["0"])[0])))
                    return self.send(200, {"ok": True, "name": os.path.basename(job["film"]), "size": os.path.getsize(job["film"])})
            except Exception as e:
                traceback.print_exc()
                return self.send(400, {"error": "Could not write the video: %s" % e})
            return self.send(200, {"ok": True})
        if u.path != "/api/generate":
            return self.send(404, {"error": "not found"})
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        n = int(self.headers.get("Content-Length", 0))
        prev = _jobs.get(q.get("reuse", ""))
        jid = uuid.uuid4().hex[:12]
        d = os.path.join(JOBS, jid)
        os.makedirs(d, exist_ok=True)
        if n == 0 and prev and prev.get("audio"):
            audio_path = prev["audio"]                      # re-chart the same upload with new settings
        else:
            if n < 1000:
                return self.send(400, {"error": "No audio received."})
            ext = os.path.splitext(unquote(q.get("filename", "song.mp3")))[1].lower()
            if ext not in (".mp3", ".ogg", ".wav", ".flac", ".m4a", ".aac", ".opus", ".wma", ".mp4"):
                ext = ".mp3"
            audio_path = os.path.join(d, "upload" + ext)
            with open(audio_path, "wb") as f:
                left = n
                while left > 0:
                    b = self.rfile.read(min(1 << 16, left))
                    if not b:
                        break
                    f.write(b)
                    left -= len(b)
        job = _jobs[jid] = {"id": jid, "dir": d, "stage": "Queued"}

        def work():
            with _lock:
                try:
                    job["stage"] = "Loading the pattern library"
                    run_job(job, audio_path, q)
                except Exception as e:  # noqa
                    traceback.print_exc()
                    job["error"] = "%s: %s" % (type(e).__name__, e)
        threading.Thread(target=work, daemon=True).start()
        self.send(200, {"id": jid})


if __name__ == "__main__":
    os.makedirs(JOBS, exist_ok=True)
    srv = ThreadingHTTPServer(("127.0.0.1", PORT), H)
    print("autochart running at http://127.0.0.1:%d  (Ctrl+C to stop)" % PORT, flush=True)
    if os.path.exists(os.path.join(corpus.DATA, "library.pkl")):
        threading.Thread(target=generator, daemon=True).start()  # warm up
    srv.serve_forever()
