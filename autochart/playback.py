"""What the player page needs: the notes of a chart in a compact form, with the hand that plays each, and the
steps that turn a playthrough drawn by the browser into an mp4.  Used by player_app.py and backend/api/playability.py."""
import os
import shutil
import subprocess
import traceback

from . import player

FILM = ("film.h264", "hits.wav", "back.mjpeg")          # a few hundred MB, only needed while writing


def hands_of(notes):
    """Which hand the player simulator uses: (note index, slide index or None) -> 0 left, 1 right."""
    try:
        return {(m["i"], m.get("si")): m["hand"] for m in player.simulate(notes)["moves"]}
    except Exception:                                    # the page then simply shows no fingers
        traceback.print_exc()
        return {}


def page_notes(notes, info):
    """Compact note list for the browser (times in audio seconds).  info: offset, bpm."""
    off, hand, out = info["offset"], hands_of(notes), []
    for i, n in enumerate(notes):
        spb = 60.0 / n.get("bpm", info["bpm"])
        o = {"t": round(off + n["sec"], 4), "k": n["k"], "p": n["p"]}
        for f in ("br", "ex", "fw"):
            if n.get(f):
                o[f] = 1
        if n.get("nohead"):
            o["nh"] = 1
        if n["k"] in ("hold", "thold"):
            o["d"] = round(n.get("dur", 0) * spb, 4)
        if n["k"] == "slide":
            o["s"] = [{"g": s["segs"], "w": round(s["delay"] * spb, 4), "d": round(s["dur"] * spb, 4),
                       "br": 1 if s.get("br") else 0, "h": hand.get((i, j))} for j, s in enumerate(n["slides"])]
        if (i, None) in hand:
            o["h"] = hand[(i, None)]
        out.append(o)
    return out


def ffmpeg(*args, exe=None):
    if exe is None:
        exe = os.environ.get("FFMPEG") or shutil.which("ffmpeg")
    if exe is None:
        import imageio_ffmpeg
        exe = imageio_ffmpeg.get_ffmpeg_exe()
    r = subprocess.run([exe, "-y", "-v", "error", *map(str, args)], capture_output=True, text=True, errors="replace",
                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    if r.returncode:
        raise RuntimeError(r.stderr[-600:])


def backdrop(video, folder, exe=None):
    """A chart's background video as one file of small square pictures, 30 a second, for the video writer."""
    out = os.path.join(folder, "back.mjpeg")
    if not os.path.exists(out):
        ffmpeg("-i", video, "-an", "-vf", "fps=30,scale=600:600:force_original_aspect_ratio=increase,crop=600:600",
               "-q:v", "5", "-f", "mjpeg", out, exe=exe)
    return out


def film_step(folder, step, data):
    """One upload of the page: "start" begins the picture stream, "frames" adds to it, "sound" is the hit sounds."""
    name, mode = {"start": ("film.h264", "wb"), "frames": ("film.h264", "ab"), "sound": ("hits.wav", "wb")}[step]
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, name), mode) as f:
        f.write(data)


def finish_film(folder, audio, out, exe=None, start=0.0):
    """Pictures + song + hit sounds -> one mp4. `start` is the second of the song the pictures and hit sounds begin at."""
    ffmpeg("-r", "60", "-i", os.path.join(folder, "film.h264"), "-ss", "%.6f" % start, "-i", audio, "-i", os.path.join(folder, "hits.wav"),
           "-filter_complex", "[1:a]aresample=44100,volume=0.72[a];[2:a]aresample=44100,volume=2.2[b];"
           "[a][b]amix=inputs=2:duration=first:normalize=0,alimiter=limit=0.97[m]",
           "-map", "0:v", "-map", "[m]", "-c:v", "libx264", "-preset", "veryfast", "-crf", "25", "-pix_fmt", "yuv420p", "-threads", "6",
           "-c:a", "aac", "-b:a", "160k", "-movflags", "+faststart", "-shortest", out, exe=exe)
    for f in FILM:
        if os.path.exists(os.path.join(folder, f)):
            os.remove(os.path.join(folder, f))
    return out
