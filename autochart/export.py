"""Package a generated chart for AstroDX: <name>.adx = zip holding one folder with
maidata.txt, track.mp3|ogg and bg.png."""
import os
import re
import shutil
import struct
import subprocess
import zipfile
import zlib

import numpy as np


def safe_name(s):
    return re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", s).strip(" .")[:80] or "song"


def _png(path, seed=0, size=512):
    """A plain gradient jacket so the song has a cover in the list."""
    rng = np.random.default_rng(abs(hash(seed)) % (2 ** 32))
    c1, c2 = rng.integers(40, 230, 3), rng.integers(40, 230, 3)
    y, x = np.mgrid[0:size, 0:size] / (size - 1.0)
    t = ((x + y) / 2.0)[..., None]
    img = (c1 * (1 - t) + c2 * t).astype(np.uint8)
    ring = np.abs(np.hypot(x - 0.5, y - 0.5) - 0.33) < 0.012
    img[ring] = 255
    raw = b"".join(b"\x00" + img[r].tobytes() for r in range(size))

    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0)) +
                chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


def set_cover(folder, image):
    """Use a picture (path or bytes) as the song's jacket: centre-cropped square, 512 px, bg.png."""
    import io
    from PIL import Image
    im = Image.open(io.BytesIO(image) if isinstance(image, (bytes, bytearray)) else image).convert("RGB")
    w, h = im.size
    s = min(w, h)
    im = im.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s)).resize((512, 512), Image.LANCZOS)
    im.save(os.path.join(folder, "bg.png"))


def set_video(folder, video, size=720, crf=26):
    """Put a video behind the chart (pv.mp4): the whole picture on a blurred square of itself, no sound.
    It must start where track.* starts, so use the video the song was taken from."""
    import imageio_ffmpeg
    vf = ("[0:v]split[a][b];[a]scale={0}:{0}:force_original_aspect_ratio=increase,crop={0}:{0},gblur=sigma=24,eq=brightness=-0.18[bg];"
          "[b]scale={0}:{0}:force_original_aspect_ratio=decrease:force_divisible_by=2[fg];[bg][fg]overlay=(W-w)/2:(H-h)/2,format=yuv420p[v]").format(size)
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-i", video, "-an", "-filter_complex", vf, "-map", "[v]", "-c:v", "libx264",
                    "-crf", str(crf), "-movflags", "+faststart", os.path.join(folder, "pv.mp4")], check=True, capture_output=True)


def pack(folder):
    """Zip a chart folder into <folder>.adx and return its path."""
    name = os.path.basename(folder)
    adx = folder + ".adx"
    with zipfile.ZipFile(adx, "w", zipfile.ZIP_DEFLATED) as z:
        for fn in sorted(os.listdir(folder)):
            if fn != "cover.keep":
                z.write(os.path.join(folder, fn), name + "/" + fn)
    return adx


def make_adx(audio_path, maidata, title, out_dir, cover=None):
    """Write out_dir/<title>/{maidata.txt,track.*,bg.png} and out_dir/<title>.adx. Returns the .adx path."""
    name = safe_name(title)
    folder = os.path.join(out_dir, name)
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, "maidata.txt"), "w", encoding="utf-8") as f:
        f.write(maidata)
    ext = os.path.splitext(audio_path)[1].lower()
    for old in ("track.mp3", "track.ogg"):
        p = os.path.join(folder, old)
        if os.path.exists(p):
            os.remove(p)
    if ext in (".mp3", ".ogg"):
        shutil.copyfile(audio_path, os.path.join(folder, "track" + ext))
    else:
        import imageio_ffmpeg
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-i", audio_path, "-vn", "-b:a", "192k",
                        os.path.join(folder, "track.mp3")], check=True, capture_output=True)
    keep = os.path.join(folder, "cover.keep")          # a jacket the user chose survives re-charting
    if cover:
        set_cover(folder, cover)
        open(keep, "w").close()
    elif not (os.path.exists(keep) and os.path.exists(os.path.join(folder, "bg.png"))):
        _png(os.path.join(folder, "bg.png"), seed=title)
    return pack(folder)


if __name__ == "__main__":                             # python -m autochart.export "out/My Song" picture.jpg | clip.mp4 ...
    import sys
    for f in sys.argv[2:]:
        if f.lower().endswith((".mp4", ".mov", ".mkv", ".webm")):
            set_video(sys.argv[1], f)
        else:
            set_cover(sys.argv[1], f)
            open(os.path.join(sys.argv[1], "cover.keep"), "w").close()
    print("wrote", pack(sys.argv[1]))
