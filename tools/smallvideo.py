"""python tools/smallvideo.py VIDEO [MB=28]   a copy small enough to send to a phone (720p, 60 pictures a second)"""
import os, subprocess, sys, tempfile
import cv2, imageio_ffmpeg
src = sys.argv[1]; mb = float(sys.argv[2]) if len(sys.argv) > 2 else 28; exe = imageio_ffmpeg.get_ffmpeg_exe()
c = cv2.VideoCapture(src); sec = c.get(7) / c.get(5); c.release(); out = os.path.splitext(src)[0].replace(" (played)", "") + " (played, phone).mp4"
kb = int(mb * 8192 / sec) - 104; log = os.path.join(tempfile.mkdtemp(), "pass")
base = [exe, "-y", "-v", "error", "-i", src, "-vf", "scale=-2:720", "-c:v", "libx264", "-preset", "fast", "-b:v", "%dk" % kb, "-maxrate", "%dk" % (kb * 3), "-bufsize", "%dk" % (kb * 6), "-threads", "6", "-passlogfile", log]
subprocess.run(base + ["-pass", "1", "-an", "-f", "null", os.devnull], check=True)
subprocess.run(base + ["-pass", "2", "-c:a", "aac", "-b:a", "96k", "-movflags", "+faststart", out], check=True)
print(out, "%.1f MB, picture %d kbit/s" % (os.path.getsize(out) / 2 ** 20, kb))
