"""Does a chart play what the music plays?  python tools/attacks.py CHART.adx [more.adx ...]

For every tenth of the song: how far the notes are from the attacks (ms) and how strong the attacks under them are.
Then the bars where three moments or more have nothing under them: notes through a silence, or 8ths over quarter hits.
Look there first in free openings, drum builds, breaks and endings."""
import os
import sys
import tempfile
import zipfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np

from autochart import audio, simai, tempo


def load(adx):
    z = zipfile.ZipFile(adx)
    md = simai.parse_maidata(z.read(next(f for f in z.namelist() if f.endswith("maidata.txt"))).decode("utf-8"))
    k = next(i for i in (5, 6, 4, 3, 2) if md.get("inote_%d" % i))
    track = next(f for f in z.namelist() if "track." in f)
    tmp = tempfile.NamedTemporaryFile(suffix=os.path.splitext(track)[1], delete=False)
    tmp.write(z.read(track))
    tmp.close()
    y = audio.load_audio(tmp.name)
    os.remove(tmp.name)
    return simai.parse_chart(md["inote_%d" % k])[0], float(md.get("first") or 0), audio.spectral(y)[1]


def main():
    for f in sys.argv[1:]:
        notes, first, env = load(f)
        T = np.unique([round(first + n["sec"], 4) for n in notes])
        lag = np.arange(-0.10, 0.101, 0.005)
        print(os.path.basename(f), len(notes), "notes")
        for q in np.array_split(T, 10):
            v = [tempo.support(env, q + d) for d in lag]
            print("  from %6.1f s: notes are %+4.0f ms from the attacks, strength %.1f on them, %.1f a 10th of a second later" % (q[0], -1000 * lag[int(np.argmax(v))], v[20], v[-1]))
        e = audio._norm(env)
        bars = {}
        for n in notes:
            i = int(round((first + n["sec"] + audio.PHASE_LAG) * audio.FPS))
            bars.setdefault(int(float(n["t"]) // 4), {})[round(float(n["t"]), 3)] = float(e[max(0, i - 3):i + 4].max()) if i < len(e) else 0.0
        bad = [(b, sum(v < 0.3 for v in m.values()), len(m)) for b, m in sorted(bars.items())]
        bad = [x for x in bad if x[1] >= 3]
        print("  moments with nothing under them: %d of %d; bars with three or more: %s" % (
            sum(v < 0.3 for m in bars.values() for v in m.values()), sum(len(m) for m in bars.values()), ", ".join("%d (%d of %d)" % x for x in bad) or "none"))


if __name__ == "__main__":
    main()
