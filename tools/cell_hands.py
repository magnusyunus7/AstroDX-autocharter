"""For every borrowed half-measure in the library: how hard it was on the hands in the
chart it came from (two-handed simulation of the whole source chart).
-> data/cell_hands.npz, arrays aligned with the library's cell order:
   j16, j8, j4   same-hand moves of 3+ buttons with a 16th / 8th / quarter note or less to make them
   x             hardest move, as (seconds needed) / (beats available); effort at a tempo = x / seconds-per-beat
"""
import os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from autochart import corpus, patterns, player
from autochart.patterns import CELL_BEATS

lib = patterns.load()
key = {(c["cid"], c["h"]): i for i, c in enumerate(lib["cells"])}
n = len(lib["cells"])
J = np.zeros((3, n), dtype=np.int16)
X = np.zeros(n, dtype=np.float32)
t0 = time.time()
for c in corpus.load():
    notes = c["notes"]
    for m in player.simulate(notes)["moves"]:
        if m["flag"] != 0:
            continue
        nt = notes[m["i"]]
        i = key.get((c["cid"], int(float(nt["t"]) // CELL_BEATS)))
        if i is None:
            continue
        beats = m["avail"] * nt["bpm"] / 60.0
        if beats <= 0:
            continue
        X[i] = max(X[i], player.limit_time(m["d"]) / beats)
        if m["d"] > 1.8:
            for k, lim in enumerate((0.26, 0.51, 1.01)):
                if beats <= lim:
                    J[k, i] += 1
np.savez(os.path.join(corpus.DATA, "cell_hands.npz"), j16=J[0], j8=J[1], j4=J[2], x=X)
print("cells %d  with a jump at 8th or faster: %.1f%%  in %.0f s" % (n, 100 * (J[1] > 0).mean(), time.time() - t0))
