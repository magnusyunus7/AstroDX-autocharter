"""Check BPM / beat-phase / downbeat detection against the charts' ground truth."""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from autochart import audio, corpus  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
D = os.path.join(corpus.DATA, "audio")
meta = json.load(open(os.path.join(D, "index.json"), encoding="utf-8"))
ok = octave = 0
ph_err, db_ok, rows = [], 0, []
for cid, m in meta.items():
    an = audio.analyze(os.path.join(D, m["file"]))
    bpm, T = an["bpm"], 60.0 / m["bpm"]
    ratio = bpm / m["bpm"]
    good = abs(ratio - 1) < 0.0006
    oct_ = any(abs(ratio - r) < 0.001 for r in (0.5, 2.0, 1.5, 0.75, 2 / 3, 4 / 3))
    ok += good
    octave += oct_
    line = "%-34s true %7.3f got %7.3f %s" % (m["title"][:34], m["bpm"], bpm, "OK" if good else ("x%.2f" % ratio))
    if good:
        e = (an["offset"] - m["first"]) % T
        e = e - T if e > T / 2 else e
        ph_err.append(e)
        e4 = (an["offset"] - m["first"]) % (4 * T)
        k = int(round(e4 / T)) % 4
        db_ok += k == 0
        line += "  phase %+4.0f ms  bar-shift %d beats" % (e * 1000, k)
    rows.append(line)
print("\n".join(rows))
ph = np.array(ph_err)
print("\nBPM exact: %d/%d   octave/ratio errors: %d" % (ok, len(meta), octave))
print("beat phase error ms: median %+.1f  mean|e| %.1f  within 15ms: %d/%d  half-beat-off: %d" % (
    np.median(ph) * 1000, np.abs(ph).mean() * 1000, int((np.abs(ph) < 0.015).sum()), len(ph),
    int((np.abs(ph) > 0.1).sum())))
print("downbeat correct: %d/%d" % (db_ok, len(ph)))
