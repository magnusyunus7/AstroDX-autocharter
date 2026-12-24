"""Do generated charts move like official ones? Compare pattern features on held-out songs."""
import json, os, pickle, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from autochart import corpus, placement, generate, patterns
sys.stdout.reconfigure(encoding="utf-8")
N = int(sys.argv[1]) if len(sys.argv) > 1 else 16
meta = json.load(open(os.path.join(corpus.DATA, "audio", "index.json"), encoding="utf-8"))
test = pickle.load(open(placement.MODEL, "rb"))["test_files"][:N]
charts = {c["cid"]: c for c in corpus.load()}
g = generate.Generator()
R, G = [], []
for f in test:
    cid = f[:-4]; m = meta[cid]; c = charts[int(cid)]
    notes, info = g.generate(os.path.join(corpus.DATA, "audio", m["file"]), level=c["level"], bpm=m["bpm"], offset=m["first"], heldout=True, tune=False)
    a, b = patterns.chart_features(c), patterns.chart_features({"notes": notes})
    if a and b:
        R.append(a); G.append(b)
keys = ["nps", "peak_nps", "r_each", "r_stream", "jack", "trill", "stair", "jump", "during_slide", "each_d1", "each_d2", "each_d3", "each_d4",
        "r_break", "r_ex", "sl_dur", "hold_dur", "sl_L", "sl_CW", "sl_CCW", "sl_v", "sl_p", "sl_pp", "sl_s", "sl_w", "sl_multi"]
print("%-13s %8s %8s" % ("feature", "official", "generated"))
for k in keys:
    print("%-13s %8.3f %8.3f" % (k, np.mean([x[k] for x in R]), np.mean([x[k] for x in G])))
