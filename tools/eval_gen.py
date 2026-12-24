"""Generate charts for held-out songs (true BPM/offset, model that never saw them)
and compare with the official chart."""
import json, os, pickle, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from autochart import audio, corpus, placement, generate
from autochart.patterns import SLOTS, CELL_BEATS
sys.stdout.reconfigure(encoding="utf-8")
N = int(sys.argv[1]) if len(sys.argv) > 1 else 4
dens = float(sys.argv[2]) if len(sys.argv) > 2 else 0.5
meta = json.load(open(os.path.join(corpus.DATA, "audio", "index.json"), encoding="utf-8"))
test = pickle.load(open(placement.MODEL, "rb"))["test_files"][:N]
charts = {c["cid"]: c for c in corpus.load()}
g = generate.Generator()
rows = []
HR = np.zeros(6); HG = np.zeros(6); GR = np.zeros(5); GG = np.zeros(5)
for f in test:
    cid = f[:-4]; m = meta[cid]; c = charts[int(cid)]
    t = time.time()
    notes, info = g.generate(os.path.join(corpus.DATA, "audio", m["file"]), level=c["level"], density=dens,
                             bpm=m["bpm"], offset=m["first"], heldout=True, tune=False)
    K = placement.cell_classes(c["notes"], info["cells"])
    Kg = placement.cell_classes(notes, info["cells"])
    HR += np.bincount(K.ravel(), minlength=6); HG += np.bincount(Kg.ravel(), minlength=6)
    K = K > 0; Kg = Kg > 0
    GR += np.bincount(np.tile(generate.GRID_OF_SLOT, K.shape[0])[K.ravel()], minlength=5); GG += np.bincount(np.tile(generate.GRID_OF_SLOT, K.shape[0])[Kg.ravel()], minlength=5)
    tp = (K & Kg).sum(); f1 = 2 * tp / (K.sum() + Kg.sum() + 1e-9)
    cg, cr = info["counts"], c["counts"]
    print("%-28s %-3s bpm %3.0f | notes real %4d gen %4d | rhythm F1 %.2f (P %.2f R %.2f) | fit %.2f | phrase len %.1f cells | %d sources | %.0fs" % (
        m["title"][:28], c["level"], m["bpm"], len(c["notes"]), info["notes"], f1, tp / max(1, Kg.sum()), tp / max(1, K.sum()),
        info["fit"], info["mean_phrase_cells"], info["n_sources"], time.time() - t))
    print("     real %s\n     gen  %s" % (cr, cg))
    rows.append((len(c["notes"]), info["notes"], f1))
r = np.array(rows)
print("\nmean note ratio gen/real %.2f   mean rhythm F1 %.3f" % ((r[:, 1] / r[:, 0]).mean(), r[:, 2].mean()))
print("slot classes (tap, chord, hold, slide, touch)  real:", HR[1:].astype(int), " gen:", HG[1:].astype(int), " gen/real:", np.round(HG[1:] / HR[1:], 2))
print("onsets by grid (beat, 8th, 16th, triplet, finer)  real:", GR.astype(int), " gen:", GG.astype(int), " gen/real:", np.round(GG / GR, 2))
