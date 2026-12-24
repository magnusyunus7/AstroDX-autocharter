"""Build the training corpus: every level 13..15 chart from data/raw.

    python -m autochart.corpus      -> data/corpus.pkl
"""
import glob
import json
import os
import pickle
import re
import sys
import unicodedata

from . import simai

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
MODELS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")


def find(name):
    """A model or reference file: your own rebuild in data/, else the copy shipped in autochart/models/."""
    own = os.path.join(DATA, name)
    shipped = os.path.join(MODELS, name)
    return shipped if os.path.exists(shipped) and not os.path.exists(own) else own


CORPUS = os.path.join(DATA, "corpus.pkl")
LEVELS = ("13", "13+", "14", "14+", "15")


def level_bucket(s):
    """'13+' / '13.7' / '14' -> (bucket label, numeric guess) or (None, None)."""
    s = s.strip().replace("＋", "+")
    m = re.match(r"^(\d+)(\.\d+)?(\+)?\??$", s)
    if not m:
        return None, None
    base = int(m.group(1))
    if m.group(2):
        v = base + float(m.group(2))
        plus = v - base >= 0.6
    else:
        plus = bool(m.group(3))
        v = base + (0.75 if plus else 0.25)
    lab = "%d%s" % (base, "+" if plus else "")
    return lab, v


def norm_title(t):
    t = unicodedata.normalize("NFKC", t).lower()
    return re.sub(r"[\s　]+", "", t)


def build():
    out = []
    bad = 0
    for path in sorted(glob.glob(os.path.join(DATA, "raw", "*", "*", "maidata.txt"))):
        try:
            md = simai.read_maidata(path)
        except Exception:
            bad += 1
            continue
        version = os.path.basename(os.path.dirname(os.path.dirname(path)))
        folder = os.path.basename(os.path.dirname(path))
        for d in range(2, 7):
            lv = md.get("lv_%d" % d)
            body = md.get("inote_%d" % d)
            if not lv or not body:
                continue
            lab, num = level_bucket(lv)
            if lab not in LEVELS:
                continue
            try:
                notes, info = simai.parse_chart(body)
            except Exception:
                bad += 1
                continue
            if len(notes) < 100:
                continue
            try:
                first = float(md.get("first", "0") or 0)
            except ValueError:
                first = 0.0
            out.append({
                "cid": len(out), "title": md.get("title", folder), "artist": md.get("artist", ""),
                "version": version, "folder": folder, "diff": d, "level": lab, "level_num": num,
                "charter": md.get("des_%d" % d, md.get("des", "")), "first": first,
                "wholebpm": md.get("wholebpm", ""), "notes": notes, "info": info,
                "counts": simai.count_notes(notes),
            })
    return out, bad


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    charts, bad = build()
    pickle.dump(charts, open(CORPUS, "wb"))
    from collections import Counter
    print("charts:", len(charts), "unreadable:", bad)
    print("by level:", sorted(Counter(c["level"] for c in charts).items()))
    print("by diff:", sorted(Counter(c["diff"] for c in charts).items()))
    print("parse errors total:", sum(c["info"]["errors"] for c in charts),
          "charts with errors:", sum(1 for c in charts if c["info"]["errors"]))
    print("notes total:", sum(len(c["notes"]) for c in charts))


def load():
    return pickle.load(open(CORPUS, "rb"))


if __name__ == "__main__":
    main()
