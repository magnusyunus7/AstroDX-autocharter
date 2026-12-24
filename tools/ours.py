"""Load any of our charts: a maidata.txt, an .adx, or a bare chart text (with bpm:first)."""
import os, re, sys, zipfile
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from autochart import simai


def load(path, bpm=None):
    if path.endswith(".adx"):
        z = zipfile.ZipFile(path); t = z.read([x for x in z.namelist() if x.endswith("maidata.txt")][0]).decode("utf-8")
    else: t = open(path, encoding="utf-8").read()
    m = re.search(r"&inote_\d=(.*?)(?=\n&|\Z)", t, re.S)
    body = m.group(1) if m else t
    if not re.search(r"\(\d", body[:200]): body = "(%g)" % bpm + body
    n, info = simai.parse_chart(body)
    return sorted(n, key=lambda x: float(x["t"]))


if __name__ == "__main__":
    for p in sys.argv[1:]: n = load(p, 120); print(p, len(n), "%.1f s" % n[-1]["sec"])
