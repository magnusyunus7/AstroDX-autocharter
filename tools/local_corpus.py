"""python tools/local_corpus.py "folder with your songs"   get your own charts ready for the autochart engine.

Every folder below it that holds a maidata.txt counts as a song; a track.mp3 or track.ogg beside it is used to learn
where charters put notes in the music.  Charts are read, never changed; audio stays where it is.

    data/raw/<version>/<song>/maidata.txt     copies of the charts
    data/corpus.pkl                           every level 13 to 15 chart of them, parsed
    data/audio/index.json                     which chart belongs to which audio file (songs with one BPM only)

The generator only borrows from DX charts.  A parent folder called "14. DX" or later (two digits, as in packs sorted by
game version) is taken as the version; anything else counts as DX unless you pass --version "13. FiNALE".
"""
import argparse
import json
import os
import re
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from autochart import corpus  # noqa: E402

TRACKS = ("track.mp3", "track.ogg")


def songs(folder):
    for where, _, files in os.walk(folder):
        if "maidata.txt" in files:
            yield where, next((os.path.abspath(os.path.join(where, f)) for f in TRACKS if f in files), None)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="Prepare your own charts for the autochart engine")
    ap.add_argument("folder")
    ap.add_argument("--version", default="20. local", help='two digits and a name; 14 and up is DX (default "20. local")')
    a = ap.parse_args()
    if not re.match(r"\d\d", a.version):
        ap.error("--version starts with two digits, such as \"20. local\"")
    raw, audio, count = os.path.join(corpus.DATA, "raw"), {}, 0
    if os.path.abspath(a.folder).startswith(os.path.abspath(raw)):
        ap.error("give the folder your songs are in, not data/raw")
    for where, track in songs(a.folder):
        parent = os.path.basename(os.path.dirname(os.path.abspath(where)))
        version = parent if re.match(r"\d\d\.", parent) else a.version
        name = os.path.basename(os.path.abspath(where))
        os.makedirs(os.path.join(raw, version, name), exist_ok=True)
        shutil.copyfile(os.path.join(where, "maidata.txt"), os.path.join(raw, version, name, "maidata.txt"))
        audio[version, name] = track
        count += 1
    if not count:
        ap.error("no maidata.txt found below that folder")
    corpus.main()
    index, seen = {}, set()
    for c in sorted(corpus.load(), key=lambda c: c["diff"] != 5):               # one chart a song, Master first
        key = (c["version"], c["folder"])
        if audio.get(key) and key not in seen and len({bpm for _, bpm in c["info"]["bpms"]}) == 1:
            seen.add(key)
            index[str(c["cid"])] = {"file": audio[key], "title": c["title"], "level": c["level"],
                                    "bpm": c["info"]["bpms"][0][1], "first": c["first"]}
    os.makedirs(os.path.join(corpus.DATA, "audio"), exist_ok=True)
    with open(os.path.join(corpus.DATA, "audio", "index.json"), "w", encoding="utf-8") as f:
        json.dump(index, f, ensure_ascii=False, indent=1)
    print("%d songs, %d of them with audio and one BPM" % (count, len(index)))


if __name__ == "__main__":
    main()
