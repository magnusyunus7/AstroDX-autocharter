"""simai (maidata.txt) reader/writer.

Internal note format (plain dicts so they pickle/JSON easily):
  t     : Fraction, onset in quarter-beats from chart start
  sec   : float, onset in seconds from chart start (add &first for audio time)
  k     : 'tap' | 'hold' | 'slide' | 'touch' | 'thold'
  p     : int 1..8 for button notes, or str like 'A3' / 'C' for touch notes
  br,ex : break / ex flags          fw : firework (touch)
  dur   : float beats (hold / thold)
  star  : tap drawn as a star ($)
  nohead: slide without a tappable star (? or !)
  slides: list of {segs:[(shape,end),..], delay:beats, dur:beats, br:bool}
Slide shapes are stored rotation-safe: 'L' straight, 'CW'/'CCW' around the
ring, 'v' through centre, 'p','q','pp','qq','s','z','w', and 'V<mid>'.
"""
import re
from fractions import Fraction

DIFF_NAMES = {1: "EASY", 2: "BASIC", 3: "ADVANCED", 4: "EXPERT", 5: "MASTER", 6: "Re:MASTER", 7: "UTAGE"}
SHAPE_CHARS = "-^<>vpqszVw"
_HEAD = re.compile(r"^&(\w+)=", re.M)


# ---------------------------------------------------------------- header ---
def read_maidata(path):
    raw = open(path, "rb").read()
    for enc in ("utf-8-sig", "utf-16", "shift_jis", "gbk"):
        try:
            text = raw.decode(enc)
            break
        except UnicodeError:
            continue
    else:
        text = raw.decode("utf-8", "replace")
    return parse_maidata(text)


def parse_maidata(text):
    """Split a maidata.txt into {key: value} (values keep newlines)."""
    out = {}
    ms = list(_HEAD.finditer(text))
    for i, m in enumerate(ms):
        end = ms[i + 1].start() if i + 1 < len(ms) else len(text)
        out[m.group(1)] = text[m.end():end].strip()
    return out


# ----------------------------------------------------------------- parse ---
def _ring_dir(shape, start, end):
    if shape == ">":
        return "CW" if start in (1, 2, 7, 8) else "CCW"
    if shape == "<":
        return "CCW" if start in (1, 2, 7, 8) else "CW"
    d = (end - start) % 8  # '^' = shorter way round
    return "CW" if 0 < d < 4 else "CCW"


def _parse_dur(txt, bpm, slide):
    """Return (delay_beats, dur_beats). delay only meaningful for slides."""
    spb = 60.0 / bpm
    delay = 1.0

    def frac(s, use_bpm):
        d, n = s.split(":")
        beats = 4.0 * float(n) / float(d)
        return beats * (60.0 / use_bpm) / spb  # expressed in current-bpm beats

    if "##" in txt:
        a, b = txt.split("##", 1)
        delay = float(a) / spb
        if "#" in b:
            bb, c = b.split("#", 1)
            return delay, frac(c, float(bb)) if ":" in c else float(c) / spb
        return delay, frac(b, bpm) if ":" in b else float(b) / spb
    if "#" in txt:
        a, b = txt.split("#", 1)
        if a == "":
            return delay, float(b) / spb
        obpm = float(a)
        if slide:
            delay = (60.0 / obpm) / spb
        return delay, frac(b, obpm) if ":" in b else float(b) / spb
    return delay, frac(txt, bpm)


def _parse_note(tok, bpm):
    """Parse one note token -> list of note dicts (without time)."""
    tok = tok.strip()
    if not tok:
        return []
    if tok.isdigit():
        if len(tok) == 1:
            return [{"k": "tap", "p": int(tok)}]
        return [{"k": "tap", "p": int(c)} for c in tok if c in "12345678"]
    c0 = tok[0]
    if c0 in "ABCDE":
        i = 1
        area = c0
        if i < len(tok) and tok[i].isdigit():
            area += tok[i]
            i += 1
        if c0 == "C":
            area = "C"
        rest = tok[i:]
        n = {"k": "touch", "p": area}
        m = re.search(r"\[([^\]]*)\]", rest)
        mods = re.sub(r"\[[^\]]*\]", "", rest)
        if "f" in mods:
            n["fw"] = True
        if "b" in mods:
            n["br"] = True
        if "h" in mods:
            n["k"] = "thold"
            n["dur"] = _parse_dur(m.group(1), bpm, False)[1] if m else 0.0
        return [n]
    if c0 not in "12345678":
        raise ValueError("bad note " + tok)
    pos = int(c0)
    i = 1
    mods = ""
    while i < len(tok) and tok[i] in "bxh$@?!":
        mods += tok[i]
        i += 1
    n = {"p": pos}
    if "b" in mods:
        n["br"] = True
    if "x" in mods:
        n["ex"] = True
    if i < len(tok) and tok[i] in SHAPE_CHARS:  # ---- slide
        n["k"] = "slide"
        if "?" in mods or "!" in mods:
            n["nohead"] = True
        n["slides"] = []
        for body in tok[i:].split("*"):
            j = 0
            segs, durs, cur, brk = [], [], pos, False
            while j < len(body):
                ch = body[j]
                if ch in "bx":  # 'b' anywhere after the first shape = break slide
                    if ch == "b":
                        brk = True
                    j += 1
                    continue
                if ch == "[":
                    k = body.index("]", j)
                    durs.append(_parse_dur(body[j + 1:k], bpm, True))
                    j = k + 1
                    continue
                if ch not in SHAPE_CHARS:
                    raise ValueError("bad slide " + tok)
                if body[j:j + 2] in ("pp", "qq"):
                    shape, j = body[j:j + 2], j + 2
                else:
                    shape, j = ch, j + 1
                if shape == "V":
                    mid, end = int(body[j]), int(body[j + 1])
                    j += 2
                    segs.append(("V%d" % mid, end))
                else:
                    end = int(body[j])
                    j += 1
                    if shape in "<>^":
                        shape = _ring_dir(shape, cur, end)
                    elif shape == "-":
                        shape = "L"
                    segs.append((shape, end))
                cur = end
            if not segs:
                continue
            delay = durs[0][0] if durs else 1.0
            dur = sum(d[1] for d in durs) if durs else 0.0
            s = {"segs": segs, "delay": delay, "dur": dur}
            if brk:
                s["br"] = True
            n["slides"].append(s)
        return [n]
    rest = tok[i:]
    # modifiers may also trail the duration (e.g. 1h[4:1]b)
    tail = re.sub(r"\[[^\]]*\]", "", rest)
    if "b" in tail:
        n["br"] = True
    if "x" in tail:
        n["ex"] = True
    if "h" in mods or "h" in tail:
        n["k"] = "hold"
        m = re.search(r"\[([^\]]*)\]", rest)
        n["dur"] = _parse_dur(m.group(1), bpm, False)[1] if m else 0.0
        return [n]
    n["k"] = "tap"
    if "$" in mods:
        n["star"] = True
    return [n]


def parse_chart(text, strict=False):
    """Parse an &inote body. Returns (notes, info) with info={'bpms':[(beat,bpm)],'end':beat,'errors':n}."""
    text = re.sub(r"\|\|[^\n]*", "", text)
    text = re.sub(r"\s+", "", text)
    notes, bpms = [], []
    bpm, div, sec_step = 120.0, 4.0, None
    beat, sec, errors = Fraction(0), 0.0, 0
    i, n = 0, len(text)
    while i < n:
        c = text[i]
        if c == "(":
            j = text.index(")", i)
            try:
                bpm = float(text[i + 1:j])
                bpms.append((float(beat), bpm))
            except ValueError:
                errors += 1
            i = j + 1
        elif c == "{":
            j = text.index("}", i)
            body = text[i + 1:j]
            try:
                if body.startswith("#"):
                    sec_step = float(body[1:])
                else:
                    div, sec_step = float(body), None
            except ValueError:
                errors += 1
            i = j + 1
        elif c == "<" and text[i:i + 3].upper() == "<HS":
            i = text.index(">", i) + 1
        elif c == ",":
            if sec_step is not None:
                sec += sec_step
                beat += Fraction(sec_step * bpm / 60.0).limit_denominator(960)
            elif div > 0:
                beat += Fraction(4) / Fraction(div).limit_denominator(960)
                sec += 240.0 / bpm / div
            i += 1
        else:
            j = i
            while j < n and text[j] not in ",({":
                j += 1
            grp = text[i:j]
            i = j
            if grp == "E":
                break
            for k, tok in enumerate(re.split(r"[/`]", grp)):
                try:
                    for nt in _parse_note(tok, bpm):
                        nt["t"], nt["sec"], nt["bpm"] = beat, sec, bpm
                        notes.append(nt)
                except (ValueError, IndexError):
                    errors += 1
                    if strict:
                        raise
    return notes, {"bpms": bpms, "end": float(beat), "end_sec": sec, "errors": errors}


def count_notes(notes):
    """Counts in the arcade's result-screen convention: tap, hold, slide, touch, break."""
    c = {"tap": 0, "hold": 0, "slide": 0, "touch": 0, "break": 0}
    for n in notes:
        k = n["k"]
        if k == "tap":
            c["break" if n.get("br") else "tap"] += 1
        elif k in ("hold", "thold"):
            c["break" if n.get("br") else "hold"] += 1
        elif k == "touch":
            c["touch"] += 1
        elif k == "slide":
            if not n.get("nohead"):
                c["break" if n.get("br") else "tap"] += 1
            for s in n["slides"]:
                c["break" if s.get("br") else "slide"] += 1
    return c


# ------------------------------------------------------------- serialize ---
def _fmt_dur(beats):
    """beats -> '[d:n]' using the smallest clean divisor."""
    f = Fraction(beats / 4.0).limit_denominator(192)
    if f <= 0:
        f = Fraction(1, 64)
    return "[%d:%d]" % (f.denominator, f.numerator)


def _ring_char(direction, start):
    top = start in (1, 2, 7, 8)
    if direction == "CW":
        return ">" if top else "<"
    return "<" if top else ">"


def note_to_simai(n):
    k = n["k"]
    if k in ("touch", "thold"):
        s = str(n["p"])
        if n.get("fw"):
            s += "f"
        if k == "thold":
            s += "h" + _fmt_dur(n.get("dur", 1.0))
        return s
    s = str(n["p"])
    if n.get("br"):
        s += "b"
    if n.get("ex"):
        s += "x"
    if k == "tap":
        return s + ("$" if n.get("star") else "")
    if k == "hold":
        return s + "h" + _fmt_dur(n.get("dur", 1.0))
    if n.get("nohead"):
        s += "?"
    bodies = []
    for sl in n["slides"]:
        b, cur = "", n["p"]
        for shape, end in sl["segs"]:
            if shape in ("CW", "CCW"):
                b += _ring_char(shape, cur) + str(end)
            elif shape == "L":
                b += "-" + str(end)
            elif shape.startswith("V"):
                b += "V" + shape[1] + str(end)
            else:
                b += shape + str(end)
            cur = end
        b += _fmt_dur(sl["dur"])
        if abs(sl.get("delay", 1.0) - 1.0) > 1e-6:
            # non-default wait: use the explicit 'delay##duration' seconds form
            spb = 60.0 / n.get("bpm", 120.0)
            b = b[:b.rindex("[")] + "[%.4f##%.4f]" % (sl["delay"] * spb, sl["dur"] * spb)
        if sl.get("br"):
            b += "b"
        bodies.append(b)
    return s + "*".join(bodies)


DIVS = (1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 96, 192, 384)


def write_chart(notes, bpm, end_beat=None):
    """Serialise notes (constant BPM) to an &inote body, one line per measure."""
    by_t = {}
    for n in notes:
        by_t.setdefault(Fraction(n["t"]).limit_denominator(96), []).append(n)
    last = max(by_t) if by_t else Fraction(0)
    end_beat = max(float(end_beat or 0), float(last) + 1)
    n_meas = int(end_beat // 4) + 1
    lines = []
    for m in range(n_meas):
        ts = sorted(t for t in by_t if m * 4 <= t < m * 4 + 4)
        div = 1
        for d in DIVS:
            if all(((t - m * 4) * d / 4).denominator == 1 for t in ts):
                div = d
                break
        cells = [""] * div
        for t in ts:
            cells[int((t - m * 4) * div / 4)] = "/".join(note_to_simai(x) for x in by_t[t])
        lines.append(("(%g)" % bpm if m == 0 else "") + "{%d}" % div + ",".join(cells) + ",")
    lines.append("{1},\nE")
    return "\n".join(lines)
