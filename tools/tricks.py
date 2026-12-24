"""How much of a passage is real slide play, and how much is the plain "slide, tap the same button again" filler."""
RARE = ("v", "V", "p", "q", "s", "z", "w")


def again(n):
    """stars whose own button is tapped once more while they wait (real 14.0s: 0 to 10 a minute)"""
    H = {}; r = []
    for x in n: H.setdefault(round(float(x["t"]) * 8), set()).add(str(x["p"]))
    for i, x in enumerate(n):
        for z in (x.get("slides") or [])[:1]:
            a = round(float(x["t"]) * 8); b = round((float(x["t"]) + float(z["delay"])) * 8)
            if any(str(x["p"]) in H.get(q, ()) for q in range(a + 1, b)): r.append(i)
    return r


def points(n, bpm):
    """chains, twins, split stars, fans, loops and bends count more than a plain line; slow slides count little"""
    T = {}; v = 0.; kinds = set()
    for x in n:
        S = x.get("slides") or []
        for z in S:
            sh = z["segs"][0][0]; w = .5 + .5 * sh.startswith(RARE) + .7 * (len(z["segs"]) > 1) + .1 * (sh in ("CW", "CCW")); sec = float(z["dur"]) * 60 / bpm / len(z["segs"])
            w *= 1 if sec < .36 else .7 if sec < .7 else .4; v += w + .35 * (len(S) > 1); kinds.add((sh, len(z["segs"]) > 1, len(S) > 1))
        if S: T.setdefault(round(float(x["t"]) * 8), []).append(x)
    v += sum(.6 for q in T.values() if len(q) > 1); return v, len(kinds)
