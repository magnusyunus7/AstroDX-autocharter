"""Transfer spins: a spin with a pair right after it, so that the other hand has to take over.

A spin is four or more single ring notes one button apart, one way round, at most 80 ms a note.  It is a transfer
when its last note is a pair, or when the next moment is a pair within half a beat.  Players notice these far more
than plain spins, which one hand can finish.  In official 14+ charts with six or more spins, the median chart has
38% transfers (`tools/l2_transfer.py --official`).
"""
import collections

OFFICIAL = .38


def spins(notes, gap=.080, after=.5):
    """[{t, beat, seq, start, end, next, gap, nxt}]: start / end = begins / ends on a pair, next = a pair follows."""
    at = collections.OrderedDict()
    for n in sorted(notes, key=lambda n: n["sec"]):
        if not n.get("nohead"):
            at.setdefault(round(n["sec"], 3), []).append(n)
    T, out, i = list(at), [], 0
    ring = lambda t: [n["p"] for n in at[t] if isinstance(n["p"], int)]
    while i < len(T) - 3:
        best = None
        for p0 in ring(T[i]):
            for d in (1, -1):
                j, p, seq = i, p0, [p0]
                while j + 1 < len(T) and T[j + 1] - T[j] <= gap and (j == i or len(at[T[j]]) == 1):
                    q = (p - 1 + d) % 8 + 1
                    if q not in ring(T[j + 1]):
                        break
                    seq.append(q)
                    p = q
                    j += 1
                if best is None or len(seq) > len(best[0]):
                    best = (seq, j)
        if best is None or len(best[0]) < 4:
            i += 1
            continue
        seq, j = best
        beat = 60 / at[T[j]][0].get("bpm", 152)
        nx = T[j + 1] if j + 1 < len(T) else None
        out.append(dict(t=T[i], beat=float(at[T[i]][0]["t"]), seq=seq, start=len(at[T[i]]) > 1, end=len(at[T[j]]) > 1,
                        next=nx is not None and len(at[nx]) > 1 and nx - T[j] <= after * beat + .004,
                        gap=None if nx is None else round((nx - T[j]) / beat * 4, 2),
                        nxt=None if nx is None else "/".join(str(n["p"]) for n in at[nx])))
        i = j
    return out


def transfers(notes):
    return [s for s in spins(notes) if s["end"] or s["next"]]
