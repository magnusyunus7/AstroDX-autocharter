"""python tools/ref14plus_variety.py [CHART.txt ...]   how varied a chart is, against 87 official 14+: different figures (movement of 4 notes in a row, mirrored ones count as one, rhythm rounded), how much the favourite ones take, bar rhythms, slide shapes, two-hand runs that start on the right"""
import site,sys,os,math,warnings,collections; sys.path.append(site.getusersitepackages()); warnings.filterwarnings("ignore"); os.environ["LOKY_MAX_CPU_COUNT"]="4"
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path[:0]=[".","tools"]
import numpy as np
def ent(c): n=sum(c.values()); return -sum(v/n*math.log2(v/n) for v in c.values())
def runs(T,ts,sec,lim=.115):
    cur=[]; out=[]
    for i,a in enumerate(ts):
        one=len(T[a])==1
        if one and cur and sec[a]-sec[cur[-1]]<=lim: cur.append(a)
        else:
            if len(cur)>=4: out.append(cur)
            cur=[a] if one else []
    if len(cur)>=4: out.append(cur)
    return [r for r in out if any(T[t][0]["p"]<=4 for t in r) and any(T[t][0]["p"]>4 for t in r)]
def look(n,seconds=None):
    T={}; sec={}
    for x in n:
        if isinstance(x["p"],int): t=round(float(x["t"]),4); T.setdefault(t,[]).append(x); sec[t]=float(x["sec"]) if "sec" in x else seconds(t)
    ts=sorted(T); F=collections.Counter(); seq=[]
    for w in zip(ts,ts[1:],ts[2:],ts[3:]):
        g=[sec[b]-sec[a] for a,b in zip(w,w[1:])]
        if max(g)>.36: continue
        P=[sorted(x["p"] for x in T[t]) for t in w]; m=[sorted(9-p for p in q) for q in P]
        r=tuple(0 if x<.095 else 1 if x<.19 else 2 for x in g)
        def key(P): o=P[0][0]; return tuple(tuple((p-o)%8 for p in q) for q in P)
        F[(min(key(P),key(m)),r)]+=1
    dur=sec[ts[-1]]-sec[ts[0]]; tot=sum(F.values()); top=F.most_common(10)
    B=collections.Counter(); bars=collections.defaultdict(list)
    for t in ts: bars[int(t//4)].append((round(t%4*24),len(T[t])))
    for b in bars.values(): B[tuple(b)]+=1
    S=collections.Counter((s["segs"][0][0],(s["segs"][-1][1]-x["p"])%8 if (s["segs"][-1][1]-x["p"])%8<=4 else 8-(s["segs"][-1][1]-x["p"])%8,round(float(s["dur"])*8)) for x in n for s in x.get("slides") or [])
    R=runs(T,ts,sec); D=collections.Counter(tuple(sorted(x["p"] for x in T[t])) for t in ts if len(T[t])==2)
    # the same bar shape within 4 bars (rhythm and movement alike, mirrored too)
    return dict(figures_100=100*len(F)/tot if tot else 0, figure_bits=ent(F), top10=100*sum(v for _,v in top)/tot, bar_rhythms=100*len(B)/sum(B.values()), slide_kinds=len(S), slide_top=100*max(S.values())/sum(S.values()) if S else 0, double_kinds=len(D), double_bits=ent(D) if D else 0, runs_right=100*sum(T[r[0]][0]["p"]<=4 for r in R)/len(R) if R else 0, runs=len(R)),F
if __name__=="__main__":
    from autochart import corpus; import judge
    A=[look(c["notes"])[0] for c in corpus.load() if c["level"]=="14+"]
    M=[look(judge.load(f),lambda t:t/3) for f in sys.argv[1:]]
    print(len(A),"official 14+: 10% / 25% / 50% / 75%, then",*sys.argv[1:])
    for k in A[0]: print("  %-13s %7.1f / %6.1f / %6.1f / %6.1f   "%((k,)+tuple(np.percentile([a[k] for a in A],[10,25,50,75]))),"  ".join("%7.1f"%m[k] for m,_ in M))
    if M:
        print("figures used most (steps round the ring from the first note; 0 = under 95 ms, 1 = under 190, 2 = slower)")
        for (f,r),v in M[-1][1].most_common(14): print("  %3d x %s %s"%(v,"-".join("/".join(map(str,q)) for q in f),r))
