"""python tools/tap_vocab.py LO HI LEN [LEVELS]   the commonest runs of LEN single notes with LO-HI ms between them in official charts, the ones that start on the right (1-4) or whose mirror image does; no button again within two steps when that is under 160 ms"""
import site,sys,os,warnings,collections; warnings.filterwarnings("ignore"); sys.path.append(site.getusersitepackages()); os.environ.setdefault("LOKY_MAX_CPU_COUNT","4")
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path[:0]=[".","tools"]
from autochart import corpus
lo,hi,L=float(sys.argv[1])/1000,float(sys.argv[2])/1000,int(sys.argv[3]); LV=sys.argv[4].split(',') if len(sys.argv)>4 else ["14","14+","15"]; C=collections.defaultdict(set); D=collections.defaultdict(set); S=collections.defaultdict(set)
for c in corpus.load():
    if c["level"] not in LV: continue
    T={}; ho=set()
    for x in c["notes"]:
        k=round(float(x["sec"]),4); T.setdefault(k,[]).append(x["p"])
        for z in x.get("slides") or []: S["".join(q[0]+str(q[1]) for q in z["segs"]) if (x["p"] or 0)==1 else "%s:%s"%(x["p"],"".join(q[0]+str(q[1]) for q in z["segs"]))].add(c["title"])
    t=sorted(T); r=[]
    for a,b in zip(t,t[1:]+[1e9]):
        p=T[a]; ok=len(p)==1 and isinstance(p[0],int); r=(r+[p[0]]) if ok else []
        if len(r)>=L:
            w=r[-L:]; w=w if w[0]<=4 else [9-q for q in w]
            if all(x!=y for x,y in zip(w,w[1:])) and (2*lo>=.16 or all(x!=y for x,y in zip(w,w[2:]))): C["".join(map(str,w))].add(c["title"])
        if not lo<=b-a<=hi: r=[]
    for a in t:
        p=[q for q in T[a] if isinstance(q,int)]
        if len(p)==2 and len(T[a])==2: D["%d/%d"%tuple(sorted(p))].add(c["title"])
o=sorted(C.items(),key=lambda q:-len(q[1])); print(len(o),'kinds'); print(' '.join('%s:%d'%(k,len(v)) for k,v in o[:int(os.environ.get("TOP","90"))]))
if os.environ.get("DBL"): print('doubles',' '.join('%s:%d'%(k,len(v)) for k,v in sorted(D.items(),key=lambda q:-len(q[1])))); print('slides',' '.join('%s:%d'%(k,len(v)) for k,v in sorted(S.items(),key=lambda q:-len(q[1]))[:70]))
