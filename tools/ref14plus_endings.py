"""python tools/ref14plus_endings.py [level,level]   how official charts end: the longest fast run of the last 20 s, breaks in it, runs of breaks, and the last bars written out"""
import site,sys,os,warnings; sys.path.append(site.getusersitepackages()); warnings.filterwarnings("ignore"); os.environ["LOKY_MAX_CPU_COUNT"]="4"
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path[:0]=[".","tools"]
from fractions import Fraction as Fr
import numpy as np
from autochart import corpus, simai
LV=(sys.argv[1] if len(sys.argv)>1 else "14+").split(","); N=8
def brk(x): return bool(x.get("br"))
rows=[]
for c in corpus.load():
    if c["level"] not in LV or not c["notes"]: continue
    n=c["notes"]; end=max(float(x["sec"]) for x in n); T={}
    for x in n:
        if x["k"] in("tap","hold","slide","star") and isinstance(x["p"],int): T.setdefault(round(float(x["sec"]),4),[]).append(x)
    ts=sorted(T); run=[ts[0]]; best=[]; bb=[]; cur=[]
    for a,b in zip(ts,ts[1:]+[1e9]):
        if a>=end-20 and all(brk(x) for x in T[a]): cur=cur+[a] if cur and a-cur[-1]<=.13 else [a]; bb=max(bb,cur,key=len)
        else: cur=[]
        if b-a<=.095: run.append(b)
        else:
            r=[t for t in run if t>=end-20]; best=max(best,r,key=len); run=[b]
    g=np.diff(best) if len(best)>1 else np.array([0]); steps=[(T[b][0]["p"]-T[a][0]["p"])%8 for a,b in zip(best,best[1:])]
    st=sum(s in(1,7) for s in steps); tr=sum(T[a][0]["p"]==T[b][0]["p"] for a,b in zip(best,best[2:]))
    rows.append((len(best),c,end-(best[-1] if best else 0),float(np.median(g))*1000,st/max(1,len(steps)),tr/max(1,len(steps)-1),sum(brk(x) for t in best for x in T[t]),len(bb),end-(bb[-1] if bb else 0),sum(brk(x) for t in ts if t>=end-5 for x in T[t])))
print(len(rows),"charts; longest run of the last 20 s (gaps up to 95 ms): quarters",np.percentile([r[0] for r in rows],[25,50,75]),"| fastest-run step ms",np.percentile([r[3] for r in rows if r[0]>5],[25,50,75]).round())
print("breaks in the last 5 s: quarters",np.percentile([r[9] for r in rows],[25,50,75]),"| run of 4+ breaks in a row in the last 20 s:",sum(r[7]>=4 for r in rows))
for r in sorted(rows,key=lambda r:-r[0])[:16]: print("%4d notes %3.0f ms, ends %4.1f s before the end, steps %.0f%% trill %.0f%%, %d breaks  %s %s"%(r[0],r[3],r[2],100*r[4],100*r[5],r[6],r[1]["cid"],r[1]["title"]))
print("-- longest break runs")
for r in sorted(rows,key=lambda r:-r[7])[:14]:
    c=r[1]; print("%d breaks in a row, ends %.1f s before the end  %s %s"%(r[7],r[8],c["cid"],c["title"]))
