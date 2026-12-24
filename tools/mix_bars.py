"""mix_bars.py SONG OUT.txt START SRC...   bar by bar, take the source whose bar leaves the fewest of the player's complaints. LOCK via env 'a-b,c' bars kept from START"""
import sys,os,time; sys.path.insert(0,'tools'); from newsong_check import *
from collections import Counter
W={"RULE":25,"heavy on a silent beat":5,"nothing on a silent beat":5,"star right after twin slides":6,"lone 16th":5,"16th run starts left":5,"slides on one line":5,"slide pulls the hand straight back":3,"touch doubled with a ring note":6,"touch and tap close in time and place":4,"busy other hand during hold":4,"rushed after slide":6}
def score(n,s,detail=False):
    if not n: return 0
    c=Counter()
    for x in feel(n,s):
        if x[0].startswith("hard"): c["hard"]+=30*(float(x[0].split()[-1])-.5)
        elif x[0].startswith("one hand"): c["onehand"]+=6
        elif x[0]=="unreadable": c["unread"]+=3*x[2]
        else: c[x[0]]+=W.get(x[0],3)
    try: c["holdruns"]+=3*len(flow._hold_runs(n))
    except Exception: pass
    B=CFG[s][2]; hit=song(s).hit; T={}
    for x in n: T.setdefault(round(float(x["t"])*4)/4,[]).append(x)
    ts=sorted(T)
    # one-button runs, chord-single alternation
    run=1
    for a,b in zip(ts,ts[1:]):
        pa={x["p"] for x in T[a]}; pb={x["p"] for x in T[b]}
        run=run+1 if len(pa)==1 and pa==pb and b-a<=.5 else 1
        if run>=3: c["onebutton"]+=2
    alt=0
    for a,b in zip(ts,ts[1:]):
        if b-a<=.5 and (len(T[a])==2)!=(len(T[b])==2): alt+=1
        else: alt=0
        if alt>=5: c["2121"]+=1.5
    for t in ts:                        # what the song hits hard and has no note, and the other way round
        if t%1==.5 and hit(t)<.3: c["quiet"]+=1.5
    for t in np.arange(ts[0]//1,ts[-1],.5):
        if hit(t)>=.85 and t%1==0 and round(t*4)/4 not in T: c["missed"]+=1.2
    v=np.asarray(handlm.surprise(n,path=handlm.GRADER))[:len(n)]; c["bits"]=.35*float(np.sum(v-2.0))
    c["notes"]=-.12*len(n)
    return (sum(c.values()),c) if detail else sum(c.values())
def bars_of(n):
    B={}
    for x in n: B.setdefault(int(float(x["t"])//4+1e-9),[]).append(x)
    return B
def join(P,a,b): return sorted([x for k in range(a,b+1) for x in P.get(k,[])],key=flow.key)
if __name__=="__main__":
    s,out,start=sys.argv[1:4]; src={os.path.basename(p):bars_of(load(p,s)) for p in sys.argv[3:]}; P=dict(src[os.path.basename(start)]); N=max(max(q) for q in src.values()); lock=set()
    for w in os.environ.get("LOCK","").split(","):
        if w: a,b=(w.split("-")+[w])[:2]; lock|=set(range(int(a),int(b)+1))
    who={k:os.path.basename(start) for k in range(N+1)}; t0=time.time(); tot=lambda: score(join(P,0,N),s,True)
    z=tot(); print("start %.1f"%z[0],{k:round(v,1) for k,v in z[1].items()},flush=True)
    for rnd in range(3):
        ch=0
        for L in (2,1):
            for k in range(0,N+2-L):
                if any(j in lock for j in range(k,k+L)): continue
                a,b=max(0,k-2),min(N,k+L+1); base=score(join(P,a,b),s); best=None
                for nm,q in src.items():
                    if all(who[j]==nm for j in range(k,k+L)): continue
                    R=dict(P); R.update({j:q.get(j,[]) for j in range(k,k+L)})
                    v=score(join(R,a,b),s)
                    if v<base-.8 and (best is None or v<best[0]): best=(v,nm,R)
                if best:
                    P=best[2]; ch+=1
                    for j in range(k,k+L): who[j]=best[1]
        z=tot(); print("round",rnd,"changes",ch,"score %.1f"%z[0],{k:round(v,1) for k,v in z[1].items()},"%.0fs"%(time.time()-t0),flush=True)
        if not ch: break
    n=join(P,0,N); open(out,"w",encoding="utf-8").write(simai.write_chart(n,CFG[s][2])); check_(n,s); print(Counter(who.values()))
