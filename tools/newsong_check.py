"""Check a finished chart against what the player has complained about so far.

  python tools/newsong_check.py "KONSPIRASI" check            (a folder in out/)
  python tools/newsong_check.py "KONSPIRASI" check OTHER.txt   (another chart text for the same song)
  python tools/newsong_check.py "KONSPIRASI" show out/KONSPIRASI/maidata.txt 0:58-1:06
"""
import sys,os,pickle,warnings; warnings.filterwarnings("ignore"); sys.path.insert(0,"."); sys.path.insert(0,"tools")
import numpy as np
from autochart import flow,check,player,handlm,compact,rules,clear,beat,ease,difficulty,simai
import re
class _Cfg(dict):
    def __missing__(self,s):
        m=open("out/%s/maidata.txt"%s,encoding="utf-8").read(); g=lambda k:float(re.search("&%s=([0-9.]+)"%k,m).group(1)); self[s]=(next(q for q in ("out/%s/track.mp3"%s,"out/%s/track.ogg"%s) if os.path.exists(q)),g("first"),g("wholebpm")); return self[s]
CFG=_Cfg()
def song(s):
    p="data/beat_%s.pkl"%s
    if os.path.exists(p): return pickle.load(open(p,"rb"))
    x=beat.Song(*CFG[s]); pickle.dump(x,open(p,"wb")); return x
def load(p,s):
    if p.endswith(".pkl"): n=pickle.load(open(p,"rb"))[0]
    else:
        t=open(p,encoding="utf-8").read(); n=simai.parse_chart(t.split("&inote_5=")[1] if "&inote_5=" in t else t)[0]
    return sorted(n,key=flow.key)
def tm(t): return "%d:%05.2f"%(t//60,t%60)
def where(t,s): _,F,B=CFG[s]; q=t/(60/B); return "%s b%d+%.2f"%(tm(t+F),int(q+1e-6)//4,(q+1e-6)%4)
def feel(n,s,quiet=False):
    """the player's own complaints, one line each"""
    _,F,B=CFG[s]; spb=60/B; e8=spb/2; hit=song(s).hit; out=[]; sim=player.simulate(n); M=sim["moves"]
    for x in compact.soon_after(n): out.append(("star right after twin slides",x))
    for x in compact.lone(n,hit): out.append(("lone 16th",x))
    for x in compact.left_runs(n): out.append(("16th run starts left",x))
    for x in compact.one_line(n): out.append(("slides on one line",x))
    for x in compact.rushed_back(n): out.append(("slide pulls the hand straight back",x))
    P=lambda p:np.array(player.pos_of(p)[:2]); T=[x for x in n if x["k"] in("touch","thold")]
    for x in T:
        for y in n:
            d=y["sec"]-x["sec"]
            if y["k"] in("tap","hold","slide"):
                if abs(d)<.02: out.append(("touch doubled with a ring note",where(x["sec"],s),x["p"],y["p"]))
                elif abs(d)<e8*1.1 and np.hypot(*(P(x["p"])-P(y["p"])))<.6: out.append(("touch and tap close in time and place",where(x["sec"],s),x["p"],y["p"],round(d,2)))
    pr=sorted(((n[m["i"]]["sec"],m["hand"],n[m["i"]]["p"]) for m in M if m["kind"]!="slide"),key=lambda q:(q[0],q[1],str(q[2])))
    for m in M:
        x=n[m["i"]]
        if m["kind"]!="slide" and x["k"] in("hold","thold"):
            g=[q for q in pr if q[1]!=m["hand"] and x["sec"]+.02<q[0]<flow._end(x)-.02]; gp=[b[0]-a[0] for a,b in zip(g,g[1:])]
            if gp and min(gp)<e8*.8 or len(g)>=4: out.append(("busy other hand during hold",where(x["sec"],s),x["p"],[q[2] for q in g]))
    cur=[]
    for q in pr+[(1e9,9,0)]:
        if cur and q[1]==cur[-1][1] and q[0]-cur[-1][0]<e8*1.15: cur.append(q); continue
        if len(cur)>=6: out.append(("one hand alone, %d fast presses"%len(cur),where(cur[0][0],s),"LR"[cur[0][1]],[c[2] for c in cur]))
        cur=[q]
    for x in beat.spots(n,hit):
        if x[1] in("heavy","nothing"): out.append((x[1]+" on a silent beat",where(float(x[0])*spb,s)))
    for m in sorted(M,key=lambda m:-m["effort"])[:60]:
        if m["effort"]>=.55: out.append(("hard move %.2f"%m["effort"],where(m["t"],s),n[m["i"]]["p"],"LR"[m["hand"]]))
    for x in clear.faults(n,sim): out.append(("unreadable",)+tuple(x[1:])+(where(x[0],s),))
    for x in rules.check(n):
        if x["sev"]>=1: out.append(("RULE",x))
    for r in ease.rushed(n,sim): out.append(("rushed after slide",r))
    return out
def check_(n,s,lv="13+"):
    sim=player.simulate(n); rows=check.flow_rows(n)
    try: rows+=check.sight_rows(n,lv)
    except TypeError: rows+=check.sight_rows(n)
    print("  notes",len(n),"est %.2f"%difficulty.estimate(n),"bits %.2f"%handlm.surprise(n,path=handlm.GRADER).mean(),"right hand %.0f%%"%(100*np.mean([m["hand"] for m in sim["moves"]])))
    for r in rows:
        if not r["inside"]: print("  outside:",r["label"][:80],r["value"],r["range"])
if __name__=="__main__":
    s,cmd=sys.argv[1:3]; _,F,B=CFG[s]; spb=60/B
    if cmd=="check":
        for p in sys.argv[3:] or ["out/%s/maidata.txt"%s]:
            n=load(p,s); print("==",os.path.basename(p)); check_(n,s); f=feel(n,s); c={}
            for x in f: c.setdefault(x[0] if not x[0].startswith("hard") else "hard move",[]).append(x[1:])
            for k,v in c.items(): print("  %s: %d"%(k,len(v)),v[:40])
    if cmd=="sum":
        for p in sys.argv[3:]:
            n=load(p,s); print("==",os.path.basename(p)); check_(n,s); f=feel(n,s); c={}
            for x in f: c[x[0] if not x[0].startswith(("hard","one hand")) else x[0][:8]]=c.get(x[0] if not x[0].startswith(("hard","one hand")) else x[0][:8],0)+1
            print("  ",c)
    if cmd=="txt":
        n=load(sys.argv[3],s); open(sys.argv[4],"w",encoding="utf-8").write(simai.write_chart(n,B))
    if cmd=="show":
        n=load(sys.argv[3],s); hit=song(s).hit; M=player.simulate(n)["moves"]; H={}
        for m in M: H.setdefault((m["i"],m["kind"]=="slide"),m)
        sec=lambda w:(int(w.split(":")[0])*60+float(w.split(":")[1]) if ":" in w else float(w))-F
        for w in sys.argv[4:]:
            a,b=[sec(v) for v in w.split("-")]; R={}; print("---",w)
            for i,x in enumerate(n):
                if a<=x["sec"]<=b:
                    m=H.get((i,False)); t=""
                    for z in x.get("slides") or []: t+="*"+"".join("%s%s"%g for g in z["segs"])
                    if t: u,v=flow._trace(x); k=H.get((i,True)); t+="[%s %.2f-%.2f]"%("LR"[k["hand"]] if k else "?",u/spb%4,v/spb%4)
                    if x["k"] in("hold","thold"): t="h[to %.2f]"%(flow._end(x)/spb%4)
                    R.setdefault(round(x["sec"]/spb,3),[]).append("%s%s%s %s%.2f"%(x["p"],"!" if x.get("br") else "",t,"LR"[m["hand"]] if m else "?",m["effort"] if m else 0))
            for q in sorted(R): print(" b%3d+%.2f %s hit %.2f  %s"%(q//4,q%4,tm(q*spb+F),hit(q),"   ".join(R[q])))
