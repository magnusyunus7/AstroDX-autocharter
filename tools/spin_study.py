"""How official charts use spins: speed, share of the notes, place in the bar and phrase, what comes before and what they land on."""
import sys,json; sys.path.insert(0,"."); sys.path.insert(0,"tools"); from spin_search import *; from collections import Counter
lab=json.load(open("data/labels.json",encoding="utf-8"))
def spins(n,fast=.135,least=4):
    "fast runs, each note counted once, longest first"
    used=set(); out=[]
    for r in sorted(runs(n,fast),key=lambda r:-r["n"]):
        if r["n"]>=least and not used&set(r["idx"]): used|=set(r["idx"]); out.append(r)
    return sorted(out,key=lambda r:r["idx"][0])
def kinds(n,rs):
    "full = 8+, half = 4-7, transfer = a half that hands over to another run of 4+ within one step, other direction or jump"
    out=[]
    for a in rs: out.append("full" if a["n"]>=8 else "half")
    for i,(a,b) in enumerate(zip(rs,rs[1:])):
        g=n[b["idx"][0]]["sec"]-n[a["idx"][-1]]["sec"]
        if a["n"]<8 and b["n"]<8 and g<=1.3*a["dt"]: out[i]=out[i+1]="transfer"
    return out
if __name__=="__main__":
    q=lambda v:" ".join("%.3g"%x for x in np.percentile(v,[10,25,50,75,90])) if len(v) else "-"
    for lv in("13","13+"):
        sh=[];pm=[];slow=[];dt=[];K=Counter();nsp=0;start=Counter();land=Counter();what=Counter();before=[];gap=[];bar4=Counter();L=Counter();rel=[];ncharts=0;withfull=0; anysp=0
        for c in corpus.load():
            if c["level"]!=lv or (lab.get(str(c["cid"]),{}).get("b50") or 0)<.6: continue
            n=sorted(c["notes"],key=lambda x:x["sec"]); rs=spins(n); ks=kinds(n,rs); ncharts+=1; dur=n[-1]["sec"]-n[0]["sec"]
            sl=[r for r in spins(n,.27) if r["dt"]>.135 and r["n"]>=6]
            sh.append(100*sum(r["n"] for r in rs)/len(n)); slow.append(100*sum(r["n"] for r in sl)/len(n)); pm.append(60*len(rs)/dur); withfull+="full" in ks; anysp+=bool(rs)
            t=np.array([x["sec"] for x in n])
            for r,k in zip(rs,ks):
                K[k]+=1; L[r["n"]]+=1; dt.append(r["dt"]); a=n[r["idx"][0]]; z=n[r["idx"][-1]]; start[round(float(a["t"])%4*4)/4]+=1
                nx=[x for x in n if x["sec"]>z["sec"]+.01]; 
                if nx:
                    g=nx[0]["sec"]-z["sec"]; gap.append(g/r["dt"]); ch=[x for x in nx if x["sec"]<nx[0]["sec"]+.01]; what["double" if len(ch)>1 else ch[0]["k"]]+=1; e=nx[0] if g<1.5*r["dt"] else z; land[round(float(e["t"])%4*4)/4]+=1
                    bar4[int(float(e["t"])+.01)//4%4]+= (float(e["t"])%4<.1)
                p=[x for x in n if x["sec"]<a["sec"]-.01]; 
                if p: before.append((a["sec"]-p[-1]["sec"])/r["dt"])
                w=lambda lo,hi:((t>=lo)&(t<hi)).sum()/(hi-lo); rel.append(w(a["sec"]-3,a["sec"]-.01)/max(.1,len(n)/dur))
        print("== level",lv,"popular charts",ncharts,"| with any fast run %d, with a full spin %d"%(anysp,withfull))
        print(" percentiles 10 25 50 75 90"); print(" share of notes in fast runs %",q(sh)); print(" share in slow 8th rings (6+) %",q(slow)); print(" fast runs per minute",q(pm)); print(" seconds per step",q(dt)); print(" length",dict(sorted(L.items()))); print(" kinds",dict(K))
        print(" starts on beat",start.most_common(8)); print(" lands on beat",land.most_common(8)); print(" next thing",what.most_common()); print(" gap to next, in steps",q(gap)); print(" gap before, in steps",q(before)); print(" pace in the 3 s before / chart average",q(rel)); print(" landing on bar line: which bar of 4",dict(bar4))
    n=sorted(simai.parse_chart(open("data/jeans_chart.txt",encoding="utf-8").read())[0],key=lambda x:x["sec"]) if False else None
