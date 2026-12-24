"""fill.py IN OUT A B LOCK : replace weak bars in A..B with liked-chart phrases (2 bars, then 1) when it helps"""
import sys,copy; a0=sys.argv[1:]; from phrase_search import *; import mix_bars as M
from fractions import Fraction as Fr
src,out,A,B_,lock=a0; A=int(A);B_=int(B_); L=set()
for w in lock.split(","):
    if w: x,y=(w.split("-")+[w])[:2]; L|=set(range(int(x),int(y)+1))
MIR={"lr":lambda p:9-p,"ud":lambda p:{1:4,2:3,3:2,4:1,5:8,6:7,7:6,8:5}[p],"id":lambda p:p}
import re
def turn(txt,f,flip):
    def one(tok):
        s=re.sub(r"\[[^\]]*\]",lambda m:m.group(0).translate({ord(str(i)):chr(0xE000+i) for i in range(10)}),tok)
        s=re.sub(r"[1-8]",lambda m:str(f(int(m.group(0)))),s)
        if flip: 
            for x,y in (("p","q"),("s","z"),("<",">")): s=s.replace(x,"\0").replace(y,x).replace("\0",y)
        return s.translate({0xE000+i:str(i) for i in range(10)})
    return one(txt)
sys.argv=["x","1","1"]; from phrase_show import scaled,text,C
def phrase(cid,a,mul,LL,how):
    n=scaled(text(cid,a,mul,LL),mul); o=[]
    f=MIR[how]
    for x in n:
        y=copy.deepcopy(x); s=simai.note_to_simai(x)
        if how=="id": t=s
        elif how=="lr": t=turn(s,f,True)
        else:
            if "<" in s or ">" in s: return None
            t=turn(s,f,True)
        o.append((x["t"],t))
    return o
def build(o,bar):
    P={}; 
    for t,s in o: P.setdefault(int(round(float(t)*4)),[]).append(s)
    N=max(P)//16+1; txt=""
    for q in range(16*N): txt+="/".join(P.get(q,[]))+","
    n,inf=simai.parse_chart("(140){16}"+txt+"E"); 
    if inf.get("errors"): return None
    for x in n: x["t"]=x["t"]+bar*4; x["sec"]=x["sec"]+bar*4*60/140
    return n
n=load(src,K); P=M.bars_of(n); target=lambda k:(12.0 if k>=83 else 10.6)-(3.5 if k in (14,22,23,38,39,47,55,62,63,90,91,107,115,123,130,131) else 0)
def val(P,k,LL):
    w=join=M.join(P,max(0,k-2),k+LL+1); v=M.score(w,K); 
    for j in range(k,k+LL):
        q=P.get(j,[]); sl=sum(x["k"]=="slide" for x in q); T=len({float(x["t"]) for x in q}); v+=1.1*max(0,target(j)-len(q))+.8*max(0,len(q)-target(j)-2.5)-1.3*min(sl,3)+ (2 if sl==0 else 0)
        v+=3*sum(float(x["t"])*4%4 in(1,3) and hit(float(x["t"]))<.42 for x in q)
        if T<4: v+=4
    return v
W={2:list(windows(2)),1:[]}
W[2]=[(w[0]["cid"],)+tuple(w[1:]) for w in W[2] if all(x["k"] not in("touch","thold") for _,x in w[4])]
used={}
for rnd in range(2):
    for LL in (2,):
        for k in range(A,B_):
            if k in L or k+1 in L: 
                js=[k] if k not in L else []
                if not js: continue
                LL2=1
            else: LL2=2
            base=val(P,k,LL2); c=[]
            for (cid,a,mul,q,z) in W[2]:
                z2=[(s,x) for s,x in z if s<LL2*16]
                if len(z2)<LL2*6 or used.get((cid,int(a)),0)>0: continue
                sl=sum(x["k"]=="slide" for _,x in z2); f=fit(z2,k,LL2)
                c.append((f+.05*min(sl,3*LL2)/LL2+.012*min(len(z2)/LL2,13),cid,a,mul))
            c.sort(reverse=True); best=None
            for f,cid,a,mul in c[:45]:
                for how in ("id","lr"):
                    o=phrase(cid,a,mul,LL2,how)
                    if not o: continue
                    m=build(o,k)
                    if not m: continue
                    Q=dict(P); ok=True
                    for j in range(k,k+LL2): Q[j]=[x for x in m if int(float(x["t"])//4+1e-9)==j]
                    try: v=val(Q,k,LL2)
                    except Exception: continue
                    if v<base-2 and (best is None or v<best[0]): best=(v,cid,a,how,Q)
            if best:
                P=best[4]; used[(best[1],int(best[2]))]=1; print("bar %d-%d <- %s %s bar %.1f %s  %.1f -> %.1f"%(k,k+LL2-1,best[1],C[best[1]]["title"][:16],best[2],best[3],base,best[0]),flush=True)
import json; json.dump({str(k):simai.write_chart([dict(x,t=x["t"]-k*4) for x in P.get(k,[])],140) if P.get(k) else "" for k in range(A,B_+1)},open(out+".json","w"))
open(out,"w",encoding="utf-8").write(simai.write_chart(M.join(P,0,max(P)),140))
