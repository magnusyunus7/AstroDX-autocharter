"""phr.py: phrases of liked 13+/14 charts near the song's tempo whose rhythm sits on the song's hits"""
import sys,json,pickle; from newsong_check import *
from autochart import corpus
K="KONSPIRASI"; hit=song(K).hit; H=np.array([[hit(b*4+q/4) for q in range(16)] for b in range(0,146)])
lab=json.load(open("data/labels.json",encoding="utf-8"))
NEW={1239,1265,1277,1266,1222}                    # newest versions, no popularity numbers yet
def pool():
    for c in corpus.load():
        l=lab.get(str(c["cid"]),{}); q=l.get("b50") or 0
        if c["level"] not in ("13+","14") or not((q>=.6 and l.get("label")!="unknown") or c["cid"] in NEW): continue
        n=sorted(c["notes"],key=flow.key); b=float(np.median([x["bpm"] for x in n]))
        for mul in (1,2,.5):
            if 118<=b/mul<=172: yield c,n,b,mul,q; break
def windows(L=2):
    for c,n,b,mul,q in pool():
        t=np.array([float(x["t"]) for x in n])/mul; N=int(t[-1]//4)
        for k in range(0,2*N):
            a=k*2; z=[(u-a,x) for u,x in zip(t,n) if a-.01<=u<a+L*4-.01]
            if len(z)<L*5: continue
            g=[u*4 for u,_ in z]
            if any(abs(v-round(v))>.02 for v in g) or any(abs(x["bpm"]-b)>1 for _,x in z): continue
            yield c,a/4*1.0,mul,q,[(int(round(v)),x) for v,(_,x) in zip(g,z)]
def fit(z,bar,L=2):
    h=H[bar:bar+L].ravel(); m={}
    for s,x in z: m.setdefault(s,[]).append(x)
    v=0
    for s,xs in m.items():
        need=.45 if s%4 else .5
        if s%2: need=.42
        strong=len(xs)>1 or any(x["k"]=="slide" for x in xs)
        v+=min(h[s],1.2)-need-(.25 if strong and h[s]<.55 else 0)
        if h[s]<.2: v-=1
    for s in range(0,L*16,4):
        if s not in m and h[s]>.8: v-=.4
    return v/ (L*8)
if __name__=="__main__":
    for b in range(1,138): print("%d|%s"%(b," ".join("".join("%d"%min(9,int(6*v)) for v in H[b][q*4:q*4+4]) for q in range(4))),end="   " if b%4 else "\n")
    p=[(c["cid"],c["title"][:28],round(b/mul),round(q,2)) for c,n,b,mul,q in pool()]; print("\n",len(p),p)
    W=list(windows()); print(len(W)); R=[]
    T=list(range(84,98))+list(range(102,137)) 
    for c,a,mul,q,z in W:
        sl=sum(x["k"]=="slide" for _,x in z); f=np.mean(sorted([fit(z,b) for b in T[::2]])[-12:]); R.append((f,sl,len(z),c["cid"],a,mul))
    pickle.dump(R,open("data/kon_phrases.pkl","wb")); R.sort(key=lambda r:-(r[0]+.03*r[1]))
    for r in R[:60]: print("%.2f slides %d notes %d  %s bar %.1f x%g"%r)
