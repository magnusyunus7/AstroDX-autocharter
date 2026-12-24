"""Spins in official charts: runs over neighbouring buttons in one direction. spin = 8+ covering the ring, half = 4-7.
  python tools/spin_search.py            table of charts with the most spins
"""
import sys,json; sys.path.insert(0,"."); from autochart import corpus
import numpy as np
NAMED="ぐるぐるWASH|City Escape|KONNAN|スカーレット警察|光線チューニング|Jouez|アトロポス|Cthugha|BaBan|BADDEST|Baddest|WARNING|Oshama|CYBER Sparks|GO BACK 2|Like the Wind|天火明命|分からない|プナイプナイせんそう|夜明けまであと|FLOWER|Prophesy|ロールプレイング|ワンダーパンダ|んっあっあっ|廻廻奇譚|彗星ハネ|Glorious Crown|Scatman|SCATMAN|Aiolos|Fragrance|LOVE.*SHOT|腐れ外道"
def runs(notes,fast=.26):
    """[(first index, length, direction, seconds per step, beats per step)] over ring taps/holds/stars"""
    n=[(i,x) for i,x in enumerate(notes) if isinstance(x["p"],int)]; T={}
    for i,x in n: T.setdefault(round(x["sec"],3),[]).append((i,x["p"]))
    ts=sorted(T); out=[]; live=[]
    for a,b in zip(ts,ts[1:]):
        dt=b-a; new=[]
        for i,p in T[b]:
            for j,q in T[a]:
                d=(p-q)%8; d=1 if d==1 else -1 if d==7 else 0
                if not d or dt>fast: continue
                ext=[r for r in live if r["last"]==j and r["d"]==d and abs(r["dt"]-dt)<.012]
                r=dict(ext[0],n=ext[0]["n"]+1,last=i,idx=ext[0]["idx"]+[i]) if ext else dict(n=2,d=d,dt=dt,last=i,idx=[j,i]); new.append(r)
        for r in live:
            if not any(r["idx"]==q["idx"][:len(r["idx"])] for q in new) and r["n"]>=4: out.append(r)
        live=new
    return out+[r for r in live if r["n"]>=4]
if __name__=="__main__":
    import re
    lab=json.load(open("data/labels.json",encoding="utf-8")); R=[]
    for c in corpus.load():
        if c["level"] not in("12","12+","13","13+","14"): continue
        n=sorted(c["notes"],key=lambda x:x["sec"]); r=runs(n); f=[x for x in r if x["n"]>=8]; h=[x for x in r if 4<=x["n"]<8]
        R.append((len(f),len(h),c,np.median([x["dt"] for x in f]) if f else 0,max([x["n"] for x in r] or [0]),lab.get(str(c["cid"]),{}).get("b50")))
    P=lambda r:print("%3d spins %3d half  step %.3fs longest %2d  %s %s %s [%s] bpm %s b50 %s n%d"%(r[0],r[1],r[3],r[4],r[2]["cid"],r[2]["title"][:34],r[2]["level"],r[2]["charter"],r[2]["wholebpm"],None if r[5] is None else round(r[5],2),len(r[2]["notes"])))
    print("named by players"); [P(r) for r in R if re.search(NAMED,r[2]["title"])]
    print("most spins, 13-14"); [P(r) for r in sorted(R,key=lambda r:-(r[0]*2+r[1]*.5)) if r[2]["level"] in("13","13+","14")][:0]
    for r in sorted([r for r in R if r[2]["level"] in("13","13+","14")],key=lambda r:-(r[0]*2+r[1]*.4))[:28]: P(r)
