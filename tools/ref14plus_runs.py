"""how fast and how long the spins of official 13+/14/14+/15 charts are, and how many touch notes sit in slow parts"""
import site,sys,os; sys.path.append(site.getusersitepackages()); sys.path[:0]=['.','tools']
import numpy as np
from autochart import corpus
from collections import defaultdict
R=defaultdict(list); ex=[]
for c in corpus.load():
    if c['level'] not in('13+','14','14+','15'): continue
    n=[x for x in c['notes'] if x['k'] in('tap','hold')]; T=sorted({round(float(x['sec']),4) for x in n})
    best={}
    for lim in (.050,.058,.070,.086):
        k=1;m=1;at=0
        for a,b in zip(T,T[1:]):
            k=k+1 if b-a<=lim else 1
            if k>m: m=k;at=b
        best[lim]=m
        if lim==.058 and c['level']=='14+' and m>=6: ex.append((m,c['cid'],c['title'],round(at,1),round(float(n[0]['bpm']))))
    R[c['level']].append([best[l] for l in(.050,.058,.070,.086)])
for l,v in R.items():
    v=np.array(v); print(l,len(v),'longest run, share of charts with >=4/8/12/16 at gap <=50,58,70,86 ms:',[[round(float((v[:,i]>=q).mean()),2) for q in(4,8,12,16)] for i in range(4)])
print(sorted(ex,key=lambda q:-q[0])[:15])
