"""python tools/tap_phrases.py [bpm_lo bpm_hi] [16|12]   tap-heavy two-bar phrases (at most 2 slides) of liked official 14/14+ charts, by rhythm"""
import site,sys,os; sys.path.append(site.getusersitepackages()); W=os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(W); sys.path[:0]=['.','tools']
import json, numpy as np
from fractions import Fraction as Fr
from collections import defaultdict, Counter
from autochart import corpus, simai
lo,hi=(float(sys.argv[1]),float(sys.argv[2])) if len(sys.argv)>2 else (168,200); g=int(sys.argv[3]) if len(sys.argv)>3 else 16
A=json.load(open('data/liked.json',encoding='utf-8')); out=[]
for c in corpus.load():
    k=str(c['cid']); a=A.get(k) or {}; ds=a.get('ds') or 0
    if not (c['level'] in('14','14+') or 13.9<=ds<14.9) or (a.get('liked') or 0)<.6: continue
    B=defaultdict(list)
    for x in c['notes']: B[int((float(x['t'])+1e-4)//4)].append(x)
    for b in range(4,max(B)-1):
        z=B[b]+B[b+1]
        if len(z)<17 or len({x['bpm'] for x in z})>1 or not lo<=z[0]['bpm']<=hi: continue
        T=sorted({round(float(x['t'])-4*b,3) for x in z}); on=all(min(abs(t*g/4-round(t*g/4)),1)<.02 for t in T); sl=sum(len(x.get('slides') or []) for x in z)
        if not on or sl>2: continue
        holds=sum(x['k']=='hold' for x in z); dbl=len(z)-len(T); jack=sum(1 for p,q in zip(z,z[1:]) if p['p']==q['p'] and p['t']!=q['t'])
        if jack>2: continue
        out.append((a.get('liked') or 0,len(z),k,b,c['title'],c['level'],z[0]['bpm'],sl,holds,dbl,z))
out.sort(key=lambda q:-(q[0]+.02*min(q[1],24)+.03*q[8])); seen=Counter(); n=0
for lk,N,k,b,t,lv,bpm,sl,ho,db,z in out:
    if seen[k]>=3: continue
    seen[k]+=1; n+=1
    if n>45: break
    s=[simai.write_chart([dict(x,t=Fr(x['t']).limit_denominator(96)-4*i) for x in z if 4*i-1e-4<=float(x['t'])<4*i+4-1e-4],bpm).split('\n')[0].split(')')[-1] for i in(b,b+1)]
    print('%s b%d %s %s %gbpm n%d sl%d h%d d%d liked%.2f\n   %s || %s'%(k,b,t,lv,bpm,N,sl,ho,db,lk,*s))
