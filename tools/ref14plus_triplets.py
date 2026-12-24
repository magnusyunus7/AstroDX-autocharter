"""real triplet passages (2 bars) from official charts of 13.7+ whose 12ths are about as fast as ours (111 ms)"""
import site,sys,os; sys.path.append(site.getusersitepackages()); W=os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(W); sys.path[:0]=['.','tools']
import json, numpy as np
from fractions import Fraction as Fr
from collections import defaultdict
from autochart import corpus, simai
A=json.load(open('data/liked.json',encoding='utf-8')); out=[]
for c in corpus.load():
    k=str(c['cid']); a=A.get(k) or {}; ds=a.get('ds')
    if not (c['level'] in('14','14+','15') or (ds or 0)>=13.8 or k=='533'): continue
    n=c['notes']; last=int(float(n[-1]['t'])//4)+1; B=defaultdict(list)
    for x in n: B[int((float(x['t'])+1e-4)//4)].append(x)
    for b in range(0,last-1):
        z=B[b]+B[b+1]
        if len(z)<10: continue
        bpm=z[0]['bpm']
        if len({x['bpm'] for x in z})>1: continue
        T=sorted({round(float(x['t'])-4*b,3) for x in z}); f=[min(abs(t%1-q) for q in(1/3,2/3))<.02 for t in T]; g=[min(abs(t%1-q) for q in(1/6,5/6))<.02 for t in T]; s=[min(abs(t%1-q) for q in(.25,.75))<.02 for t in T]
        if sum(f)<5 or np.mean(s)>.12 or not 140<=bpm<=250: continue
        sl=sum(len(x.get('slides') or []) for x in z); sec=8*60/bpm
        out.append(dict(k=k,b=b,bpm=bpm,t=c['title'],lv=c['level'],ds=ds,liked=a.get('liked') or 0,on=len(T)/sec,n=len(z)/sec,sl=sl,tr=np.mean(f),z=z,sp=np.mean(g)))
print(len(out)); from collections import Counter
print(Counter((q['k'],q['t'][:20],q['lv'],round(q['bpm'])) for q in out).most_common(40))
def show(q):
    try: tx=[]; 
    except: pass
    r=[]
    for i in(0,1):
        z=[dict(x,t=Fr(x['t']).limit_denominator(96)-4*(q['b']+i)) for x in q['z'] if 4*(q['b']+i)<=float(x['t'])+1e-4<4*(q['b']+i)+4]
        try: s=simai.write_chart(z,q['bpm']).split('\n')[0]; r.append(s[s.index('{'):])
        except Exception as e: r.append('?')
    return ' || '.join(r)
def top(name,key,N,flt=lambda q:True):
    print('=====',name); seen=Counter(); m=0
    for q in sorted(filter(flt,out),key=key,reverse=True):
        if seen[q['k']]>=3 or (q['k'],q['b']-1) in seen: continue
        seen[q['k']]+=1; seen[(q['k'],q['b'])]+=1; m+=1; print('%s b%d %s %s ds%s %.0fbpm on%.1f n%.1f sl%d liked%.2f\n     %s'%(q['k'],q['b'],q['t'][:22],q['lv'],q['ds'],q['bpm'],q['on'],q['n'],q['sl'],q['liked'],show(q)))
        if m>=N: break
band=lambda q:150<=q['bpm']<=225
top('slides + triplets',lambda q:q['sl']*.5+q['n']*.25+q['liked']*2,26,lambda q:band(q) and q['sl']>=2)
top('dense triplet taps',lambda q:q['n']+2*q['liked'],22,lambda q:band(q) and q['sl']<=1)
