"""How the 87 official 14+ charts are built, and what the ones near 180 BPM with triplet rhythm do. usage: ref14plus.py part/parts"""
import site,sys,os; sys.path.append(site.getusersitepackages()); os.environ['LOKY_MAX_CPU_COUNT']='4'
import warnings; warnings.filterwarnings('ignore')
W=os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(W); sys.path[:0]=['.','tools']
import json, pickle, numpy as np
from collections import Counter, defaultdict
from multiprocessing import Pool
def row(c):
    from autochart import difficulty, feel, flow, player
    import kon_comfort, bankfaults
    n=sorted(c['notes'],key=flow.key); m=n[-1]['sec']/60; T=defaultdict(list)
    for x in n: T[round(float(x['sec']),3)].append(x)
    ts=np.array(sorted(T)); gap=np.diff(ts); S=[(x,z) for x in n for z in x.get('slides') or []]
    r=dict(cid=c['cid'],title=c['title'],bpm=float(np.median([x['bpm'] for x in n])),n=len(n),sec=n[-1]['sec']-n[0]['sec'])
    beat=np.array([float(x['t'])%1 for x in n]); r['trip']=float(np.mean([min(abs(b-q) for q in(1/3,2/3,1/6,5/6))<.02 for b in beat])); r['six']=float(np.mean([min(abs(b-q) for q in(.25,.75))<.02 for b in beat]))
    r['onsets_s']=len(ts)/(m*60); w=[((ts>=t)&(ts<t+10)).sum()/10 for t in np.arange(0,ts[-1]-10,1)]; r['peak10']=float(max(w)); r['calm10']=float(np.percentile(w,10))
    pw=[sum(len(T[q]) for q in ts[(ts>=t)&(ts<t+10)])/10 for t in np.arange(0,ts[-1]-10,1)]; r['press_s']=len(n)/(m*60); r['presspeak']=float(max(pw))
    r['fast']=float((gap<.095).mean()); r['fast_run']=0; k=0
    for g in gap: k=k+1 if g<.13 else 0; r['fast_run']=max(r['fast_run'],k+1)
    r['minrun_ms']=float(np.percentile(gap,2)*1000); r['chord']=float(np.mean([len(v)>1 for v in T.values()]))
    r['slides_min']=len(S)/m; r['hold']=np.mean([x['k'] in('hold','thold') for x in n]); r['touch']=np.mean([x['k'] in('touch','thold') for x in n]); r['brk_min']=(sum(bool(x.get('br')) for x in n)+sum(bool(z.get('br')) for _,z in S))/m; r['ex']=np.mean([bool(x.get('ex')) for x in n])
    r['slide_ms']=float(np.median([float(z['dur'])*60/x['bpm']*1000 for x,z in S])) if S else 0
    r['shapes']=dict(Counter(z['segs'][0][0] for _,z in S)); r['chain']=np.mean([len(z['segs'])>1 for _,z in S]) if S else 0
    r['est']=float(difficulty.estimate(n)); r['feels']=float(feel.plays_like(n)); sim=player.simulate(n); r['fault']=sum(w for *_,w in bankfaults.spots(n,sim))/m; r['comfort']=sum(z[3] for z in kon_comfort.flags(n))/m
    r['rest']=float((gap>.9).sum()/m)
    return r
if __name__=='__main__':
    from autochart import corpus
    C=[c for c in corpus.load() if c['level']=='14+' or c['cid'] in(533,)]; i,k=map(int,sys.argv[1].split('/')); C=C[i::k]
    with Pool(4) as p: R=p.map(row,C,chunksize=2)
    pickle.dump(R,open('data/ref14plus_part%d.pkl'%i,'wb')); print(len(R))
