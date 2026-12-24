"""how heavy each bar of a song sounds, and how heavy its chart is there.

python tools/energy.py learn            learn from the official 13+ to 14+ charts with audio which sounds charters answer with load -> data/energy_model.npz
python tools/energy.py check KEY|DIR CHART.txt     the song's wanted load against the chart's, bar by bar and by phrase of 4
Load of a bar = hand work: every press 1 (a pair 2), a break .15 more, a tracing hand 1 a beat, and the part of the presses a hand makes within 175 ms of its last one counts half again."""
import os,sys,json,site; sys.path.append(site.getusersitepackages()); os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path[:0]=['.','tools']
import numpy as np
FEAT=('loud','flux','low','mid','high','bright','hits')
from autochart.energy import design,load,places,smooth,sound,z  # noqa: E402
from autochart import energy as _energy  # noqa: E402
def one(c):
    try:
        A=json.load(open('data/audio/index.json',encoding='utf-8'))[str(c['cid'])]; bpm=c['notes'][0]['bpm']; bar=240/bpm; bar*=2 if bar<1.05 else 1
        n=c['notes']; t0=n[0]['sec']; e=t0-(t0%bar); edges=np.arange(e,n[-1]['sec']+bar,bar); F=sound('data/audio/'+A['file'],edges+c['first']); return c['cid'],c['title'],c['level'],F,load(n,edges)
    except Exception as x: return c['cid'],c['title'],c['level'],None,repr(x)
def check(track,chart,first=2.0,cache=None,show=True,phrase=4,F=None):
    """autochart.energy.compare for a chart file, with the sound features kept in `cache`"""
    from autochart import simai
    n=simai.parse_chart(open(chart,encoding='utf-8').read().split('&inote_5=')[-1])[0]
    if F is None and cache and os.path.exists(cache): F=np.load(cache)
    c=_energy.compare(n,track,first,F=F,phrase=phrase)
    if cache and F is None: np.save(cache,c['F'])
    if show:
        up,dn,q=c['up'],c['down'],c['q']
        print('%s: chart follows the sound %.2f (official 14+ middle half .47-.68) | loudest quarter carries %.2f x the quietest (official 1.72-2.51)'%(chart,c['r'],c['ratio'])); print('sound steps up %d times, chart lighter %d times; steps down %d times, chart heavier %d times'%(up.sum(),(q[up]<-.05).sum(),dn.sum(),(q[dn]>.05).sum()))
    return c
def learn():
    """the weights from the official charts whose audio is in data/audio; prints how well they foretell songs they have not seen"""
    import pickle
    from multiprocessing import Pool
    from autochart import corpus
    have={os.path.splitext(f)[0] for f in os.listdir('data/audio')}; C=[c for c in corpus.load() if str(c['cid']) in have and c['level'] in('13+','14','14+')]
    with Pool(5) as p: R=sorted((r for r in p.imap_unordered(one,C,chunksize=4) if r[3] is not None and np.isfinite(r[3]).all() and len(r[4])>30),key=lambda r:str(r[0]))
    pickle.dump(R,open('data/energy_official.pkl','wb')); D=[(r[3][:len(r[4])],r[4][:len(r[3])]) for r in R]; lv=np.array([r[2] for r in R]); X=[design(F) for F,L in D]; Y=[z(smooth(L)) for F,L in D]
    def fit(ix,lam=30): A=np.vstack([X[i] for i in ix]); y=np.hstack([Y[i] for i in ix]); m=A.mean(0); return np.linalg.solve((A-m).T@(A-m)+lam*np.eye(A.shape[1]),(A-m).T@(y-y.mean())),m,y.mean()
    perm=np.random.default_rng(0).permutation(len(D)); cv=np.zeros(len(D))
    for k in range(8):
        w,m,y0=fit(np.setdiff1d(perm,perm[k::8]))
        for i in perm[k::8]: cv[i]=np.corrcoef((X[i]-m)@w+y0,Y[i])[0,1]
    w,m,y0=fit(range(len(D))); np.savez('data/energy_model.npz',w=w,m=m,y0=y0); print(len(D),'songs')
    for l in('13+','14','14+'): print(l,'how close on unseen songs, 25/50/75%',np.percentile(cv[lv==l],(25,50,75)).round(2))
if __name__=='__main__' and sys.argv[1:2]==['learn']: learn()
if __name__=='__main__' and len(sys.argv)>3 and sys.argv[1]=='check':
    import grid
    d='out/'+grid.SONGS.get(sys.argv[2],sys.argv[2]); t=next(d+'/track'+e for e in('.mp3','.ogg') if os.path.exists(d+'/track'+e)); c=check(t,sys.argv[3],cache='data/energy_%s.npy'%sys.argv[2])
    base=int(sys.argv[4]) if len(sys.argv)>4 else 1; print('\n'.join(places(c,base)) or 'no 2-bar step goes against the sound')
    for b,(w,h) in enumerate(zip(c['want'],c['have'])):
        e=smooth(c['have'])[b]-w; print('%4d %s'%(b+base,'-'*0)+'%5.2f %5.2f  %-22s|%-26s%s'%(w,h,'='*int(w*12),'#'*int(h*12),'  TOO LIGHT' if e<-.28 else '  TOO HEAVY' if e>.28 else '')+('   ----' if (b+1)%4==0 else ''))
