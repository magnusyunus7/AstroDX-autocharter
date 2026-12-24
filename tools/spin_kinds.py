"""python tools/spin_kinds.py [CHART.txt ...] [--official]   which spins go straight round and which are transferred

Runs of single notes that step round the ring, one button at a time, up to 80 ms a note.
straight = one direction the whole way, both hands (5 notes or more that cross 1|8 or 4|5); transfer = 4 or so notes on one side, then a jump or a turn into the other side's; one side = stays on 1-4 or on 5-8 with nothing after it."""
import sys,collections; sys.path[:0]=['tools','.']
import numpy as np
def legs(n,gap=.080):
    "[(seconds, bar, buttons)] of every leg"
    G=collections.OrderedDict()
    for x in sorted(n,key=lambda x:x['sec']): G.setdefault(round(x['sec'],3),[]).append(x)
    L=[(t,v[0]) for t,v in G.items() if len(v)==1 and isinstance(v[0]['p'],int)]; one={t for t,_ in L}; T=list(G); nx=dict(zip(T,T[1:])); D=dict(L); out=[]; i=0; seq=[]; run=[]
    for t,x in L:
        if run and nx.get(run[-1][0])==t and t-run[-1][0]<=gap: run.append((t,x))
        else:
            if len(run)>3: seq.append(run)
            run=[(t,x)]
    if len(run)>3: seq.append(run)
    for r in seq:
        leg=[r[0]]; d=0; o=[]
        for a,b in zip(r,r[1:]):
            s=(b[1]['p']-a[1]['p']+4)%8-4
            if s in(1,-1) and d in(0,s): leg.append(b); d=s
            else: o.append(leg); leg=[b]; d=0
        o.append(leg); out.append([(l[0][0],float(l[0][1]['t']),[q[1]['p'] for q in l]) for l in o])
    return out
def kinds(n,gap=.080):
    K=[]
    for r in legs(n,gap):
        for i,(s,t,b) in enumerate(r):
            both=len({p<5 for p in b})==2; near=[r[j][2] for j in(i-1,i+1) if 0<=j<len(r) and len(r[j][2])>=3]
            if len(b)>=5 and both: K.append(('straight',t,b))
            elif len(b)>=3 and near: K.append(('transfer',t,b))
            elif len(b)>=4: K.append(('one side',t,b))
    return K
if __name__=='__main__':
    import judge
    for f in [a for a in sys.argv[1:] if not a.startswith('--')]:
        K=kinds(judge.load(f)); c=collections.Counter(k for k,*_ in K); m=collections.Counter(); [m.update({k:len(b)}) for k,_,b in K]; print(f,dict(c),'notes',dict(m),'straight share of notes %.0f%%'%(100*m['straight']/max(1,m['straight']+m['transfer'])))
        for k,t,b in K: print('  bar %d+%.2f %s %s'%(t//4,t%4,k,''.join(map(str,b))))
    if '--official' in sys.argv:
        from autochart import corpus
        for lv in ('14','14+'):
            S=[];A=collections.Counter();N=0
            for c in corpus.load():
                if c['level']!=lv: continue
                m=collections.Counter(); [m.update({k:len(b)}) for k,_,b in kinds(c['notes'])]; N+=1; A.update(m); q=m['straight']+m['transfer']
                if q>=16: S.append(100*m['straight']/q)
            print(lv,N,'charts, spin notes',dict(A),'| straight share per chart 10/25/50/75/90%:',np.round(np.percentile(S,[10,25,50,75,90])),len(S),'charts with 16+ spin notes')
