"""python tools/spin_hands.py [CHART.txt ...] [--official]   which spins ONE hand can run alone (untransferred) and which pass from hand to hand

A spin = 4 notes or more that step round the ring one button at a time in one direction, up to 80 ms a note; a moment that also starts a hold or star on another button still counts.
one hand = the other hand is held down (a hold, or a slide being traced) from the first note of the spin to its last but one, so nobody can pass it on; free = both hands are free: over 1|8 or 4|5 it is passed on, inside one half it stays in one hand."""
import sys,collections; sys.path[:0]=['tools','.']
def spins(n,gap=.080,least=4):
    G=collections.OrderedDict()
    for x in sorted(n,key=lambda x:x['sec']):
        if isinstance(x['p'],int): G.setdefault(round(x['sec'],3),[]).append(x)
    T=list(G); used=set(); out=[]
    for i,t in enumerate(T):
        for a in G[t]:
            if id(a) in used or a['k']=='hold' or a.get('slides'): continue
            for d in (1,-1):
                r=[a]; j=i
                while j+1<len(T) and T[j+1]-T[j]<=gap:
                    q=[x for x in G[T[j+1]] if x['p']==(r[-1]['p']-1+d)%8+1 and x['k']!='hold' and not x.get('slides')]
                    if not q: break
                    r.append(q[0]); j+=1
                if len(r)>=least: used.update(id(x) for x in r); out.append((r,d)); break
    return out
def busy(n):
    "[(from, to, button, what)] in seconds; lengths in the notes are in beats"
    o=[]
    for x in n:
        q=60/float(x['bpm'])
        if x['k']=='hold' and isinstance(x['p'],int): o.append((x['sec'],x['sec']+q*float(x.get('dur') or 0),x['p'],'hold'))
        for s in x.get('slides') or []: a=x['sec']+q*float(s.get('delay') or 0); o.append((a,a+q*float(s.get('dur') or 0),x['p'],'slide'))
    return o
def kinds(n,gap=.080):
    H=busy(n); out=[]
    for r,d in spins(n,gap):
        a,z=r[0]['sec'],r[-2]['sec']; b=[h for h in H if h[0]<=a+.02 and h[1]>=z-.02 and h[1]-h[0]>=.28]; two=len({x['p']<5 for x in r})==2
        out.append(('one hand' if b else 'passed' if two else 'half ring',r,d,b[0] if b else None))
    return out
if __name__=='__main__':
    import judge
    for f in [a for a in sys.argv[1:] if not a.startswith('--')]:
        K=kinds(judge.load(f)); print(f,dict(collections.Counter(k[0] for k in K)))
        for k,r,d,b in K: t=float(r[0]['t']); print('  bar %d+%.2f %-9s %s%s'%(t//4,t%4,k,''.join(str(x['p']) for x in r),'  while %d is held (%s %.2f s)'%(b[2],b[3],b[1]-b[0]) if b else ''))
    if '--official' in sys.argv:
        from autochart import corpus
        import numpy as np
        for lv in ('14','14+'):
            A=collections.Counter(); C=collections.Counter(); L=collections.Counter(); N=0; W=0; gaps=[]; dur=[]; sh=[]; side=collections.Counter()
            for c in corpus.load():
                if c['level']!=lv: continue
                N+=1; K=kinds(c['notes']); q=collections.Counter(k[0] for k in K); A.update(q); W+=q['one hand']>0
                if q['one hand']+q['passed']>=4: sh.append(100*q['one hand']/(q['one hand']+q['passed']))
                for k,r,d,b in K:
                    if k!='one hand': continue
                    L[len(r)]+=1; gaps.append(1000*(r[-1]['sec']-r[0]['sec'])/(len(r)-1)); dur.append(b[1]-b[0]); m=lambda p:(p-r[0]['p'])*d%8; C[(b[3],m(b[2]))]+=1; side['starts right' if r[0]['p']<5 else 'starts left']+=1
            print(lv,N,'charts',dict(A),'| with a one-hand spin',W,'| one-hand share per chart 25/50/75/90%:',np.round(np.percentile(sh,[25,50,75,90])),'| length',dict(sorted(L.items())),'| ms a note',np.round(np.percentile(gaps,[10,50,90])),'| held for s',np.round(np.percentile(dur,[10,50,90]),2),'| held button, steps from the start in the spin direction',C.most_common(8),dict(side))
