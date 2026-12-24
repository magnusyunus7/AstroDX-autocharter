"""How do official 13+..14+ charts place a given rhythm?  python tools/l2_figures.py "X.xxX.xx" [n]   x = one note, X = any, D = double, . = nothing, ? = whatever"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.stdout.reconfigure(encoding="utf-8")
import collections,pickle,os,re,random
from autochart import corpus,simai
F='data/l2_figures.pkl'
if not os.path.exists(F):
    out=[]
    for c in corpus.load():
        if c['level'] not in('13+','14','14+'): continue
        b=c['info']['bpms']; 
        if len({round(v) for _,v in b})>3: continue
        g=collections.defaultdict(list); sp={}
        for n in c['notes']:
            if n.get('nohead'): continue
            t=float(n['t'])*4; g[round(t*4)/4].append(simai.note_to_simai(n)); sp[int(t//16)]=n['bpm']
        for bar,bpm in sp.items():
            if 132<=bpm<=185: out.append((c['title'],c['level'],bar+1,bpm))
        c2=dict(title=c['title'],level=c['level'],g=dict(g)); out.append(c2)
    pickle.dump(out,open(F,'wb'))
D=pickle.load(open(F,'rb')); ch=[x for x in D if isinstance(x,dict)]; ok={(t,l,b) for t,l,b,_ in (x for x in D if isinstance(x,tuple))}
def find(pat):
    L=len(pat); res=[]
    for c in ch:
        g=c['g']; 
        if not g: continue
        for st in range(0,int(max(g))+1,4):
            if (c['title'],c['level'],st//16+1) not in ok: continue
            toks=[]; good=True
            for k in range(L):
                v=g.get(st+k,[]); p=pat[k]
                if any(st+k+q in g for q in(.25,.5,.75)): good=False;break
                if (p=='.' and v) or (p=='x' and len(v)!=1) or (p=='X' and not v) or (p=='D' and len(v)!=2): good=False;break
                toks.append('/'.join(sorted(v)) or '.')
            if good: res.append((c['title'][:14],c['level'],st//16+1,st%16//4+1,' '.join(toks)))
    return res
if __name__=='__main__':
    n=int(sys.argv[2]) if len(sys.argv)>2 else 25
    for pat in sys.argv[1].split(','):
        r=find(pat); print('==',pat,len(r),'places in',len({x[0] for x in r}),'songs')
        # one or two per song
        random.seed(1); random.shuffle(r); seen=collections.Counter(); k=0
        for x in r:
            if seen[x[0]]>=2: continue
            seen[x[0]]+=1; print('  ',*x); k+=1
            if k>=n: break
