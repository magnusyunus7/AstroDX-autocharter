"""which measured features keep the level estimate below 14+: swap one at a time for the 14+ median"""
import site,sys,os; sys.path.append(site.getusersitepackages()); os.environ['LOKY_MAX_CPU_COUNT']='4'
import warnings; warnings.filterwarnings('ignore')
W=os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(W); sys.path[:0]=['.','tools']
import numpy as np
from autochart import corpus,patterns,difficulty,simai
n,_=simai.parse_chart(open(sys.argv[1] if len(sys.argv)>1 else 'data/new/ent.txt',encoding='utf-8').read(),strict=True)
f=patterns.chart_features({'notes':n}); R=[patterns.chart_features(c) for c in corpus.load() if c['level']=='14+']; e=difficulty.from_features(f); print('est %.2f'%e)
o=[]
for k in f:
    v=[r[k] for r in R if r and isinstance(r.get(k),(int,float))]
    if not v or not isinstance(f[k],(int,float)): continue
    m=float(np.median(v)); g=dict(f); g[k]=m
    try: d=difficulty.from_features(g)-e
    except Exception: continue
    o.append((d,k,f[k],np.percentile(v,25),m,np.percentile(v,75)))
for d,k,a,q,m,z in sorted(o,key=lambda x:-abs(x[0]))[:16]: print('%+.3f %-22s ours %.3f   14+ %.3f / %.3f / %.3f'%(d,k,a,q,m,z))
