"""python tools/ref14plus_ease.py [CHART.txt ...]   how hard on the hands the 87 official 14+ charts are by our own checks: faults a minute (bankfaults), comfort a minute (kon_comfort), hard moves and one-hand spots a minute; low / middle / high quarter, then ours"""
import site,sys,os,pickle,warnings; sys.path.append(site.getusersitepackages()); warnings.filterwarnings("ignore"); os.environ["LOKY_MAX_CPU_COUNT"]="4"
W=os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(W); sys.path[:0]=[W,W+"/tools"]
import numpy as np
from multiprocessing import Pool
from autochart import corpus,player,flow,difficulty
import bankfaults,kon_comfort
def one(n):
    n=sorted(n,key=flow.key); m=(n[-1]["sec"]-n[0]["sec"])/60; f=bankfaults.spots(n,player.simulate(n)); r=dict(fault=sum(w for *_,w in f)/m,comfort=sum(z[3] for z in kon_comfort.flags(n))/m,est=float(difficulty.estimate(n)))
    for k in ("hard move","one hand","crowded end","tail","three_hands"): r[k]=sum(a==k for _,a,_ in f)/m
    return r
if __name__=="__main__":
    q="data/ref14plus_ease.pkl"
    if not os.path.exists(q):
        with Pool(6) as p: pickle.dump(p.map(one,[c["notes"] for c in corpus.load() if c["level"]=="14+"],chunksize=4),open(q,"wb"))
    R=pickle.load(open(q,"rb")); import judge; O=[one(judge.load(f)) for f in sys.argv[1:]]; print(len(R),"official 14+")
    for k in R[0]: print("  %-12s %7.2f / %7.2f / %7.2f   "%((k,)+tuple(np.percentile([r[k] for r in R],[25,50,75]))),"  ".join("%.2f"%o[k] for o in O))
