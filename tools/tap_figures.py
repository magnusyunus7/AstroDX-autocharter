"""python tools/tap_figures.py LO HI FIGURE...   in how many official charts (13+ to 15) a figure of single notes is played with LO-HI ms between the notes; FIGURE = buttons in a row (12348765). Counted as written, mirrored, and (second number) started from any button."""
import site,sys,os,warnings; warnings.filterwarnings("ignore"); sys.path.append(site.getusersitepackages()); os.environ["LOKY_MAX_CPU_COUNT"]="4"
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path[:0]=[".","tools"]
from autochart import corpus
if __name__=="__main__":
    lo,hi=int(sys.argv[1])/1000,int(sys.argv[2])/1000; A=[]
    for c in corpus.load():
        if c["level"] not in("13+","14","14+","15"): continue
        T={}
        for x in c["notes"]:
            if isinstance(x["p"],int): T.setdefault(round(float(x["sec"]),4),[]).append(x["p"])
        ts=sorted(T); cur=[]; R=[]
        for i,t in enumerate(ts):
            if len(T[t])==1 and cur and lo<=t-cur[-1][0]<=hi: cur.append((t,T[t][0])); continue
            if len(cur)>3: R.append("".join(str(p) for _,p in cur))
            cur=[(t,T[t][0])] if len(T[t])==1 else []
        if len(cur)>3: R.append("".join(str(p) for _,p in cur))
        A.append((c["title"],c["level"],R))
    print(len(A),"charts")
    for f in sys.argv[3:]:
        p=[int(q) for q in f]; same={f,"".join(str(9-q) for q in p)}; rot={"".join(str((q-1+k)%8+1) for q in [int(z) for z in g]) for g in same for k in range(8)}
        a=[t+" "+l for t,l,R in A if any(g in r for g in same for r in R)]; b=sum(any(g in r for g in rot for r in R) for _,_,R in A)
        print("  %-18s %3d charts, from any button %3d   %s"%(f,len(a),b,"; ".join(a[:3])))
