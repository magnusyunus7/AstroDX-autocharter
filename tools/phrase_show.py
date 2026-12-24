import sys,pickle; from phrase_search import *
R=pickle.load(open("data/kon_phrases.pkl","rb")); C={c["cid"]:c for c in corpus.load()}
ids=[int(x) for x in sys.argv[1].split(",")]; per=int(sys.argv[2])
def text(cid,a,mul,L=2):
    out=[]
    for x in C[cid]["notes"]:
        t=float(x["t"])/mul-a*4
        if -.01<=t<L*4-.01:
            y=dict(x); y["t"]=type(x["t"])(x["t"])/mul-type(x["t"])(a*4) if mul!=1 else x["t"]-int(a*4)
            out.append(y)
    return out
def scaled(ns,mul):
    import copy; o=[]
    for x in ns:
        y=copy.deepcopy(x); y["bpm"]=140
        for k in ("dur",):
            if k in y and y[k] is not None: y[k]=y[k]/mul
        for z in y.get("slides") or []: z["delay"]=z["delay"]/mul if mul!=1 else z["delay"]; z["dur"]=z["dur"]/mul
        o.append(y)
    return o
if __name__=="__main__":
    for i in ids:
        c=C[i]; print("==",i,c["title"],c["artist"],c["level"],c["charter"]); used=[]
        for r in sorted([r for r in R if r[3]==i],key=lambda r:-(r[0]+.035*r[1]+.004*r[2])):
            if any(abs(r[4]-u)<2 for u in used): continue
            used.append(r[4]); t=simai.write_chart(scaled(text(i,r[4],r[5]),r[5]),140).replace("\n"," ")
            print("  fit %.2f sl%d n%d bar%.1f x%g: %s"%(r[0],r[1],r[2],r[4],r[5],t[5:]))
            if len(used)>=per: break
