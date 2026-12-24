"""crazy_end.py CID A B : compact text of a source chart from second A to B, one line per beat, with ms between onsets at the busiest place"""
import sys; a=sys.argv[1:]; sys.argv=["x"]; sys.path.insert(0,"tools"); sys.path.insert(0,".")
from crazy import C, simai
def show(cid,lo,hi):
    c=C[cid]; R={}; end=max(x["sec"] for x in c["notes"])
    if lo<0: lo,hi=end+lo,end+hi
    for x in c["notes"]:
        if lo<=x["sec"]<=hi+1e-3: R.setdefault((int(float(x["t"])//1)),{}).setdefault(round(float(x["t"])%1,3),[]).append(x)
    print("==",cid,c["title"],c["diff"],"last note %.2f"%end)
    for q in sorted(R):
        s=[x for v in R[q].values() for x in v]; print(" %.2fs b%d.%d (%g) %s"%(min(x["sec"] for x in s),q//4,q%4,s[0]["bpm"],"  ".join("%.3g:%s"%(t,"/".join(simai.note_to_simai(x) for x in R[q][t])) for t in sorted(R[q]))))
if a: show(int(a[0]),float(a[1]),float(a[2]))
