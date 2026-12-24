"""put.py BASE.txt EDITS.txt OUT.txt [BPM]: replace whole bars ('bar|simai')"""
import sys
b,e,o=sys.argv[1:4]; L=[l for l in open(b,encoding="utf-8").read().split("\n") if l.strip()]; bpm=L[0][:L[0].index(")")+1]; L[0]=L[0][len(bpm):]; L=[l for l in L if l!="E"]
for l in open(e,encoding="utf-8"):
    if "|" not in l: continue
    k,v=l.rstrip("\n").split("|",1); k=int(k)
    while len(L)<=k: L.append("{1},")
    L[k]=v
# end marker after the last bar with notes
last=max(int(l.split("|")[0]) for l in open(e,encoding="utf-8") if "|" in l) if "CUT" in sys.argv else len(L)-1
L=L[:last+1]; L[0]=bpm+L[0]; open(o,"w",encoding="utf-8").write("\n".join(L)+"\nE\n")
