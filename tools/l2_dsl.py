"""Bar notation: tokens split by spaces = equal steps of one bar (16, 24...), '.' = nothing, 'a~b' = two halves of a step,
'/' = together.  Slides: '-' straight, ')' clockwise ring, '(' counter-clockwise ring, V p q s z v as in simai."""
import re
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fractions import Fraction as Fr
from autochart import simai, patterns
BPM=152.0; SPB=60/BPM
def _ring(tok):
    m=re.match(r'^(\d)([bx]*)([()])(\d)(.*)$',tok)
    if not m: return tok
    p,mod,d,e,r=m.groups(); top=int(p) in(1,2,7,8); cw=d==')'
    return p+mod+(('>' if cw else '<') if top else ('<' if cw else '>'))+e+r
def bar(s):
    # '|' cuts the bar into equal parts (halves or beats), each with its own number of steps: "1 2 3 4 5 6 7 8 | 1 8 1" = 16ths, then triplets
    P=s.split('|'); c=[]; out=[]
    for k,q in enumerate(P):
        q=q.split(); N=len(q); assert (len(P)==1 and N in(16,24,32,12,8,48)) or (len(P)>1 and N in(1,2,3,4,6,8,12,16)),(N,s)
        c+=[(Fr(4,len(P))*(k+Fr(i,N)),Fr(4,len(P)*N),x) for i,x in enumerate(q)]
    for t0,d,x in c:
        if x=='.': continue
        sub=x.split('~')
        for j,y in enumerate(sub):
            t=t0+d*Fr(j,len(sub))
            for tok in y.split('/'):
                if tok in('','.'): continue
                for n in simai._parse_note(_ring(tok.replace('bh','hb') if False else tok),BPM): out.append(dict(n,t=t))
    return out
def tf(b,r,m): return [patterns.tf_note(n,r,m) for n in b]
M=lambda b:tf(b,0,1)          # left-right
H=lambda b:tf(b,4,0)          # half turn
U=lambda b:tf(b,4,1)          # top-bottom
def nob(b):                   # same bar without its breaks
    return [{k:v for k,v in n.items() if k!='br'} for n in b]
def chart(bars):
    out=[]
    for i,b in enumerate(bars):
        for n in b:
            n=dict(n); n['t']=n['t']+4*i; n['sec']=float(n['t'])*SPB; n['bpm']=BPM; out.append(n)
    out.sort(key=lambda n:(n['t'],str(n['p']))); return out
def body(notes):
    return simai.write_chart(notes,BPM)
