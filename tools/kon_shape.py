"""true slide shapes, copied from player/index.html (x right, y up, ring radius 1)"""
import math
PI=math.pi; ang=lambda i:(i-.5)*PI/4; P=lambda a,r:(r*math.sin(a),r*math.cos(a)); U=1/4.8
def arc(a0,a1,d,r,out,c=(0,0)):
    s=((a1-a0)*d)%(2*PI); s=s if s>1e-6 else s+2*PI; n=max(2,math.ceil(s/.1))
    for k in range(n+1): a=a0+d*s*k/n; out.append((c[0]+r*math.sin(a),c[1]+r*math.cos(a)))
def rnd(p0,p1,d,c,r,ex,o):
    at=lambda p:math.atan2(p[0]-c[0],p[1]-c[1]); aw=lambda p:math.acos(min(1,r/math.hypot(p[0]-c[0],p[1]-c[1]))); b0=at(p0)+d*aw(p0); b1=at(p1)-d*aw(p1)
    if ex: arc(b0,b0,d,r,o,c)
    arc(b0,b1,d,r,o,c); o.append(p1)
def path(cur,segs):
    o=[P(ang(cur),1)]
    for sh,e in segs:
        a0,a1,p0,p1=ang(cur),ang(e),P(ang(cur),1),P(ang(e),1); d=1 if sh[0]=="q" else -1
        if sh in("CW","CCW"): arc(a0,a1,1 if sh=="CW" else -1,1,o)
        elif sh=="v": o+=[(0,0),p1]
        elif sh[0]=="V": o+=[P(ang(int(sh[1])),1),p1]
        elif sh in("p","q"): rnd(p0,p1,d,(0,0),math.sin(PI/8),False,o)
        elif sh in("pp","qq"): k=(d*(e-cur))%8; rnd(p0,p1,d,P(a0-d*3*PI/8,.46194),.46194,k in(4,5),o)
        elif sh in("s","z"): q=a0+(-1 if sh=="s" else 1)*PI/2; r=math.tan(PI/8); o+=[P(q,r),P(q+PI,r),p1]
        else: o.append(p1)
        cur=e
    return o
