"""show.py CID a-b ... : bars of official charts"""
import site,sys; sys.path.append(site.getusersitepackages()); sys.path[:0]=['.','tools']
from fractions import Fraction as Fr
from autochart import corpus, simai
C={str(c['cid']):c for c in corpus.load()}
for q in sys.argv[1:]:
    k,r=q.split(':'); a,b=map(int,r.split('-')); c=C[k]; print('==',k,c['title'],c['level'],c['charter'])
    for i in range(a,b+1):
        z=[dict(x,t=Fr(x['t']).limit_denominator(96)-4*i) for x in c['notes'] if 4*i-1e-4<=float(x['t'])<4*i+4-1e-4]
        print(i,simai.write_chart(z,z[0]['bpm']).split('\n')[0] if z else '-')
