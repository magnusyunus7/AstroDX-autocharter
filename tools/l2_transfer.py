"""transfer spins as the player defines them: after a spin a double (yellow pair) appears that forces the other hand to take over.
A spin = 4+ single ring notes one button apart, one way, up to 80 ms a note.  transfer: its last note is a pair, or the next moment is a pair within half a beat.
python tools/l2_transfer.py CHART.txt ... [-v] [--official]"""
import sys; sys.path[:0]=["tools","."]
import numpy as np
from autochart import simai
from autochart.spins import spins  # noqa: E402
if __name__=='__main__':
    for a in [x for x in sys.argv[1:] if x[0]!='-']:
        n=simai.parse_chart(open(a,encoding='utf-8').read().split('&inote_5=')[-1])[0]
        r=spins(n); tr=[x for x in r if x['end'] or x['next']]; print(a,'spins',len(r),'transfer',len(tr),'(last note is the pair %d, pair right after %d)'%(sum(x['end'] for x in r),sum(x['next'] and not x['end'] for x in r)),'starts on a pair',sum(x['start'] for x in r))
        if '-v' in sys.argv:
            for x in r: print('  bar %3d slot %4.1f'%(x['beat']//4+1,x['beat']%4*4),' '.join(map(str,x['seq'])),'*' if x['start'] else ' ','-> +%s: %s'%(x['gap'],x['nxt']),'TRANSFER' if x['end'] or x['next'] else '')
    if '--official' in sys.argv:
        from autochart import corpus
        for lv in('14','14+'):
            R=[]
            for c in corpus.load():
                if c['level']==lv:
                    r=spins(c['notes'])
                    if len(r)>=6: R.append(np.mean([x['end'] or x['next'] for x in r]))
            print('official',lv,len(R),'charts with 6+ spins, transfer share 10/25/50/75/90%:',np.percentile(R,(10,25,50,75,90)).round(2))
