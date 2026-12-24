"""python tools/ref14plus_show.py   what data/ref14plus.pkl says: 87 official 14+ charts beside the 13+ Entrance chart (made by tools/ref14plus.py)"""
import pickle, json, numpy as np
R=pickle.load(open('data/ref14plus.pkl','rb')); A=json.load(open('data/liked.json',encoding='utf-8'))
E=[r for r in R if r['cid']==533][0]; P=[r for r in R if r['cid']!=533]
near=[r for r in P if 155<=r['bpm']<=205]; short=[r for r in P if r['sec']<115]
liked=[r for r in P if ((A.get(str(r['cid'])) or {}).get('liked') or 0)>.5]
K=['sec','n','press_s','onsets_s','peak10','calm10','presspeak','fast','fast_run','chord','slides_min','slide_ms','chain','hold','touch','brk_min','ex','trip','six','est','feels','fault','comfort','rest']
print('%-10s %8s | %-24s | %-24s | %-24s'%('','Entr13+','all 14+ p25/50/75','155-205 BPM','liked>.5'))
for k in K:
    f=lambda Q:'/'.join('%.2f'%v for v in np.percentile([r[k] for r in Q],[25,50,75])); print('%-10s %8.2f | %-24s | %-24s | %-24s'%(k,E[k],f(P),f(near),f(liked)))
print(len(P),len(near),len(liked))
print('most triplet:'); 
for r in sorted(P,key=lambda r:-r['trip'])[:16]: print(r['cid'],r['title'][:26],'bpm %.0f trip %.2f six %.2f n %d sec %.0f est %.2f feels %.2f slides %.0f press %.1f peak %.1f fastrun %d'%(r['bpm'],r['trip'],r['six'],r['n'],r['sec'],r['est'],r['feels'],r['slides_min'],r['press_s'],r['presspeak'],r['fast_run']), 'liked',(A.get(str(r['cid'])) or {}).get('liked'))
sh={}
for r in P:
    t=sum(r['shapes'].values()) or 1
    for s,v in r['shapes'].items(): sh.setdefault(s,[]).append(v/t)
print('slide shapes (share):',{s:round(sum(v)/len(P),3) for s,v in sorted(sh.items(),key=lambda q:-sum(q[1]))}); print('Entrance shapes',E['shapes'])
