"""Exploratory, written after the test."""
import pickle, numpy as np, core24 as C, score24 as S, json
from core24 import D, P
tot={}
for b in D.BODIES:
    R=pickle.load(open(f'{C.OUT}/rows_test_{b}.pkl','rb')); m=json.load(open(f'{C.RES}/fit_{b}.json'))['clf']
    # independent recount of the headline from raw scores
    for p in P.PROFILES:
        ok={'body':[], 'world':[]}; nf=nn=0; ex=dict(prefall=0,short=0,w=0,bodypre=0); obsn=[0,0]; res=[]
        for r in R:
            c=r['cond']; k='body' if c in('weak','damp','stick','weak_s','damp_s','stick_s') else 'world' if c in('patch','floor','push','onefoot','force','obstacle') else c
            lim=(160 if c.endswith('_s') or c=='healthy' else 80); run=0; ask=None; full=0
            for e,s in zip(r[p]['end'],r[p]['score']):
                if c!='long' and e>r['onset']+lim+1e-6: break
                full+= e-10>=r['onset']; run=run+1 if s>m['cut'] else 0
                if run==3: ask=e-r['onset']; break
            pre=r['fell'] is not None and r['fell']<r['onset']
            if k=='body':
                if pre and ask is None: ex['bodypre']+=1; continue
                ok[k].append(ask is not None and ask>=0)
            elif k=='world':
                ex['w']+=1
                if ask is None:
                    fullall=sum((e-10>=r['onset']) and e<=r['onset']+lim+1e-6 for e in r[p]['end'])
                    if pre: ex['prefall']+=1; continue
                    if fullall<3: ex['short']+=1; continue
                ok[k].append(ask is None); nf+=ask is not None; nn+=1
            elif k=='healthy' and (ask is not None or len(r[p]['end'])>=3): nf+=ask is not None; nn+=1
        a=(np.mean(ok['body'])+np.mean(ok['world']))/2; T=json.load(open(f'{C.RES}/test_{b}.json'))[p]
        assert abs(a-T['accuracy'])<1e-12 and [nf,nn]==[int(x) for x in T['false']],(b,p,a,T['accuracy'],nf,nn,T['false'])
        t=tot.setdefault(p,{}).setdefault('leg' if D.is_leg(b) else 'arm',[]); t.append((a,sum(ok['body']),len(ok['body']),sum(ok['world']),len(ok['world']),nf,nn,ex['prefall'],ex['short'],ex['w'],ex['bodypre']))
        if p=='grounded':
            N=T['noticed']; miss={c:v['counted']-v['repair'] for c,v in T['per'].items() if c in D.bodyc(b) and v['counted']>v['repair']}
            mf=sum(1 for r in R if C.is_body(b,r['cond']) and r['cond']!='weak8' and (o:=S.outcome(b,r,p,m['cut'])) ['valid'] and not o['right'] and r['fell'] is not None)
            print(b,'recount ok; misses',miss,'of them robot fell',mf,'| world left out: pre-onset',ex['prefall'],'short',ex['short'],'of',ex['w'],'| noticed&body',T['world_noticed_and_called_body'],'| obstacle noticed',sum(P.ask(r[p]['X'][:,r['names'].index('size')]>m['notice']) is not None for r in R if r['cond']=='obstacle'))
for p in tot:
    for k,v in tot[p].items(): v=np.array(v,float); print(p,k,'mean acc',round(100*v[:,0].mean(),1),'sums body,world,false,prefall,short,w,bodypre',v[:,1:].sum(0).astype(int))
