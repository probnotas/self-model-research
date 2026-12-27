"""Draft check on practice seeds: frozen Rung 23 models, onset NOT given. Checks run every 5 s from 10 s on."""
import sys, os, pickle, json, time
R23=os.path.expanduser('~/Downloads/self-model-research/rung23_12bodies'); sys.path.insert(0,R23)
import numpy as np, data23 as D, pipe23 as P
from signals23 import Signals
b,n=sys.argv[1],int(sys.argv[2]); t0=time.time()
M=pickle.load(open(f'{R23}/out/r23_model_{b}.pkl','rb')); dt=D.dt_of(b); fp=M['fp']; cut=M['clf']['cut']; res=[]
for c in D.conds(b):
    for i in range(300,300+n):
        sp=D.spec('dev',b,c,i); on=np.random.default_rng([sp['seed'],99]).uniform(30,60); span=D.span(c)
        sp['tc']=int(on/dt); sp['T']=int((on+span+10.5)/dt)
        o,g=D.body(b).rollout(sp,sp['T'],M['strength'])
        for p in P.PROFILES:
            s=Signals(o,sp['seed'],p,dt); R=fp.prepare(s,M['est'],M['sm'],int(10/dt)); e0=R['e'][0]
            st=[int((10+5*k)/dt)-e0 for k in range(60)]; st=[a for a in st if a+fp.W<=len(R['e'])]
            sc=[float(P.score(M['clf'],np.array([[*fp.features(R,a).values()]]))[0]) for a in st]
            v=np.array(sc)>cut; end=[ (a+e0+fp.W)*dt-on for a in st]
            k=P.ask(v); res.append(dict(c=c,p=p,i=i,t=None if k is None else round(end[k],1),pre=int(sum(v[j] for j in range(len(v)) if end[j]<=0)),npre=sum(e<=0 for e in end),fell=int(g['fell']) if 'fell' in g else -1))
json.dump(res,open(sys.argv[3],'w'),default=float)
for p in P.PROFILES: print(b,p,{c:[r['t'] for r in res if r['c']==c and r['p']==p] for c in D.conds(b)},'pre-onset body verdicts',sum(r['pre'] for r in res if r['p']==p),'/',sum(r['npre'] for r in res if r['p']==p),flush=True)
print(b,round(time.time()-t0),'s')
