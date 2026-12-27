"""Why was the obstacle not visible? Share of time in contact and largest joint error, by stiffness. Practice seeds."""
import sys, os, pickle
R23=os.path.expanduser('~/Downloads/self-model-research/rung23_12bodies'); sys.path.insert(0,R23)
import numpy as np, data23 as D, pipe23 as P
from signals23 import Signals
for b in sys.argv[1:]:
    M=pickle.load(open(f'{R23}/out/r23_model_{b}.pkl','rb')); fp=M['fp']; cut=M['clf']['cut']; ix=None
    def go(c,k,n):
        out=[]
        st=dict(M['strength']); st['obstacle']=st['obstacle']*k
        for i in range(320,320+n):
            sp=D.spec('dev',b,c,i); sp['T']=sp['tc']+int(60/.02)
            o,g=D.body(b).rollout(sp,sp['T'],st); s=Signals(o,sp['seed'],'grounded',.02); R=fp.prepare(s,M['est'],M['sm'],sp['tc'])
            F=[fp.features(R,a) for a in range(sp['tc'],len(R['e'])-fp.W+1,250)]
            v=P.score(M['clf'],np.array([[*f.values()] for f in F]))>cut
            on=g['touch'][sp['tc']:,0]>0; cyc=[on[j:j+370].any() for j in range(0,len(on)-369,370)]
            out.append((max(f['size'] for f in F),on.mean(),np.mean(cyc),P.ask(v) is not None))
        return out
    h=max(x[0] for x in go('healthy',1,8))
    for k in (1,4,16):
        try: x=go('obstacle',k,8)
        except AssertionError as e: print(b,k,'unstable'); continue
        print(f"{b:7s} stiffness x{k:<3d} contact {np.mean([a[1] for a in x]):.1%} of time, in {np.mean([a[2] for a in x]):.0%} of cycles; visible {sum(a[0]>h for a in x)}/8; called body {sum(a[3] for a in x)}/8",flush=True)
