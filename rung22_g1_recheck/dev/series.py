import pickle, io, json, sys, time, os
import numpy as np
B='/Users/armaansharma/Downloads/brax_ant/g1_models_backup/'; R='/Users/armaansharma/Downloads/self-model-research/rung21_g1_grounded/results/'
S=os.path.dirname(os.path.abspath(__file__))
def rec(fun,args,st,aval): a=fun(*args); a.__setstate__(st); return a
class U(pickle.Unpickler):
    def find_class(s,m,n):
        if m.startswith('jax'):
            if n=='_reconstruct_array': return rec
            return lambda *a,**k: None
        m=m.replace('numpy._core','numpy.core')
        return super().find_class(m,n)
det=U(open(B+'detectors.pkl','rb')).load()
def mk(m):
    p=m['params']['params']; nm={k:np.asarray(v,np.float32) for k,v in m['norm'].items()}
    L=[(np.asarray(p[f'Dense_{i}']['kernel'],np.float32),np.asarray(p[f'Dense_{i}']['bias'],np.float32)) for i in range(len(m['hidden'])+1)]
    def f(X):
        x=(X-nm['xm'])/nm['xs']
        for i,(k,b) in enumerate(L):
            x=x@k+b
            if i<len(L)-1: x=0.5*x*(1+np.tanh(np.float32(np.sqrt(2/np.pi))*(x+np.float32(0.044715)*x**3)))
        return x*nm['ys']+nm['ym']
    return f
inv,fwd=mk(det['inverse']),mk(det['forward'])
SD=np.r_[np.full(29,.01),np.full(29,.1),np.full(3,.02),np.full(3,.05),np.full(3,.05)]
MULT=dict(grounded=np.r_[np.full(29,.17),np.ones(29),np.full(3,.08),np.ones(6)],stress=np.ones(67)); NS=dict(grounded=2117,stress=100)
rows={p:json.load(open(R+f'rows_{p}_C.json')) for p in MULT}
LONG={'healthy','weak_s','damp_s','fric_global_s'}
t0=time.time()
for k in ('short','long'):
    z=np.load(B+f'r21_test_{k}.npz'); s,s2,a=z['s'],z['s2'],z['a']; n,T=a.shape[:2]
    for p in MULT:
        rs=[r for r in rows[p] if (r['cond'] in LONG)==(k=='long')]; assert len(rs)==n
        leg=np.zeros((n,T,2),np.float32); acc=np.zeros((n,T,2),np.float32)
        for i,r in enumerate(rs):
            if r['trigger']<0: continue
            t=slice(r['trigger'],T)
            e=(np.random.default_rng([r['seed'],NS[p],18]).standard_normal((T+1,67))*(SD*MULT[p]))
            x,x2=(s[i]+e[:T]).astype(np.float32)[t],(s2[i]+e[1:]).astype(np.float32)[t]
            b=inv(np.concatenate([x,x2],-1))-a[i][t]
            leg[i,t]=np.stack([np.linalg.norm(b[:,:6],axis=-1),np.linalg.norm(b[:,6:12],axis=-1)],-1)
            acc[i,t]=((x2-x)-fwd(np.concatenate([x,a[i][t]],-1)))[:,-3:-1]/.02
        np.savez(S+f'/ser_{p}_{k}.npz',leg=leg,acc=acc,fell=z['fell']); print(p,k,round(time.time()-t0),flush=True)
print('SERIES done')
