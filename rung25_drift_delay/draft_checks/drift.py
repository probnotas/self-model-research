"""Draft check, practice seeds: frozen Rung 24 method with sensor offset, drift and delay added. SIMULATION ONLY."""
import os, sys, json, pickle, time
import numpy as np
R24 = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'rung24_12bodies_unprompted'); sys.path.insert(0, R24)
import core24 as C, run24
from core24 import D, P
b, n = sys.argv[1], int(sys.argv[2]); t0 = time.time(); dt = D.dt_of(b); M = C.load(b); m = pickle.load(open(f'{R24}/out/clf_{b}.pkl', 'rb')); st = run24.strength(b)
G = 9.81
def lagged(x, s):                                   # sensor reading arrives s seconds late (linear interpolation)
    t = np.arange(len(x)); return np.stack([np.interp(t - s / dt, t, x[:, j]) for j in range(x.shape[1])], 1)
def corrupt(o, c, seed):
    r = np.random.default_rng([seed, 25]); o = {k: np.array(v, float) for k, v in o.items()}; ok = np.isfinite(o['q']).all(1); T = int(ok.sum()) if not ok.all() else len(ok); s = r.choice([-1., 1.], o['q'].shape[1])
    u3 = lambda: (lambda v: v / np.linalg.norm(v))(r.normal(size=3))
    for k in list(o): o[k] = o[k][:T]
    tm = np.arange(T)[:, None] * dt
    if c.startswith('enc'): o['q'] = o['q'] + float(c[3:]) * s
    if c == 'drift': o['q'] = o['q'] + 0.01 * s * tm / 600
    if c.startswith('imu') and 'gyro' in o:
        g, a = (0.005, 0.1) if c == 'imu1' else (0.0175, 0.3); o['gyro'] = o['gyro'] + g * u3(); o['acc'] = o['acc'] + a * u3(); o['grav'] = o['grav'] + a / G * u3()
    if c.startswith('delay'):
        for k in o:
            if k != 'u': o[k] = lagged(o[k], float(c[5:]) / 1000)
    return o
def method(o, seed, p, zero):
    if not zero: return C.method(b, M, o, seed, p)
    old = M['fp'].prepare
    def prep(s, est, sm, tc):                       # remedy: remember the mean error of the first 20 s and subtract it
        R = old(s, est, sm, tc); k = int(20 / dt) - R['e'][0]; R['r'] = R['r'] - R['r'][:k].mean(0)
        if 'ie' in R: R['ie'] = R['ie'] - R['ie'][:k].mean(0)
        return R
    M['fp'].prepare = prep
    try: return C.method(b, M, o, seed, p)
    finally: del M['fp'].prepare
conds = [c for c in D.conds(b) if c in ('healthy', 'weak', 'damp', 'weak_s', 'push', 'onefoot', 'force', 'obstacle')]
CS = ['none', 'enc0.01', 'enc0.02', 'drift', 'delay5', 'delay10', 'delay20'] + (['imu1', 'imu2'] if D.is_leg(b) else [])
res = {}
for c in conds:
    for i in range(420, 420 + n):
        sp = C.spec('smoke', b, c, i, onset=(30, 45), after=60 if not c.endswith('_s') else 120); o, g = C.simulate(sp, st); on = sp['tc'] * dt
        for k in CS:
            q = corrupt(o, k, sp['seed'])
            for z in (0, 1):
                X, end, nm = method(q, sp['seed'], 'grounded', z)
                if not len(X): continue
                a = P.ask(P.score(m, np.array(X)[:, m['cols']]) > m['cut']); t = None if a is None else end[a] - on
                kind = 'body' if C.is_body(b, c) else 'quiet'
                x = res.setdefault(f'{k}|{z}', dict(body=[0, 0], quiet=[0, 0], early=0)); x[kind][1] += 1
                x['early'] += t is not None and t < 0
                x[kind][0] += (t is not None and t >= 0) if kind == 'body' else t is not None
json.dump(res, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), f'drift_{b}.json'), 'w'), default=int)
for k in CS: print(f"{b:8s}{k:9s}", ' | '.join(f"{'re-zeroed' if z else 'as is    '} body caught {res[f'{k}|{z}']['body']} false on world/normal {res[f'{k}|{z}']['quiet']} before onset {res[f'{k}|{z}']['early']}" for z in (0, 1)))
print(b, round(time.time() - t0), 's')
