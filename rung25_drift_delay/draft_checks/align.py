"""Draft check 2: the robot also measures its own sensor delay in the first 20 s and lines its commands up with it. SIMULATION ONLY."""
import os, sys, json, pickle, time
import numpy as np
R24 = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'rung24_12bodies_unprompted'); sys.path.insert(0, R24)
import core24 as C, run24
from core24 import D, P
b, n = sys.argv[1], int(sys.argv[2]); t0 = time.time(); dt = D.dt_of(b); M = C.load(b); m = pickle.load(open(f'{R24}/out/clf_{b}.pkl', 'rb')); st = run24.strength(b)
G = 9.81
def lagged(x, s):                                   # sensor reading arrives s seconds late (linear interpolation)
    t = np.arange(len(x)); return np.stack([np.interp(t - s / dt, t, x[:, j]) for j in range(x.shape[1])], 1)
def align(o, seed, p):                              # delay that best explains the first 20 s, from commands and readings only
    n = int(20 / dt); best = None
    for d in range(0, 45, 5):
        x = {k: v[:n] for k, v in o.items()}; x['u'] = lagged(x['u'], d / 1000); s = C.Signals(x, seed, p, dt); R = P.residuals(s, M['est'], M['sm'])
        e = R['r'][int(1 / dt):, :R['n']]; w = np.asarray(M['sm']['n']['ys'])[:R['n']]; v = float((((e - e.mean(0)) / w) ** 2).mean())
        if best is None or v < best[0]: best = (v, d)
    return best[1]
def corrupt(o, c, seed):
    if c == 'all': 
        for k in ('enc0.01', 'imu1', 'drift', 'delay10'): o = corrupt(o, k, seed)
        return o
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
conds = [c for c in D.conds(b) if c in ('healthy', 'weak', 'damp', 'push', 'obstacle')]
CS = ['none', 'delay5', 'delay10', 'delay20', 'all']; est_d = {}
res = {}
for c in conds:
    for i in range(420, 420 + n):
        sp = C.spec('smoke', b, c, i, onset=(30, 45), after=60 if not c.endswith('_s') else 120); o, g = C.simulate(sp, st); on = sp['tc'] * dt
        for k in CS:
            q = corrupt(o, k, sp['seed']); d = align(q, sp['seed'], 'grounded'); est_d.setdefault(k, []).append(d); qa = dict(q, u=lagged(q['u'], d / 1000))
            for z in (0, 1):
                X, end, nm = method(qa if z else q, sp['seed'], 'grounded', z)
                if not len(X): continue
                a = P.ask(P.score(m, np.array(X)[:, m['cols']]) > m['cut']); t = None if a is None else end[a] - on
                kind = 'body' if C.is_body(b, c) else 'quiet'
                x = res.setdefault(f'{k}|{z}', dict(body=[0, 0], quiet=[0, 0], early=0)); x[kind][1] += 1
                x['early'] += t is not None and t < 0
                x[kind][0] += (t is not None and t >= 0) if kind == 'body' else t is not None
json.dump(res, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), f'align_{b}.json'), 'w'), default=int)
for k in CS: print(f"{b:8s}{k:9s}", ' | '.join(f"{'delay measured + re-zeroed' if z else 'as is    '} body caught {res[f'{k}|{z}']['body']} false on world/normal {res[f'{k}|{z}']['quiet']} before onset {res[f'{k}|{z}']['early']}" for z in (0, 1)), '| measured ms', est_d[k])
print(b, round(time.time() - t0), 's')
