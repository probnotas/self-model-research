"""Rung 26 (Stage 4): follow slow sensor drift without missing slow faults, separate and shared sensor. SIMULATION ONLY.
Set-ups   sep  only the reading is wrong, the joint servo knows the true angle (Rung 25's)
          sh   the joint servo closes its loop on the same wrong sensor, offset and drift: the robot is really driven to command minus error
Methods   track  Rung 26    fixed  the same without drift following    old  Rung 25 as frozen"""
import inspect, os, pickle, sys, textwrap
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); R25 = os.path.join(HERE, "..", "rung25_drift_delay")
sys.path.insert(0, R25); sys.path.insert(0, HERE)
import core25 as Q                                       # noqa: E402
from core25 import C, D, P, Signals                      # noqa: E402
import legs23                                            # noqa: E402
import nets23 as N                                       # noqa: E402


def predict(m, X):
    """nets23.predict with smaller padding for short inputs: bit-identical output (equal_check.py), 2 to 3 times faster."""
    x = ((X - m["n"]["xm"]) / m["n"]["xs"]).astype(np.float32); out, i = [], 0
    while i < len(x):
        k = 4096 if len(x) - i >= 4096 else 1024; c = x[i:i + k]; L = len(c)
        if L < k: c = np.concatenate([c, np.zeros((k - L, x.shape[1]), np.float32)])
        out.append(np.asarray(N._f(m["p"], c))[:L]); i += L
    return np.concatenate(out) * m["n"]["ys"] + m["n"]["ym"]


PREDICT0, N.predict = N.predict, predict
OUT, RES = os.path.join(HERE, "out"), os.path.join(HERE, "results")
TINY, RATE = 1e-4, float(os.environ.get("RATE26", "2.5e-5"))   # near-zero input spread; follow limit, rad/s
PROFS = ["sep_grounded", "sep_moderate", "sep_harsh", "sh_moderate", "sh_harsh"]     # with no error the two set-ups are the same run
HARD = ["sep_harsh", "sh_harsh"]
METHODS = ["track", "fixed"]
SPLIT = dict(fit=7500000, dev=7620000, test=8000000)
CT = Q.CT + ["long30", "creep", "creep30", "fast"]       # 30 min normal; weak joint over 10 min; over 30 min; normal with twice the harsh drift
SECS = dict(long=600.0, fast=600.0, long30=1800.0); CREEP = dict(creep=600.0, creep30=1800.0)


def profs(b, c=None):
    p = HARD if c in ("long30", "creep", "creep30", "fast") else PROFS
    return [x for x in p if b != "ant" or x.startswith("sep")]


def spec(split, b, c, i, onset=(30.0, 90.0), after=None):
    seed = SPLIT[split] + 10000 * D.BODIES.index(b) + 500 * CT.index(c) + i; assert i < 500
    r, dt = np.random.default_rng([seed, 26]), D.dt_of(b); tc = int(round(r.uniform(*onset) / dt)); nj = {"g1": 2, "g1_carry": 2, "h1": 2}.get(b, 4)
    sec = SECS[c] if c in SECS else tc * dt + CREEP[c] + 30.5 if c in CREEP else tc * dt + (after or D.span(c)) + Q.WIN + 0.5
    return dict(seed=seed, body=b, cond=c, i=i, tc=tc, joint=int(r.integers(0, nj)), ramp=CREEP.get(c, D.RAMP if c.endswith("_s") else 0.0), T=int(round(sec / dt)))


# ------------------------------------------------------------ the shared set-up
def error_path(seed, level, n, dt, T, double=False):
    """The same offset and drift that core25.errors adds to the reading, as a path over time."""
    if level == "grounded": return np.zeros((T, n))
    m = Q.MAX[level]; r = np.random.default_rng([seed, Q.LEVELS.index(level), 2500]); off, dr = r.uniform(-1, 1, n) * m["enc"], r.uniform(-1, 1, n) * m["drift"]
    return off + (2 if double else 1) * dr * np.arange(T)[:, None] * dt / 600


def _shared_rollout():
    """legs23's rollout with two lines changed: the servo gets command minus error, and H1's next command starts from the last command."""
    s = textwrap.dedent(inspect.getsource(legs23.Legged.rollout))
    for a, b in (("d.ctrl[:] = tgt\n", "d.ctrl[:] = tgt - self.E[t]\n"), ("np.clip(d.ctrl + act", "np.clip((d.ctrl if t == 0 else st[\"mt\"]) + act")):
        assert s.count(a) == 1, a; s = s.replace(a, b)
    ns = dict(vars(legs23)); exec(s, ns); return ns["rollout"]


SHARED = _shared_rollout()


def simulate(sp, st, E=None):
    """E: what the servo's sensor is wrong by, per step and joint. None: the servo knows the true angle."""
    c = sp["cond"]; b = sp["body"]; B = D.body(b)
    s = dict(sp, cond="weak", tc=0) if c == "weak0" else dict(sp, cond="weak") if c in CREEP else dict(sp, cond="healthy") if c in SECS else sp
    if E is None: return B.rollout(s, s["T"], st)
    if D.is_leg(b):
        B.E = E; return SHARED(B, s, s["T"], st)
    plan = type(B).plan; B.plan = lambda rng, T: (lambda U, h, sg: (U - E[:T], h, sg))(*plan(B, rng, T))
    try: o, g = B.rollout(s, s["T"], st)
    finally: del B.plan
    o["u"] = o["u"].astype(float) + E[:len(o["u"])]; return o, g                       # the command the robot was given


def readings(o, sp, level):
    q, tr = Q.errors(o, sp["seed"], level, D.dt_of(sp["body"]))
    if sp["cond"] == "fast":
        a = [error_path(sp["seed"], level, q["q"].shape[1], D.dt_of(sp["body"]), len(q["q"]), x) for x in (True, False)]; q["q"] = q["q"] + a[0] - a[1]
    return q, tr


# ------------------------------------------------------------ the method
_M = {}


def load(b):
    """Rung 23's models. Inputs whose spread was almost zero (joints that never move) are no longer divided by it."""
    if b not in _M:
        M = C.load(b); n = dict(M["sm"]["n"]); nj = D.body(b).n; xs = np.array(n["xs"], float); still = xs[:nj] < TINY; ref = np.array(n["xm"], float)[7 * nj:8 * nj]
        xs[xs < TINY] = 1.0; n["xs"] = xs.astype(np.asarray(n["ys"]).dtype); _M[b] = dict(M, sm=dict(M["sm"], n=n), still=still, ref=ref)
    return _M[b]


def startup(s, M):
    """Rung 25's check. A joint that never moves is compared with its command instead of the forecast."""
    n = int(Q.WARM / s.dt); nj = s["q"].shape[1]; ys = np.asarray(M["sm"]["n"]["ys"]); k0 = int(1 / s.dt); still, mv = M["still"], ~M["still"]
    off, d, di = np.zeros(nj), 0.005, 0.0; fix = (s["q"][k0:n] - s["u"][k0:n]).mean(0) - M["ref"]; off[still] = fix[still]
    res = lambda off, d, di: P.residuals(Q.corrected(s, off, d, di, n), M["est"], M["sm"])["r"][k0:]
    spread = lambda r, c: float((((r - r.mean(0)) / ys)[:, c] ** 2).mean()); J = np.flatnonzero(mv); G = np.arange(-.005, .0351, .005)
    def step(k):
        for _ in range(k): off[mv] += res(off, d, di).mean(0)[:nj][mv]
    for it in range(3):
        step(3); d = max(0.0, Q.low(G, [spread(res(off, x, di), J) for x in G]))
        if "gyro" in s:
            H = np.arange(-.005, .0301, .005); di = max(0.0, Q.low(H, [spread(res(off, d, x), slice(nj + 3, nj + 9)) for x in H]))
    step(2); return off, float(d), float(di)


def follow(R, dt):
    """Drift following: per joint, the offset moves towards the mean error of the last 10 s, once a second, at most RATE rad/s. Past only."""
    n, r, e0, k, W = R["n"], R["r"][:, :R["n"]], R["e"][0], int(1 / dt), int(10 / dt); s = np.zeros(n); S = np.zeros_like(r); c = np.vstack([np.zeros(n), np.cumsum(r, 0)])
    for a in range(0, len(r), k):
        if a + e0 >= int(Q.WARM / dt) and a >= W: s = s + np.clip((c[a] - c[a - W]) / W - s, -RATE, RATE)
        S[a:a + k] = s
    return S


def prepare(s, M, fp):
    """Start-up check and correction, once. Returns the residuals without and with drift following."""
    off, d, di = startup(s, M); R = fp.prepare(Q.corrected(s, off, d, di), M["est"], M["sm"], int(Q.WARM / s.dt)); k = int(Q.WARM / s.dt) - R["e"][0]
    R["r"] = R["r"] - R["r"][:k].mean(0)
    if "ie" in R: R["ie"] = R["ie"] - R["ie"][:k].mean(0)
    T = dict(R, r=R["r"].copy()); T["r"][:, :R["n"]] -= follow(R, s.dt); return dict(track=T, fixed=R), dict(off=off, delay=d, imu=di)


def starts(R, W, dt):
    e0 = R["e"][0]; a = [int(round((Q.WARM + Q.EVERY * k) / dt)) - e0 for k in range(2000)]; return [x for x in a if x + W <= len(R["e"])]


def method(b, M, fps, q, seed):
    """ALL the method sees: readings and commands since start-up. No onset, set-up, level, label or truth."""
    dt = D.dt_of(b); s = Signals(q, seed, "grounded", dt); out = {}
    if s.n < int((Q.WARM + Q.WIN) / dt) + 60: return {v: ([], []) for v in fps}, None, None
    A, cal = prepare(s, M, fps["track"]); names = None
    for v in fps:
        X, end, R = [], [], A[v]
        for a in starts(R, fps[v].W, dt):
            f = Q.features(R, a, fps[v]); names = list(f); X.append(list(f.values())); end.append((a + R["e"][0] + fps[v].W) * dt)
        out[v] = (X, end)
    return out, names, cal


_F = {}


def normal(b):
    if b not in _F: _F[b] = pickle.load(open(os.path.join(OUT, f"fp_{b}.pkl"), "rb"))
    return _F[b]


def old_method(b, q, seed):
    """Rung 25 as frozen."""
    X, end, *_ = Q.method(b, C.load(b), Q.normal(b), q, seed); return X, end


# ------------------------------------------------------------ one episode in every set-up and level
def job(a):
    sp, st, mode = a; b, c, dt = sp["body"], sp["cond"], D.dt_of(sp["body"]); M = load(b); n = D.body(b).n; sims = {}
    r = dict({k: sp[k] for k in ("seed", "body", "cond", "i", "joint", "T")}, onset=0.0 if c == "weak0" else sp["tc"] * dt, names=None, fell_by={}, W={v: [] for v in METHODS})
    for p in profs(b, c):
        w, L = p.split("_"); k = "sep" if w == "sep" else p
        if k not in sims:
            try: sims[k] = simulate(sp, st, None if w == "sep" else error_path(sp["seed"], L, n, dt, sp["T"], c == "fast"))
            except AssertionError as e: return dict(sp, error=str(e)[:80])
        o, g = sims[k]; fell = int(g["fell"]) if "fell" in g else -1; r["fell_by"][p] = None if fell < 0 else fell * dt
        q, tr = readings(o, sp, L)
        if mode == "raw":                                 # normal training runs: raw window statistics
            s = Signals(q, sp["seed"], "grounded", dt); fp = M["fp"]
            if s.n < int((Q.WARM + Q.WIN) / dt) + 60: continue
            A, _ = prepare(s, M, fp)
            for v in METHODS:
                R = A[v]
                for x in starts(R, fp.W, dt)[::2]:
                    z = P.window_fit(R, x, fp.W, fp.torque); B = P.design(R, x, fp.W, fp.torque)
                    r["W"][v].append(dict(b=z["b"], G=np.einsum("jta,jtb->jab", B, B) / fp.W, m=z["m"], inv=fp.inv_raw(R, x) if fp.leg else None, jit=R.get("jit")))
            continue
        F, names, cal = method(b, M, normal(b), q, sp["seed"]); r["names"] = names or r["names"]
        r[p] = {v: dict(X=np.array(X, np.float32), end=np.array(e)) for v, (X, e) in F.items()}
        if cal: r[p]["cal"] = dict(off_rms=float(np.sqrt(((cal["off"] - tr["off"]) ** 2).mean())), true_off_rms=float(np.sqrt((tr["off"] ** 2).mean())), delay=cal["delay"], true_delay=tr["delay"])
        if mode == "old" and p in HARD and c not in ("long30", "creep30", "fast", "weak0"):
            X, e = old_method(b, q, sp["seed"]); r[p]["old"] = dict(X=np.array(X, np.float32), end=np.array(e))
    return r


_POOL = None


def run(jobs, workers):
    global _POOL
    if workers <= 1: return [job(j) for j in jobs]
    from multiprocessing import get_context
    if _POOL is None:
        _POOL = get_context("spawn").Pool(workers); import atexit; atexit.register(_POOL.terminate)
    order = np.argsort([-j[0]["T"] for j in jobs]); out = [None] * len(jobs)
    for i, x in zip(order, _POOL.map(job, [jobs[i] for i in order], chunksize=1)): out[i] = x
    return out
