"""Rung 25 (Stage 3): Rung 24's always-on method with sensor offset, drift and delay. SIMULATION ONLY.
errors()  adds the sensor errors to what the robot reads (never seen by the method).
startup() the robot's own check: from its first 20 s of commands and readings it works out joint offsets and delays together."""
import os, pickle, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); R24 = os.path.join(HERE, "..", "rung24_12bodies_unprompted")
sys.path.insert(0, R24); sys.path.insert(0, HERE)
import core24 as C                                       # noqa: E402
from core24 import D, P, Signals                         # noqa: E402
OUT, RES = os.path.join(HERE, "out"), os.path.join(HERE, "results")
LEVELS = ["grounded", "moderate", "harsh"]
P.PROFILES = LEVELS                                      # score24 loops over these
MAX = dict(moderate=dict(enc=.01, drift=.002, gyro=.005, acc=.1, tilt=.01, delay=.010, imu=.005, jit=.001),
           harsh=dict(enc=.02, drift=.01, gyro=.0175, acc=.3, tilt=.03, delay=.020, imu=.020, jit=.002))
WARM, EVERY, WIN, K = 20.0, 5.0, 10.0, 3
SPLIT = dict(fit=4500000, dev=4620000, test=7000000)
CT = D.CTYPES + ["long", "weak0"]


def spec(split, b, c, i, onset=(30.0, 90.0), after=None):
    seed = SPLIT[split] + 10000 * D.BODIES.index(b) + 500 * CT.index(c) + i; assert i < 500
    r, dt = np.random.default_rng([seed, 25]), D.dt_of(b)
    tc = int(round(r.uniform(*onset) / dt)); nj = {"g1": 2, "g1_carry": 2, "h1": 2}.get(b, 4)
    T = int(round(600 / dt)) if c == "long" else int(round((tc * dt + (after or D.span(c)) + WIN + 0.5) / dt))
    return dict(seed=seed, body=b, cond=c, i=i, tc=tc, joint=int(r.integers(0, nj)), ramp=D.RAMP if c.endswith("_s") else 0.0, T=T)


def simulate(sp, st):
    if sp["cond"] == "weak0": return D.body(sp["body"]).rollout(dict(sp, cond="weak", tc=0), sp["T"], st)      # faulty from the first step
    return C.simulate(sp, st)


def lagged(x, sec, dt):
    t = np.arange(len(x)); return np.stack([np.interp(t - np.asarray(sec) / dt, t, x[:, j]) for j in range(x.shape[1])], 1)


def errors(o, seed, level, dt, only=None):
    """What the sensors deliver. Returns readings and the hidden truth (for the accuracy table only)."""
    ok = np.isfinite(o["q"]).all(1); T = len(ok) if ok.all() else int(np.argmin(ok)); o = {k: np.array(v[:T], float) for k, v in o.items()}
    if level == "grounded": return o, dict(off=np.zeros(o["q"].shape[1]), delay=0.0, imu=0.0)
    m = MAX[level] if only is None else {k: (v if k in only else 0.0) for k, v in MAX[level].items()}
    r = np.random.default_rng([seed, LEVELS.index(level), 2500]); n = o["q"].shape[1]; tm = np.arange(T)[:, None] * dt
    off, dr = r.uniform(-1, 1, n) * m["enc"], r.uniform(-1, 1, n) * m["drift"]
    vec = lambda a: (lambda v: v / np.linalg.norm(v))(r.normal(size=3)) * r.uniform(0, 1) * a
    d, di, jt = r.uniform(0, 1) * m["delay"], r.uniform(0, 1) * m["imu"], r.normal(size=T) * m["jit"]
    o["q"] = lagged(o["q"], d + jt, dt) + off + dr * tm / 600
    for k, a in (("gyro", "gyro"), ("acc", "acc"), ("grav", "tilt")):
        e = vec(m[a])
        if k in o: o[k] = lagged(o[k], d + di + jt, dt) + e
    return o, dict(off=off, delay=d, imu=di)


def corrected(s, off, d, di, n=None):
    """Readings with offsets removed and commands lined up with them. IMU is shifted to match the joints."""
    z = object.__new__(Signals); z.dt, z.used, z.n = s.dt, set(), n or s.n; z._d = {}
    for k in s._d:
        x = s[k][:z.n + 50]
        x = x - off if k == "q" else lagged(x, d, s.dt) if k == "u" else lagged(x, -di, s.dt) if di else x
        z._d[k] = x[:z.n]
    return z


def low(grid, L):
    """Lowest point, refined by a parabola through its neighbours."""
    i = int(np.argmin(L))
    if 0 < i < len(L) - 1:
        a, b, c = L[i - 1:i + 2]; return grid[i] + 0.5 * (a - c) / (a - 2 * b + c + 1e-12) * (grid[1] - grid[0])
    return grid[i]


def startup(s, M):
    """Offsets and delays that make the robot's own model fit its first 20 s best. Uses commands and readings only."""
    n = int(WARM / s.dt); nj = s["q"].shape[1]; ys = np.asarray(M["sm"]["n"]["ys"]); off, d, di = np.zeros(nj), 0.005, 0.0; k0 = int(1 / s.dt)
    res = lambda off, d, di: P.residuals(corrected(s, off, d, di, n), M["est"], M["sm"])["r"][k0:]
    spread = lambda r, c: float((((r - r.mean(0)) / ys)[:, c] ** 2).mean())
    J = slice(0, nj); G = np.arange(-.005, .0351, .005)
    for it in range(3):
        for _ in range(3): off = off + res(off, d, di).mean(0)[:nj]
        d = max(0.0, low(G, [spread(res(off, x, di), J) for x in G]))                    # a reading cannot come early
        if "gyro" in s:
            H = np.arange(-.005, .0301, .005); di = max(0.0, low(H, [spread(res(off, d, x), slice(nj + 3, nj + 9)) for x in H]))
    for _ in range(2): off = off + res(off, d, di).mean(0)[:nj]
    return off, float(d), float(di)


def prepare(s, M, fp):
    """Start-up check, correction, then Rung 23's fingerprint inputs with the start-up mean error removed. Never re-zeroed later."""
    off, d, di = startup(s, M); z = corrected(s, off, d, di); R = fp.prepare(z, M["est"], M["sm"], int(WARM / s.dt)); k = int(WARM / s.dt) - R["e"][0]
    R["r"] = R["r"] - R["r"][:k].mean(0)
    if "ie" in R: R["ie"] = R["ie"] - R["ie"][:k].mean(0)
    return R, dict(off=off, delay=d, imu=di)


def starts(R, W, dt):
    e0 = R["e"][0]; a = [int(round((WARM + EVERY * k) / dt)) - e0 for k in range(400)]; return [x for x in a if x + W <= len(R["e"])]


def features(R, a, fp):
    f = fp.features(R, a)
    if not fp.leg: f.update(C.arm_extra(R, a, fp.W))
    return f


def method(b, M, fp, readings, seed):
    """ALL the method sees: sensor readings since start-up. No onset, no error values, no label, no truth."""
    dt = D.dt_of(b); s = Signals(readings, seed, "grounded", dt)
    if s.n < int((WARM + WIN) / dt) + 60: return [], [], [], None
    R, cal = prepare(s, M, fp); X, end, names = [], [], []
    for a in starts(R, fp.W, dt):
        f = features(R, a, fp); names = list(f); X.append(list(f.values())); end.append((a + R["e"][0] + fp.W) * dt)
    return X, end, names, cal


_F = {}


def normal(b):                                            # fingerprint with normal ranges refit for this rung
    if b not in _F: _F[b] = pickle.load(open(os.path.join(OUT, f"fp_{b}.pkl"), "rb"))
    return _F[b]


def job(a):
    sp, st, mode, only = a; b, dt = sp["body"], D.dt_of(sp["body"]); M = C.load(b)
    try: o, g = simulate(sp, st)
    except AssertionError as e: return dict(sp, error=str(e)[:80])
    fell = int(g["fell"]) if "fell" in g else -1
    r = dict({k: sp[k] for k in ("seed", "body", "cond", "i", "joint", "T")}, onset=0.0 if sp["cond"] == "weak0" else sp["tc"] * dt, fell=None if fell < 0 else fell * dt, names=None)
    if mode == "raw":                                     # normal training episodes: raw window statistics are fitted later
        r["W"] = []
        for L in LEVELS:
            q, _ = errors(o, sp["seed"], L, dt); s = Signals(q, sp["seed"], "grounded", dt); fp = M["fp"]
            if s.n < int((WARM + WIN) / dt) + 60: continue
            R, _ = prepare(s, M, fp)
            for a in starts(R, fp.W, dt)[::2]:
                w = P.window_fit(R, a, fp.W, fp.torque); A = P.design(R, a, fp.W, fp.torque)
                r["W"].append(dict(b=w["b"], G=np.einsum("jta,jtb->jab", A, A) / fp.W, m=w["m"], inv=fp.inv_raw(R, a) if fp.leg else None, jit=R.get("jit")))
        return r
    for L in LEVELS:
        q, tr = errors(o, sp["seed"], L, dt, only); X, end, names, cal = method(b, M, normal(b), q, sp["seed"])
        r[L] = dict(X=np.array(X, np.float32), end=np.array(end)); r["names"] = names or r["names"]
        if cal: r[L]["cal"] = dict(off_rms=float(np.sqrt(((cal["off"] - tr["off"]) ** 2).mean())), true_off_rms=float(np.sqrt((tr["off"] ** 2).mean())), delay=cal["delay"], true_delay=tr["delay"], imu=cal["imu"], true_imu=tr["imu"])
        if mode == "both" and L != "grounded" and sp["cond"] != "long":   # frozen Stage 2 method on the same readings
            x, e, nm = C.method(b, M, q, sp["seed"], "grounded"); r[L]["X2"], r[L]["end2"] = np.array(x, np.float32), np.array(e)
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
