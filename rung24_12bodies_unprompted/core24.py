"""Rung 24 (Stage 2): notice the change AND say body or world, on 12 simulated bodies. SIMULATION ONLY.
Uses Rung 23's robots, noise, self-models, estimators and fingerprints unchanged. The method never receives the onset."""
import os, pickle, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); R23 = os.path.join(HERE, "..", "rung23_12bodies")
sys.path.insert(0, R23); sys.path.insert(0, HERE)
OUT = os.path.join(HERE, "out"); RES = os.path.join(HERE, "results"); os.makedirs(OUT, exist_ok=True); os.makedirs(RES, exist_ok=True)
M23 = os.path.join(R23, "out")
os.environ.setdefault("OUT23", os.path.join(OUT, "r23tmp")); os.environ.setdefault("POL23", os.path.join(OUT, "pol"))
import mujoco                                   # noqa: E402
import data23 as D, pipe23 as P                 # noqa: E402
from signals23 import Signals                   # noqa: E402

WARM, EVERY, WIN, K = 10.0, 5.0, 10.0, 3        # healthy start-up (s), seconds between checks, window (s), verdicts in a row
SPLIT = dict(size=4000000, fit=4200000, dev=4400000, smoke=4800000, test=6000000)
CT = D.CTYPES + ["weak8", "obst2", "obst_q", "long"]   # milder weak; 2x firmer; quarter stiffness (training only); 10 min normal
STEP = getattr(mujoco, "_mj_step24", mujoco.mj_step); mujoco._mj_step24 = STEP


def step_checked(m, d, n=1):
    STEP(m, d, n)
    if d.warning[mujoco.mjtWarning.mjWARN_BADQACC].number or d.warning[mujoco.mjtWarning.mjWARN_BADQPOS].number:
        raise AssertionError("simulation became unstable")


mujoco.mj_step = step_checked


def is_body(b, c): return c in D.bodyc(b) or c == "weak8"
def is_world(b, c): return c in D.worldc(b) or c in ("obst2", "obst_q")


def spec(split, b, c, i, onset=(30.0, 90.0), after=None):
    seed = SPLIT[split] + 10000 * D.BODIES.index(b) + 500 * CT.index(c) + i
    assert i < 500
    r, dt = np.random.default_rng([seed, 24]), D.dt_of(b)
    tc = int(round(r.uniform(*onset) / dt)); nj = {"g1": 2, "g1_carry": 2, "h1": 2}.get(b, 4)
    T = int(round(600 / dt)) if c == "long" else int(round((tc * dt + (after or D.span(c)) + WIN + 0.5) / dt))
    return dict(seed=seed, body=b, cond=c, i=i, tc=tc, joint=int(r.integers(0, nj)), ramp=D.RAMP if c.endswith("_s") else 0.0, T=T)


def simulate(sp, st):
    """Map the extra types onto Rung 23's simulator."""
    c, st = sp["cond"], dict(st)
    if c == "weak8": st["weak"], c = 0.8, "weak"
    elif c == "obst2": st["obstacle"], c = 2 * st["obstacle"], "obstacle"
    elif c == "obst_q": st["obstacle"], c = st["obstacle"] / 4, "obstacle"
    elif c == "long": c = "healthy"
    return D.body(sp["body"]).rollout(dict(sp, cond=c), sp["T"], st)


def arm_extra(R, a, W):
    """Contact comes and goes at one place on the path; a faulty joint is off all through the motion."""
    n = R["n"]; r = R["r"][a:a + W, :n]; s = np.median(np.abs(np.diff(r, axis=0))) / 0.6745 / np.sqrt(2) + 1e-6
    z = (r / s) ** 2; k = W // 50; e = z[:k * 50].reshape(k, -1, n).mean(1) if k else z
    e = z[:W // 10 * 10].reshape(-1, 10, n).mean(1)                    # 0.2 s blocks
    ex = np.maximum(e - 1.0, 0); tot = ex.sum(1); srt = np.sort(tot)[::-1]; q = max(1, len(tot) // 10)
    top = int(np.argmax(ex.sum(0)))
    calm = tot <= np.median(tot)
    return dict(burst=float(srt[:q].sum() / (srt.sum() + 1.0)), calm_top=float(np.log(ex[calm, top].mean() + 0.1)),
                joints_in_burst=float(ex[np.argsort(-tot)[:q]].sum(0).max() / (srt[:q].sum() + 1.0)))


def method(b, M, obs, seed, profile):
    """ALL the method sees: sensor readings since start-up. No onset, no label, no truth."""
    dt, fp = D.dt_of(b), M["fp"]; s = Signals(obs, seed, profile, dt)
    if s.n < int((WARM + WIN) / dt) + 60: return [], [], []
    R = fp.prepare(s, M["est"], M["sm"], int(WARM / dt)); e0, X, end, names = R["e"][0], [], [], []
    for k in range(10000):
        a = int(round((WARM + EVERY * k) / dt)) - e0
        if a + fp.W > len(R["e"]): break
        f = fp.features(R, a)
        if not fp.leg: f.update(arm_extra(R, a, fp.W))
        names = list(f); X.append(list(f.values())); end.append((a + e0 + fp.W) * dt)
    return X, end, names


_M = {}


def load(b):
    if b not in _M: _M[b] = pickle.load(open(os.path.join(M23, f"r23_model_{b}.pkl"), "rb"))
    return _M[b]


def job(a):
    sp, st, profiles = a
    b = sp["body"]; M = load(b)
    try: o, g = simulate(sp, st)
    except AssertionError as e: return dict(sp, error=str(e)[:80])
    fell = int(g["fell"]) if "fell" in g else -1
    r = dict({k: sp[k] for k in ("seed", "body", "cond", "i", "joint", "T")}, onset=sp["tc"] * D.dt_of(b), fell=None if fell < 0 else fell * D.dt_of(b))
    for p in profiles:
        X, end, names = method(b, M, o, sp["seed"], p); r[p] = dict(X=np.array(X, np.float32), end=np.array(end)); r["names"] = names or None
    if "touch" in g: r["touch"] = float(g["touch"][sp["tc"]:].mean())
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
