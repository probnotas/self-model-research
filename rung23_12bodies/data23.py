"""Rung 23: episode lists, seeds and parallel rollouts for all 12 bodies. SIMULATION ONLY."""
import json, os, sys
from multiprocessing import get_context
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import arms23, legs23  # noqa: E402
OUT = os.environ.get("OUT23", os.path.join(HERE, "out")); os.makedirs(OUT, exist_ok=True)
RES = os.path.join(HERE, "results"); os.makedirs(RES, exist_ok=True)
BODIES = legs23.LEGGED + list(arms23.ARMS)
SPLIT = dict(model=3000000, size=3200000, fit=3400000, accept=3600000, dev=3800000, test=5000000)   # + 10000 x body + 1000 x type + i
CTYPES = ["healthy", "weak", "damp", "stick", "weak_s", "damp_s", "stick_s", "patch", "floor", "push", "onefoot", "force", "obstacle", "load"]
RAMP, N_FAULT_JOINTS = 120.0, 4              # arm faults hit one of the first four joints from the base, which carry the load
SPAN = dict(sudden=70.0, slow=150.0)         # last check starts this long after onset (Rung 22)
CHECK = 10.0


def is_leg(b): return b in legs23.LEGGED
def conds(b): return legs23.CONDS if is_leg(b) else arms23.CONDS
def bodyc(b): return legs23.BODY if is_leg(b) else arms23.BODY
def worldc(b): return legs23.WORLD if is_leg(b) else arms23.WORLD
def dt_of(b): return 0.05 if b == "ant" else 0.02
def span(c): return SPAN["slow" if c.endswith("_s") or c == "healthy" else "sudden"]


def spec(split, b, c, i):
    seed = SPLIT[split] + 10000 * BODIES.index(b) + 500 * CTYPES.index(c) + i
    r = np.random.default_rng([seed, 7])
    dt = dt_of(b)
    tc = int(round(r.uniform(*((4.0, 6.0) if is_leg(b) else (8.0, 12.0))) / dt))
    nj = {"g1": 2, "g1_carry": 2, "h1": 2}.get(b, 4)
    return dict(seed=seed, body=b, cond=c, i=i, tc=tc, joint=int(r.integers(0, nj)), ramp=RAMP if c.endswith("_s") else 0.0,
                T=int(round((tc * dt + span(c) + CHECK + 0.5) / dt)))


_B = {}


def body(b):
    if b not in _B:
        _B[b] = legs23.Legged(b) if is_leg(b) else arms23.Arm(b)
    return _B[b]


def _one(a):
    sp, st = a
    return body(sp["body"]).rollout(sp, sp["T"], st)


_P = {}


def pool(n):
    """One lasting pool. Workers simulate on the CPU only; the parent keeps the GPU for network fitting."""
    if n not in _P:
        import jax; jax.devices()
        old = os.environ.get("JAX_PLATFORMS"); os.environ["JAX_PLATFORMS"] = "cpu"
        _P[n] = get_context("spawn").Pool(n)
        import atexit; atexit.register(_P[n].terminate)
        os.environ.pop("JAX_PLATFORMS") if old is None else os.environ.update(JAX_PLATFORMS=old)
    return _P[n]


def simulate(specs, strength, workers=6):
    """[(obs, gt)] in the order of specs."""
    order = np.argsort([-s["T"] for s in specs])
    if workers <= 1:
        return [_one((s, strength)) for s in specs]
    r = pool(workers).map(_one, [(specs[i], strength) for i in order], chunksize=1)
    out = [None] * len(specs)
    for i, x in zip(order, r):
        out[i] = x
    return out
