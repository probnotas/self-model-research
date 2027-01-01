"""Rung 27: take the followed drift out of the joint reading BEFORE any model sees it. SIMULATION ONLY.
Methods   input  Rung 27: reading minus followed drift goes into every model    track  Rung 26: followed drift leaves the forecast error only
Everything else is Rung 26's core26.py, unchanged, including the follow rule and its limit."""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); R26 = os.path.join(HERE, "..", "rung26_shared_sensor_drift"); sys.path.insert(0, R26)
import core26 as K                                       # noqa: E402
from core26 import D, N, P, Q, Signals                   # noqa: E402
RATE = K.RATE


def small_predict(m, X):
    """Same network, padded to 256 rows: the one-second steps are short."""
    L = len(X)
    if L > 256: return K.predict(m, X)
    x = np.zeros((256, X.shape[1]), np.float32); x[:L] = (X - m["n"]["xm"]) / m["n"]["xs"]; return np.asarray(N._f(m["p"], x))[:L] * m["n"]["ys"] + m["n"]["ym"]


def cut(s, q, lo, hi):
    z = object.__new__(Signals); z.dt, z.used, z.n = s.dt, set(), hi - lo; z._d = {k: (q if k == "q" else s[k])[lo:hi] for k in s._d}; return z


def follow_input(s, M, feed=True):
    """Once a second: the offset moves towards the mean error of the last 10 s, at most RATE rad/s (Rung 26's rule), and the next second's readings are corrected
    with it before the self-model forecasts from them. Uses the past only. feed=False: the self-model keeps getting the uncorrected reading (Rung 26)."""
    dt = s.dt; T, n = s["q"].shape; k, W, w0 = int(1 / dt), int(10 / dt), int(Q.WARM / dt); back = int(round(P.H_S / dt)) + int(round(.5 / dt))
    q = np.array(s["q"], float); res = lambda lo, hi: P.residuals(cut(s, q, lo, hi), M["est"], M["sm"]); R = res(0, w0); e0 = R["e"][0]; base = R["r"][:, :n].mean(0)
    err, S, x = np.zeros((T, n)), np.zeros((T, n)), np.zeros(n); err[e0:w0] = R["r"][:, :n] - base; keep, N.predict = N.predict, small_predict
    try:
        for a in range(w0, T, k):
            b = min(a + k, T); x = x + np.clip(err[a - W:a].mean(0) - x, -RATE, RATE); S[a:b] = x
            if feed: q[a:b] -= x
            err[a:b] = res(a - back, b)["r"][-(b - a):, :n] - base + (x if feed else 0)
    finally: N.predict = keep
    return S


def prepare(s, M, fp):
    """Start-up check once (Rung 26's), then both methods' residuals."""
    off, d, di = K.startup(s, M); z = Q.corrected(s, off, d, di); w0 = int(Q.WARM / s.dt); S = follow_input(z, M); y = cut(z, z["q"] - S, 0, z.n); out = {}
    for v, x in (("track", z), ("input", y)):
        R = fp.prepare(x, M["est"], M["sm"], w0); k = w0 - R["e"][0]; R["r"] = R["r"] - R["r"][:k].mean(0)
        if "ie" in R: R["ie"] = R["ie"] - R["ie"][:k].mean(0)
        if v == "track": R["r"][:, :R["n"]] -= K.follow(R, s.dt)
        out[v] = R
    return out, dict(off=off, delay=d, imu=di), S


def method(b, M, fps, q, seed):
    """ALL the method sees: readings and commands since start-up."""
    dt = D.dt_of(b); s = Signals(q, seed, "grounded", dt); out = {}
    if s.n < int((Q.WARM + Q.WIN) / dt) + 60: return {v: ([], []) for v in fps}, None, None, None
    A, cal, S = prepare(s, M, fps["input"]); names = None
    for v in fps:
        X, end, R = [], [], A[v]
        for a in K.starts(R, fps[v].W, dt): f = Q.features(R, a, fps[v]); names = list(f); X.append(list(f.values())); end.append((a + R["e"][0] + fps[v].W) * dt)
        out[v] = (X, end)
    return out, names, cal, S
