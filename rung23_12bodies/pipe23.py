"""Rung 23: one body-or-world procedure for all 12 bodies. SIMULATION ONLY.

  1. (legged) body velocity is ESTIMATED from encoders + IMU by a small network; nothing downstream sees the true one.
  2. Self-model: predicts the robot's own readings 0.5 s ahead from its readings now and the commands in between.
  3. Fingerprint over a 10 s window: each joint's prediction error is regressed on what an actuator fault would scale
     with (commanded effort, speed, direction of motion, constant). The coefficients are compared with normal operation.
  4. A logistic classifier per body turns the fingerprints into body / not body; it repeats every 5 s, and a repair is
     requested after 3 body verdicts in a row (Rung 22's rule).
Every reading comes through signals23.Signals."""
import numpy as np
import data23 as D
import nets23 as N
from signals23 import Signals

H_S, WIN_S, EVERY_S, RULE = 0.5, 10.0, 5.0, 3
PROFILES = ["grounded", "stress"]
MIX = ["clean", "grounded", "stress"]


# ------------------------------------------------------------------ velocity estimator (legged)
def est_inputs(s):
    k = lambda sec: max(1, int(round(sec / s.dt)))
    lag = lambda x, n: np.concatenate([np.repeat(x[:1], n, 0), x[:-n]]) if n else x
    ma = lambda x, n: (np.cumsum(np.concatenate([np.repeat(x[:1], n, 0), x]), 0)[n:] - np.cumsum(np.concatenate([np.repeat(x[:1], n, 0), x]), 0)[:-n]) / n
    q, u = s["q"], s["u"]
    a, b, c = k(.04), k(.1), k(.2)
    return np.concatenate([q, q - lag(q, a), q - lag(q, b), q - lag(q, c), u - q, s["gyro"], s["grav"], s["acc"], ma(s["gyro"], b), ma(s["acc"], b),
                           ma(s["acc"], c), ma(s["grav"], c), ma(s["gyro"], c)], 1)


def fit_estimator(specs, recs, seed=0, n_max=250000):
    rng, X, Y = np.random.default_rng(seed), [], []
    per = n_max // (len(specs) * len(MIX))
    for sp, (o, g) in zip(specs, recs):
        for p in MIX:
            s = Signals(o, sp["seed"], p, D.dt_of(sp["body"]))
            i = rng.choice(s.n, min(per, s.n), False)
            X.append(est_inputs(s)[i]); Y.append(np.asarray(g["vel"], np.float64)[i])
    return N.fit(np.concatenate(X), np.concatenate(Y), seed)


# ------------------------------------------------------------------ self-model
def streams(s, est):
    """What the self-model predicts: joints, and on legged robots orientation, turn rate and ESTIMATED velocity."""
    if est is None:
        return s["q"], None
    v = N.predict(est, est_inputs(s))
    return s["q"], np.concatenate([v, s["gyro"], s["grav"]], 1)


def sm_io(s, base):
    q, u = s["q"], s["u"]
    H = int(round(H_S / s.dt)); L = max(1, int(round(.06 / s.dt))); L2 = max(2, int(round(.16 / s.dt)))
    t = np.arange(L2, s.n - H); e = t + H
    ks = sorted({max(1, int(round(f * H))) for f in (.08, .2, .4, .6, .8, 1.0)})
    X = [u[e]] + [u[e - k] - u[e] for k in ks] + [q[t] - u[t], q[t - L] - q[t], q[t - L2] - q[t]]
    Y = [q[e]]
    if base is not None:
        X += [base[t], base[t - L]]; Y.append(base[e])
    return t, np.concatenate(X, 1), np.concatenate(Y, 1)


def fit_self_model(specs, recs, est, seed=0, n_max=300000):
    rng, X, Y = np.random.default_rng(seed + 1), [], []
    per = n_max // (len(specs) * len(MIX))
    for sp, (o, _) in zip(specs, recs):
        for p in MIX:
            s = Signals(o, sp["seed"], p, D.dt_of(sp["body"]))
            t, x, y = sm_io(s, streams(s, est)[1])
            i = rng.choice(len(t), min(per, len(t)), False); X.append(x[i]); Y.append(y[i])
    return N.fit(np.concatenate(X), np.concatenate(Y), seed)


# ------------------------------------------------------------------ inverse model (legged): which leg stops doing as told
def inv_inputs(s, g):
    """One leg's own joints around step t, plus the body's orientation and turn rate."""
    q = s["q"][:, g]; i = np.arange(s.n); at = lambda k: q[np.clip(i + k, 0, s.n - 1)]
    return np.concatenate([q] + [at(k) - q for k in (-4, -2, -1, 1, 2, 4)] + [s["grav"], s["gyro"]], 1)


def effort(s, torque): return s["u"] if torque else s["u"] - s["q"]


def fit_inverse(specs, recs, groups, torque, seed=0, n_max=200000):
    """Per leg: the commanded effort that normally goes with this motion."""
    out = []
    for j, g in enumerate(groups):
        rng, X, Y = np.random.default_rng(seed + 10 + j), [], []
        per = n_max // (len(specs) * len(MIX))
        for sp, (o, _) in zip(specs, recs):
            for p in MIX:
                s = Signals(o, sp["seed"], p, D.dt_of(sp["body"]))
                i = rng.choice(np.arange(4, s.n - 4), min(per, s.n - 8), False)
                X.append(inv_inputs(s, g)[i]); Y.append(effort(s, torque)[i][:, g])
        out.append(N.fit(np.concatenate(X), np.concatenate(Y), seed + j, steps=3000))
    return out


def jitter(s, n):
    """Encoder noise level, measured on the robot's own readings before the change (third differences)."""
    return float(np.log(np.median(np.abs(np.diff(s["q"][:n], 3, axis=0))) + 1e-7))


def residuals(s, est, sm):
    """Per step e = t + 0.5 s: prediction error, predicted joints, commanded effort. Aligned to the step predicted."""
    q, base = streams(s, est)
    t, X, Y = sm_io(s, base)
    P = N.predict(sm, X)
    H = int(round(H_S / s.dt)); n = q.shape[1]
    qh = P[:, :n]
    v = np.gradient(qh, axis=0) / s.dt
    return dict(e=t + H, r=Y - P, qh=qh, v=v, u=s["u"][t + H], n=n, dt=s.dt)


# ------------------------------------------------------------------ window fingerprints
def design(R, a, W, torque):
    g = R["u"][a:a + W] if torque else (R["u"] - R["qh"])[a:a + W]
    v = R["v"][a:a + W]
    return np.stack([np.ones_like(g), g, v, np.tanh(v / 0.05)], -1).transpose(1, 0, 2)        # (joints, steps, 4)


def ols(A, y):
    """Batched least squares; returns coefficients and fitted values."""
    G = np.einsum("jta,jtb->jab", A, A); sc = np.sqrt(np.einsum("jaa->ja", G) / A.shape[1]) + 1e-9
    G = G + 1e-6 * A.shape[1] * np.einsum("ja,ab->jab", sc ** 2, np.eye(A.shape[2]))
    b = np.linalg.solve(G, np.einsum("jta,jt->ja", A, y)[..., None])[..., 0]
    return b, np.einsum("jta,ja->jt", A, b)


def window_fit(R, a, W, torque, b0=None):
    """Each joint's error explained by an actuator model (constant, effort, speed, direction), beyond the normal amount."""
    n, A = R["n"], design(R, a, W, torque)
    y = R["r"][a:a + W, :n].T
    if b0 is not None: y = y - np.einsum("jta,ja->jt", A, b0)
    b, f = ols(A, y)
    s2 = ((y - f) ** 2).mean(1)                                     # what the actuator model does not explain
    en = lambda k: (ols(A[..., k], y)[1] ** 2).mean(1)
    base = R["r"][a:a + W, n:]
    return dict(b=b, fit=(f ** 2).mean(1), s2=s2, effort=en([1]), speed=en([2, 3]), const=en([0]), m=base.mean(0), sd=base.std(0), W=W)


def jac_T(arm, q):
    """End-effector position Jacobian at measured joint angles (known kinematics)."""
    import mujoco
    m, d = arm.m, arm._ik
    J = np.zeros((3, m.nv)); d.qpos[:len(arm.key)] = arm.key; d.qpos[arm.qa] = q
    mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d); mujoco.mj_jacBody(m, d, J, None, arm.ee)
    return J[:, arm.va].copy()


def wrench_fit(R, a, W, arm, sj):
    """How much of the arm's joint error one outside force at the hand would explain, against one bad joint. Units: noise sd."""
    n, step = R["n"], max(1, W // 50)
    k = np.arange(a, a + W, 5); r = R["r"][k] / sj
    Jt = R["J"][k // R["Jstep"]]                                  # (m, 3, n)
    M = np.transpose(Jt, (0, 2, 1)) / (arm.kp0[:n] * sj)[None, :, None]  # error per newton
    A = M.reshape(-1, 3); y = r.reshape(-1)
    F = np.linalg.solve(A.T @ A + 1e-9 * np.eye(3), A.T @ y)
    ew = y @ y - ((y - A @ F) ** 2).sum()
    bl, eb, f = len(k) // 20, 0.0, []                            # a force that may change every 0.5 s (contact)
    for i in range(20):
        Ab, yb = M[i * bl:(i + 1) * bl].reshape(-1, 3), r[i * bl:(i + 1) * bl].reshape(-1)
        Fb = np.linalg.solve(Ab.T @ Ab + 1e-3 * np.trace(Ab.T @ Ab) * np.eye(3), Ab.T @ yb); f.append(Fb)
        eb += yb @ yb - ((yb - Ab @ Fb) ** 2).sum()
    f = np.array(f); per = (r ** 2).sum(0)
    return dict(total=per.sum() - r.size, single=per.max() - len(r), rest=per.sum() - per.max() - (n - 1) * len(r), wrench=ew, contact=eb,
                steady=np.linalg.norm(f.mean(0)) / (np.linalg.norm(f, axis=1).mean() + 1e-9))


class Fingerprint:
    """Turns one window into features. Normal ranges come from normal training episodes only."""
    def __init__(self, b):
        self.b, self.leg = b, D.is_leg(b)
        self.torque = b == "ant"
        self.groups = D.body(b).groups if self.leg else [[j] for j in range(D.body(b).n)]
        self.W = int(round(WIN_S / D.dt_of(b)))

    def prepare(self, s, est, sm, tc):
        R = residuals(s, est, sm)
        if self.leg:
            y = effort(s, self.torque)[R["e"]]; v = np.zeros_like(s["q"]); v[2:-2] = (s["q"][4:] - s["q"][:-4]) / (4 * s.dt); v = v[R["e"]]
            P_ = np.zeros_like(y)
            for g, m in zip(self.groups, self.inv): P_[:, g] = N.predict(m, inv_inputs(s, g))[R["e"]]
            R.update(ie=y - P_, ip=P_, iv=v, jit=jitter(s, tc))
        if not self.leg:
            arm = D.body(self.b); R["Jstep"] = 5
            R["J"] = np.array([jac_T(arm, q) for q in s["q"][R["e"]][::5]])
        return R

    def inv_raw(self, R, a):
        """Per leg: log mean squared inverse error; per joint: how the error scales with effort (lost strength) and speed (drag)."""
        e, p, v = (R[k][a:a + self.W].T for k in ("ie", "ip", "iv"))
        A = np.stack([np.ones_like(p), p, v], -1); b, _ = ols(A, e)
        return np.log([(e[g] ** 2).mean() + 1e-12 for g in self.groups]), b[:, 1], b[:, 2]

    def fit_inv_normal(self, prepared):
        """prepared: per sensor-noise level, (residuals, window starts) of normal episodes."""
        self.lev = []
        for P_ in prepared:
            x = [self.inv_raw(R, a) for R, k in P_ for a in k]
            self.lev.append((np.mean([R["jit"] for R, _ in P_]), [(np.mean([w[i] for w in x], 0), np.std([w[i] for w in x], 0) + 1e-6) for i in range(3)]))
        self.lev.sort(key=lambda t: t[0])

    def inv_features(self, R, a):
        x = self.inv_raw(R, a); J = [l[0] for l in self.lev]; z = []
        for i in range(3):
            ref = [np.array([np.interp(R["jit"], J, [l[1][i][k][c] for l in self.lev]) for c in range(len(x[i]))]) for k in (0, 1)]
            z.append((x[i] - ref[0]) / ref[1])
        gr = lambda w: np.array([w[g].mean() for g in self.groups])
        f = {}
        for nm, w in zip(("mis", "weaker", "drag"), (z[0], gr(z[1]), gr(z[2]))):
            w = np.arcsinh(w); o = np.sort(w)[::-1]
            f[nm], f[nm + "_lead"] = o[0], o[0] - o[1:].mean()
        f["mis_all"] = float(np.arcsinh(z[0]).mean())
        return f

    def fit_normal(self, prepared):
        """prepared: (residuals, window starts) of normal episodes at the grounded profile."""
        w = [window_fit(R, a, self.W, self.torque) for R, k in prepared for a in k]
        self.b0 = np.median([x["b"] for x in w], 0)
        w = [window_fit(R, a, self.W, self.torque, self.b0) for R, k in prepared for a in k]
        self.c0 = np.mean([x["fit"] for x in w], 0)                  # normal leftover, per joint
        M = np.array([x["m"] for x in w]); self.m0, self.ms = M.mean(0), M.std(0) + 1e-9

    def features(self, R, a):
        w = window_fit(R, a, self.W, self.torque, self.b0)
        zj = w["fit"] / (self.c0 + 4 * w["s2"] / self.W)            # per joint: about 1 = normal at any noise level
        G = np.array([zj[g].mean() for g in self.groups])
        o = np.sort(G)[::-1]
        L = lambda x: np.log(x + 0.1)
        top = max(self.groups[int(np.argmax(G))], key=lambda j: zj[j])
        f = dict(size=L(o[0]), second=L(o[1]), lead=L(o[0]) - L(o[1:].mean()), share=o[0] / o.sum())
        for k in ("effort", "speed", "const"): f[k] = float(w[k][top] / (w["fit"][top] + 1e-12))
        m, sd = w["m"], w["sd"]
        if self.leg:
            zm = (m - self.m0) / np.sqrt(self.ms ** 2 + sd ** 2 / len(R["r"][a:a + self.W]))
            f["vel"], f["turn"], f["tilt"] = (L(np.mean(zm[k] ** 2)) for k in (slice(0, 3), slice(3, 6), slice(6, 9)))
            f["steady"] = float(np.linalg.norm((m - self.m0)[:2]) / (np.linalg.norm(R["r"][a:a + self.W, R["n"]:R["n"] + 2] - self.m0[:2], axis=1).mean() + 1e-9))
            f.update(self.inv_features(R, a))
        else:
            w = wrench_fit(R, a, self.W, D.body(self.b), self.sj_of(R, a))
            q = lambda x: np.log(max(x, 0) + 100.0)
            f["one_joint"], f["other_joints"] = q(w["single"]), q(w["rest"])
            f["force_fit"], f["contact_fit"], f["steady"] = q(w["wrench"]) - q(w["total"]), q(w["contact"]) - q(w["total"]), w["steady"]
        return f

    def sj_of(self, R, a):
        """Noise level of the joints right now, from step-to-step jitter (no truth, no profile label needed)."""
        x = np.diff(R["r"][a:a + self.W, :R["n"]], axis=0)
        return np.full(R["n"], np.median(np.abs(x)) / 0.6745 / np.sqrt(2) + 1e-6)


# ------------------------------------------------------------------ classifier, repeated decisions
def logistic(X, y, w, l2=1.0, it=60):
    mu, sd = X.mean(0), X.std(0) + 1e-9
    A = np.c_[(X - mu) / sd, np.ones(len(X))]; b = np.zeros(A.shape[1]); P = np.diag(np.r_[np.full(X.shape[1], l2), 0])
    w = w / w.mean()
    for _ in range(it):
        p = 1 / (1 + np.exp(-np.clip(A @ b, -30, 30)))
        g = A.T @ (w * (p - y)) + P @ b
        Hs = (A * (w * p * (1 - p))[:, None]).T @ A + P + 1e-6 * np.eye(len(b))
        st = np.linalg.solve(Hs, g); b -= st
        if np.abs(st).max() < 1e-6: break
    return dict(mu=mu.tolist(), sd=sd.tolist(), b=b.tolist())


def score(m, X):
    return np.c_[(X - np.array(m["mu"])) / np.array(m["sd"]), np.ones(len(X))] @ np.array(m["b"])


def windows(sp, R, W):
    """Row indices of the checks: from onset, every 5 s, until the deadline or a fall."""
    dt, e0 = R["dt"], R["e"][0]
    last = min(R["e"][-1] + 1 - W, sp["tc"] + int(round(D.span(sp["cond"]) / dt)))
    return [t - e0 for t in range(max(sp["tc"], e0), last + 1, int(round(EVERY_S / dt)))]


def ask(verdicts, K=RULE):
    run = 0
    for j, v in enumerate(verdicts):
        run = run + 1 if v else 0
        if run >= K: return j
    return None


def episode_rows(b, specs, recs, est, sm, fp, profile):
    out = []
    for sp, (o, g) in zip(specs, recs):
        s = Signals(o, sp["seed"], profile, D.dt_of(b))
        r = dict({k: sp[k] for k in ("seed", "cond", "i", "tc", "joint")}, fell=int(g["fell"]) if "fell" in g else -1, X=[])
        if s.n > sp["tc"] + fp.W + 60:
            R = fp.prepare(s, est, sm, sp["tc"])
            F = [fp.features(R, a) for a in windows(sp, R, fp.W)]
            r["X"] = [[f[k] for k in f] for f in F]
            if F: r["names"] = list(F[0])
        out.append(r)
    return out
