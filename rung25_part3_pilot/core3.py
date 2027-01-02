"""Part 3 pilot: after a confirmed body fault, update the self-model to the changed body. SIMULATION ONLY.
Detector, classifier, cutoff, normal ranges, start-up check, velocity estimator: Stage 3's (rung25_drift_delay), frozen and unchanged.
The "self-model" is every network that describes the robot's own body: the forward model, and on the G1 also the two per-leg inverse models.
Update methods   A none    B fine-tune on post-fault data    C the same with replay of stored healthy data    D small add-on network, the rest frozen"""
import functools, os, pickle, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); R25 = os.path.join(HERE, "..", "rung25_drift_delay"); sys.path.insert(0, R25); sys.path.insert(0, HERE)
import core25 as Q                                       # noqa: E402
from core25 import C, D, P, Signals                      # noqa: E402
import nets23 as N, run24, sim3                          # noqa: E402
import jax, jax.numpy as jnp, optax                      # noqa: E402
OUT, RES = os.path.join(HERE, "out"), os.path.join(HERE, "results")
ROBOTS = ["g1", "panda"]; SPLIT = dict(replay=8450000, train=8400000, held=8480000, test=9000000)
KINDS = ["healthy", "single", "seq", "world", "long"]
SET = dict(wait=60.0, window=180.0, gap=10.0, lr=1e-3, steps=2000, bs=512, replay=0.5, ad_lr=3e-3, ad_steps=1000, ad_width=16, ad_wd=1e-3, calib=0.25, lam=0.5)     # settings; the final values are in PREREG.md
CHAIN = 15                                               # at most this many updates in one episode


def faults(b): return ["weak", "damp", "weak_s", "damp_s"] if b == "g1" else ["weak", "damp", "stick", "weak_s", "damp_s", "stick_s"]
def worlds(b): return ["patch", "floor", "push", "onefoot"] if b == "g1" else ["force", "obstacle"]
def nj(b): return 2 if b == "g1" else 4


def episode(split, b, kind, i):
    """The schedule is fixed in advance and does not depend on what the method does."""
    seed = SPLIT[split] + 100000 * ROBOTS.index(b) + 10000 * KINDS.index(kind) + i if split == "test" else SPLIT[split] + 10000 * ROBOTS.index(b) + 1000 * KINDS.index(kind) + i
    r = np.random.default_rng([seed, 325]); dt, F, Wd = D.dt_of(b), faults(b), worlds(b); s = lambda x: int(round(x / dt)); t1 = r.uniform(90, 150); j = int(r.integers(nj(b))); j2 = int((j + r.integers(1, nj(b))) % nj(b))
    ev = lambda c, j, t: dict(c=c, joint=j, tc=s(t), ramp=D.RAMP if c.endswith("_s") else 0.0)
    if kind == "single":                                  # fault, then 480 s later a new event: in turn a world event and a body fault on another joint
        f = F[i % len(F)]; k = i // len(F); c2 = Wd[(k // 2) % len(Wd)] if k % 2 == 0 else F[(k // 2) % len(F)]; E = [ev(f, j, t1), ev(c2, j2 if c2 in F else int(r.integers(nj(b))), t1 + 480)]; T = t1 + 480 + D.span(c2) + 20
    elif kind == "seq": a, c = F[i % len(F)], F[int(r.integers(len(F)))]; E = [ev(a, j, t1), ev(c, j2, t1 + 510)]; T = 1200
    elif kind == "world": E = [ev(Wd[i % len(Wd)], int(r.integers(nj(b))), t1)]; T = t1 + 180
    else: E, T = [], 600 if kind == "long" else 120
    return dict(body=b, kind=kind, i=i, seed=seed, split=split, ev=E, T=s(T))


def norm(m, X): return ((X - m["n"]["xm"]) / m["n"]["xs"]).astype(np.float32)      # exactly what nets23.predict feeds the network


def apply(p, x):
    """nets23.predict on inputs already normalised: same chunks, same padding, output in normalised units."""
    k = 4096; out = []
    for i in range(0, len(x), k):
        c = x[i:i + k]; L = len(c); c = c if L == k else np.concatenate([c, np.zeros((k - L, x.shape[1]), np.float32)]); out.append(np.asarray(N._f(p, c))[:L])
    return np.concatenate(out)


# ------------------------------------------------------------ one episode's inputs and targets, computed once
class Stream:
    """Everything the networks read and predict, from sensor readings only."""
    def __init__(self, b, q, seed):
        dt = D.dt_of(b); M, fp = C.load(b), Q.normal(b); s = Signals(q, seed, "grounded", dt); off, d, di = Q.startup(s, M); z = Q.corrected(s, off, d, di); self.b, self.dt, self.fp, self.M = b, dt, fp, M
        self.R = fp.prepare(z, M["est"], M["sm"], int(Q.WARM / dt)); t, X, Y = P.sm_io(z, P.streams(z, M["est"])[1]); self.e, self.X, self.Y, self.n = self.R["e"], norm(M["sm"], X), Y, self.R["n"]; self.t = self.e * dt; del X
        self.I = [(norm(m, P.inv_inputs(z, g)[self.e]), P.effort(z, fp.torque)[self.e][:, g]) for g, m in zip(fp.groups, fp.inv)] if fp.leg else []
        k = int(Q.WARM / dt) - self.e[0]; self.bias = self.R["r"][:k].mean(0); self.ibias = [self.R["ie"][:k].mean(0)[g] for g in fp.groups] if fp.leg else []

    def data(self, w):
        """(inputs, targets) for the forward model and each inverse model, over the chosen steps. Start-up mean errors are taken out of the targets, as the frozen pipeline does."""
        return [(self.X[w], self.Y[w] - self.bias)] + [(x[w], y[w] - c) for (x, y), c in zip(self.I, self.ibias)]

    def actuator(self, qh, w=slice(None)):
        """The four actuator terms of the frozen fingerprint (constant, effort, speed, direction), per joint."""
        return P.design(dict(u=self.R["u"][w], qh=qh, v=np.gradient(qh, axis=0) / self.dt), 0, len(qh), self.fp.torque)

    def forward(self, net):
        """The forward model's prediction, with its calibration terms if it has any."""
        y = net(self.X)
        if net.cal is not None: y[:, :self.n] += np.einsum("jta,ja->tj", self.actuator(y[:, :self.n]), net.cal)
        return y

    def learn(self, nets, ts, how, seed, S):
        """One whole update from the window that starts at ts. With calib > 0 that last share of the window is kept out of the training and used for the calibration only."""
        te = ts + S["window"] * (1 - S["calib"]); nets = update(nets, self.data((self.t >= ts) & (self.t < te)), how, self.b, seed, S)
        if S["calib"] and how != "A": nets[0] = self.calibrate(Net(nets[0].m, nets[0].p, nets[0].a), (self.t >= te) & (self.t < ts + S["window"])); nets[0].cal = nets[0].cal * S["lam"]
        return nets

    def calibrate(self, net, w):
        """Last step of an update. The frozen detector expects each joint's error to carry a small steady pattern (fp.b0), measured on the healthy robot with the factory model. The updated
        model gets one linear term per joint so that its errors on the steps w carry that same pattern. Detector, classifier and cutoff stay as they are."""
        i = np.flatnonzero(w); i = slice(i[0], i[-1] + 1); y = net(self.X[i]); A = self.actuator(y[:, :self.n], i); b, _ = P.ols(A, (self.Y[i] - self.bias - y)[:, :self.n].T); net.cal = b - self.fp.b0; return net

    def residuals(self, nets):
        """Rung 25's residual record, with these networks."""
        P_ = self.forward(nets[0]); qh = P_[:, :self.n]; R = dict(self.R, r=self.Y - P_ - self.bias, qh=qh, v=np.gradient(qh, axis=0) / self.dt)
        if self.I:
            ie, ip = np.zeros_like(self.R["ie"]), np.zeros_like(self.R["ip"])
            for g, m, (x, y), c in zip(self.fp.groups, nets[1:], self.I, self.ibias): p = m(x); ip[:, g] = p; ie[:, g] = y - p - c
            R.update(ie=ie, ip=ip)
        return R


# ------------------------------------------------------------ networks and updates
class Net:
    """A frozen network, possibly fine-tuned (p) and with an add-on (a)."""
    def __init__(self, m, p=None, a=None, cal=None): self.m, self.p, self.a, self.cal = m, m["p"] if p is None else p, a, cal
    def __call__(self, x):
        y = apply(self.p, x) * self.m["n"]["ys"] + self.m["n"]["ym"]
        for a in self.a or []: y = y + apply(a, x) * self.m["n"]["ys"]
        return y


def frozen(b): M, fp = C.load(b), Q.normal(b); return [Net(M["sm"])] + ([Net(m) for m in fp.inv] if fp.leg else [])


@functools.partial(jax.jit, static_argnums=(6, 7, 8))
def _train(p, base, x, y, xr, yr, k, kr, steps, key, lr, wd):
    """k samples from the new data and kr from the store in every step. base: fixed output added to the trained network's (zero for fine-tuning)."""
    opt = optax.adamw(optax.cosine_decay_schedule(lr, steps), weight_decay=wd); st = opt.init(p)
    def one(c, key):
        p, st = c; a, b_ = jax.random.split(key); i = jax.random.randint(a, (k,), 0, x.shape[0]); X, Y, B = x[i], y[i], base[i]
        if kr: j = jax.random.randint(b_, (kr,), 0, xr.shape[0]); X, Y, B = jnp.concatenate([X, xr[j]]), jnp.concatenate([Y, yr[j]]), jnp.concatenate([B, jnp.zeros((kr, B.shape[1]))])
        l, g = jax.value_and_grad(lambda p: ((B + N.forward(p, X) - Y) ** 2).mean())(p); u, st = opt.update(g, st, p); return (optax.apply_updates(p, u), st), l
    (p, st), l = jax.lax.scan(one, (p, st), jax.random.split(key, steps)); return p, l


_S = {}
def store(b):
    """Healthy data kept from before deployment (training seeds), one set per network."""
    if b not in _S: _S[b] = pickle.load(open(os.path.join(OUT, f"replay_{b}.pkl"), "rb"))
    return _S[b]


def update(nets, data, how, b, seed, S=SET):
    if how == "A": return nets
    out = []
    for j, (net, (X, Y)) in enumerate(zip(nets, data)):
        n = net.m["n"]; f = lambda x, Y: (jnp.asarray(x), jnp.asarray((Y - n["ym"]) / n["ys"], jnp.float32)); x, y = f(X, Y); key = jax.random.PRNGKey(seed % 2 ** 31 + j); z = jnp.zeros_like(y)
        if how == "D":                                    # small add-on: one hidden layer, last layer starts at zero, so it starts as "no change"
            base = jnp.asarray((net(X) - n["ym"]) / n["ys"], jnp.float32); w = S["ad_width"]; a = [(jax.random.normal(key, (x.shape[1], w)) * np.sqrt(1 / x.shape[1]), jnp.zeros(w)), (jnp.zeros((w, y.shape[1])), jnp.zeros(y.shape[1]))]
            a, _ = _train(a, base, x, y, x[:1], y[:1], S["bs"], 0, S["ad_steps"], key, S["ad_lr"], S["ad_wd"]); out.append(Net(net.m, net.p, (net.a or []) + [jax.device_get(a)])); continue
        kr = int(round(S["bs"] * S["replay"])) if how == "C" else 0; xr, yr = f(*store(b)[j]) if kr else (x[:1], y[:1])
        p, _ = _train(net.p, z, x, y, xr, yr, S["bs"] - kr, kr, S["steps"], key, S["lr"], 0.0); out.append(Net(net.m, jax.device_get(p)))
    return out


# ------------------------------------------------------------ the always-on loop
def checks(st, nets, t0, clf):
    """Scores of every check whose 10 s window starts at t0 or later. Same checks, features and classifier as Stage 3."""
    R = st.residuals(nets); a = [x for x in Q.starts(R, st.fp.W, st.dt) if st.t[x] >= t0 - 1e-9] if len(st.e) else []; F = [Q.features(R, x, st.fp) for x in a]
    X = np.array([list(f.values()) for f in F], np.float32); return (P.score(clf, X.astype(float)) if len(a) else np.array([])), np.array([(x + st.e[0] + st.fp.W) * st.dt for x in a]), R


_L = {}
def clf_of(b):
    if b not in _L: _L[b] = pickle.load(open(os.path.join(Q.OUT, f"clf_{b}.pkl"), "rb"))
    return _L[b]


def live(st, how, seed, S=SET, first=None):
    """ALL the robot knows: readings, commands and its own models. An update needs a repair request; the request is logged and the repair flag is never lowered.
    Returns the log of requests and updates, and the networks in use over time."""
    b, clf = st.b, clf_of(st.b); nets, t0, log, use = frozen(b), Q.WARM, [], [(0.0, frozen(b))]; end = st.t[-1]
    while len(log) < CHAIN:
        sc, e, _ = first if first and not log else checks(st, nets, t0, clf); k = P.ask(sc > clf["cut"])
        if k is None: break
        tr = float(e[k]); ts = tr + S["wait"]; tu = ts + S["window"] + S["gap"]; rec = dict(request=tr, update=None, repair_flag=True); log.append(rec)
        if tu + 1 > end: break
        c = time.time(); nets = st.learn(nets, ts, how, seed + 7919 * len(log), S); rec.update(update=tu, seconds=time.time() - c); use.append((tu, nets)); t0 = tu
    return log, use


def readings(ep, level):
    o, g = sim3.rollout(ep["body"], ep["seed"], ep["T"], ep["ev"], run24.strength(ep["body"])); q, tr = Q.errors(o, ep["seed"], level, D.dt_of(ep["body"])); return o, g, q


# ------------------------------------------------------------ measures (outside the robot)
def rel(r, sg, J): return float(np.sqrt(((r[:, J] / sg[J]) ** 2).mean())) if len(r) else None      # error in units of each joint's own healthy error


_H = {}
def held(b, split, N_):
    """Healthy episodes never used for training, to measure forgetting. Moderate errors."""
    k = (b, split)
    if k not in _H:
        H = []
        for i in range(N_):
            ep = episode(split, b, "healthy", i); q = readings(ep, "moderate")[2]; h = Stream(b, q, ep["seed"]); w = h.t >= Q.WARM; h.Y = h.Y[w]; h.X = h.X[w]; h.R = dict(u=h.R["u"][w]); h.I = []; H.append((h, (h.Y - h.bias)[:, :h.n], h.forward(frozen(b)[0])[:, :h.n]))
        _H[k] = H
    return _H[k]


def unaffected(b, ev):
    bad = [j for e in ev if e["c"] in faults(b) for j in (D.body(b).groups[e["joint"]] if b == "g1" else [e["joint"]])]; return [j for j in range(D.body(b).n) if j not in bad], sorted(set(bad))


def forgetting(b, nets, ev, split, N_):
    """Error of the updated forward model on held-out healthy data against the frozen one, joints the fault did not touch. Also the touched ones, for the record."""
    good, bad = unaffected(b, ev); H = held(b, split, N_); n = D.body(b).n; a, f = np.mean([((y - h.forward(nets[0])[:, :n]) ** 2).mean(0) for h, y, _ in H], 0), np.mean([((y - p) ** 2).mean(0) for _, y, p in H], 0); z = np.sqrt(a / f) - 1
    return dict(unaffected=float(z[good].mean()), affected=float(z[bad].mean()))
