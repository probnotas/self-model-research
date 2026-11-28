"""Learned models and the scoring pipeline shared by Phases 2 and 3 (see PREREG.md).

Models (all trained ONLY on nominal model-training episodes, before the body change of nothing):
  gain inverse  r_t from (s_t, base_t, s_{t+1})            D0, ported from experiments/brax_ant/gain.py
  inverse       a_t from (s_t, s_{t+1})                     signal B
  forward       s_{t+1} - s_t from (s_t, a_t)               signal C (the "one" self-model, selfmodels.py)
  JEPA          encoder f, EMA target, predictor g(z, a)    signal A
MLP trainer adapted from experiments/brax_ant/selfmodels.fit_mlp (3 x 512 GELU, AdamW, normalized I/O).
"""
import os
import pickle

import jax
import jax.numpy as jnp
import numpy as np
import optax
import flax.linen as nn

import common as C

EPOCHS = 30 if C.SCALE == "full" else 2
BS = 1024


class MLP(nn.Module):
    out: int
    hidden: tuple = (512, 512, 512)

    @nn.compact
    def __call__(self, x):
        for h in self.hidden:
            x = nn.gelu(nn.Dense(h)(x))
        return nn.Dense(self.out)(x)


def fit_mlp(X, Y, seed, tag):
    norm = dict(xm=X.mean(0), xs=X.std(0) + 1e-6, ym=Y.mean(0), ys=Y.std(0) + 1e-6)
    Xn, Yn = ((X - norm["xm"]) / norm["xs"]).astype(np.float32), ((Y - norm["ym"]) / norm["ys"]).astype(np.float32)
    model = MLP(Y.shape[1])
    params = model.init(jax.random.PRNGKey(seed), jnp.zeros((1, X.shape[1])))
    opt = optax.adamw(optax.cosine_decay_schedule(1e-3, EPOCHS * max(1, len(Xn) // BS)), weight_decay=1e-4)
    st = opt.init(params)

    @jax.jit
    def upd(p, st, x, y):
        loss, g = jax.value_and_grad(lambda p: ((model.apply(p, x) - y) ** 2).mean())(p)
        u, st = opt.update(g, st, p)
        return optax.apply_updates(p, u), st, loss
    rng = np.random.default_rng(seed)
    for ep in range(EPOCHS):
        perm, tot, nb = rng.permutation(len(Xn)), 0.0, 0
        for i in range(0, len(perm) - BS + 1, BS):
            b = perm[i:i + BS]; params, st, l = upd(params, st, Xn[b], Yn[b]); tot += float(l); nb += 1
        if ep in (0, EPOCHS - 1):
            print(f"    {tag} seed {seed} epoch {ep + 1}/{EPOCHS} loss {tot / max(nb, 1):.4f}", flush=True)
    return dict(params=params, norm=norm, out=Y.shape[1], hidden=(512, 512, 512))


def apply_mlp(m, X):
    model = MLP(m["out"], m["hidden"])
    f = jax.jit(lambda x: model.apply(m["params"], x))
    Xf = ((X.reshape(-1, X.shape[-1]) - m["norm"]["xm"]) / m["norm"]["xs"]).astype(np.float32)
    P = np.concatenate([np.asarray(f(Xf[i:i + 65536])) for i in range(0, len(Xf), 65536)])
    return P.reshape(X.shape[:-1] + (m["out"],))


# ---------------------------------------------------------------- JEPA (signal A)
class Enc(nn.Module):
    @nn.compact
    def __call__(self, x):
        return nn.Dense(64)(nn.gelu(nn.Dense(256)(nn.gelu(nn.Dense(256)(x)))))


class Pred(nn.Module):
    @nn.compact
    def __call__(self, z, a):
        return nn.Dense(64)(nn.gelu(nn.Dense(256)(nn.gelu(nn.Dense(256)(jnp.concatenate([z, a], -1))))))


def fit_jepa(S, A, S2, seed):
    norm = dict(sm=S.mean(0), ss=S.std(0) + 1e-6, am=A.mean(0), as_=A.std(0) + 1e-6)
    ns = lambda x: ((x - norm["sm"]) / norm["ss"]).astype(np.float32)
    Sn, S2n, An = ns(S), ns(S2), ((A - norm["am"]) / norm["as_"]).astype(np.float32)
    enc, pred = Enc(), Pred()
    k1, k2 = jax.random.split(jax.random.PRNGKey(seed))
    pe = enc.init(k1, jnp.zeros((1, S.shape[1]))); pp = pred.init(k2, jnp.zeros((1, 64)), jnp.zeros((1, A.shape[1])))
    params, target = dict(e=pe, p=pp), pe
    opt = optax.adamw(1e-3, weight_decay=1e-4); st = opt.init(params)

    def loss_fn(p, tgt, s, a, s2):
        z = enc.apply(p["e"], s)
        zt = jax.lax.stop_gradient(enc.apply(tgt, s2))
        pred_l = ((pred.apply(p["p"], z, a) - zt) ** 2).sum(-1).mean()
        std = jnp.sqrt(z.var(0) + 1e-4)
        var_l = jnp.mean(jax.nn.relu(1.0 - std))
        zc = z - z.mean(0); cov = (zc.T @ zc) / (z.shape[0] - 1)
        cov_l = (jnp.sum(cov ** 2) - jnp.sum(jnp.diag(cov) ** 2)) / z.shape[1]
        return pred_l + 1.0 * var_l + 0.04 * cov_l

    @jax.jit
    def upd(p, tgt, st, s, a, s2):
        l, g = jax.value_and_grad(loss_fn)(p, tgt, s, a, s2)
        u, st = opt.update(g, st, p)
        p = optax.apply_updates(p, u)
        tgt = jax.tree_util.tree_map(lambda t, o: 0.99 * t + 0.01 * o, tgt, p["e"])
        return p, tgt, st, l
    rng = np.random.default_rng(seed)
    for ep in range(EPOCHS):
        perm, tot, nb = rng.permutation(len(Sn)), 0.0, 0
        for i in range(0, len(perm) - BS + 1, BS):
            b = perm[i:i + BS]
            params, target, st, l = upd(params, target, st, Sn[b], An[b], S2n[b]); tot += float(l); nb += 1
        if ep in (0, EPOCHS - 1):
            print(f"    jepa seed {seed} epoch {ep + 1}/{EPOCHS} loss {tot / max(nb, 1):.4f}", flush=True)
    return dict(params=params, target=target, norm=norm)


def jepa_error(m, S, A, S2):
    ns = lambda x: ((x - m["norm"]["sm"]) / m["norm"]["ss"]).astype(np.float32)
    An = ((A - m["norm"]["am"]) / m["norm"]["as_"]).astype(np.float32)
    enc, pred = Enc(), Pred()
    f = jax.jit(lambda s, a, s2: jnp.linalg.norm(pred.apply(m["params"]["p"], enc.apply(m["params"]["e"], s), a)
                                                 - enc.apply(m["target"], s2), axis=-1))
    sh = S.shape[:-1]
    S, A, S2 = ns(S).reshape(-1, S.shape[-1]), An.reshape(-1, A.shape[-1]), ns(S2).reshape(-1, S2.shape[-1])
    return np.concatenate([np.asarray(f(S[i:i + 65536], A[i:i + 65536], S2[i:i + 65536]))
                           for i in range(0, len(S), 65536)]).reshape(sh)


# ---------------------------------------------------------------- training data and caching
def transitions(body, data, sp):
    """(s_t, base_t, a_t, s_{t+1}) from nominal training episodes, only while upright."""
    s, b, a = data["s"], data["base"], data["a"]
    keep = []
    for i in range(len(sp)):
        end = data["fell_step"][i] if data["fell_step"][i] >= 0 else s.shape[1]
        keep.append(np.arange(0, max(end - 1, 0)))
    pick = lambda X, off: np.concatenate([X[i, k + off] for i, k in enumerate(keep)])
    return pick(s, 0), pick(b, 0), pick(a, 0), pick(s, 1)


def get_model(body, kind, seed):
    path = os.path.join(C.out_dir(body), f"model_{kind}_s{seed}.pkl")
    if os.path.exists(path):
        return pickle.load(open(path, "rb"))
    d, sp = C.load(body, "train")
    S, Bm, A, S2 = transitions(body, d, sp)
    if kind == "gain":
        m = fit_mlp(np.concatenate([S, Bm, S2], 1), A - Bm, seed, "gain-inverse")
    elif kind == "inverse":
        m = fit_mlp(np.concatenate([S, S2], 1), A, seed, "inverse")
    elif kind == "forward":
        m = fit_mlp(np.concatenate([S, A], 1), S2 - S, seed, "forward")
        m["state_std"] = S.std(0) + 1e-6
    elif kind == "jepa":
        m = fit_jepa(S, A, S2, seed)
    pickle.dump(m, open(path, "wb"))
    return m


# ---------------------------------------------------------------- per-step signals on recorded episodes
def raw_signals(body, data, seed):
    """Per-step signals, shape (n, T-1): A, B, C, motion; D0 numerator/denominator per actuator group."""
    s, b, a = data["s"], data["base"], data["a"]
    S, S2, Bm, Ac = s[:, :-1], s[:, 1:], b[:, :-1], a[:, :-1]
    out = {}
    mf = get_model(body, "forward", seed)
    out["C"] = np.linalg.norm((apply_mlp(mf, np.concatenate([S, Ac], -1)) - (S2 - S)) / mf["state_std"], axis=-1)
    mi = get_model(body, "inverse", seed)
    out["B"] = np.linalg.norm(apply_mlp(mi, np.concatenate([S, S2], -1)) - Ac, axis=-1)
    out["A"] = jepa_error(get_model(body, "jepa", seed), S, Ac, S2)
    out["motion"] = np.linalg.norm(S2 - S, axis=-1)
    mg = get_model(body, "gain", seed)
    r = Ac - Bm
    rh = apply_mlp(mg, np.concatenate([S, Bm, S2], -1))
    groups = actuator_groups(body)
    out["D0_num"] = np.stack([(rh[..., g] * r[..., g]).sum(-1) for g in groups], -1)
    out["D0_den"] = np.stack([(r[..., g] ** 2).sum(-1) for g in groups], -1)
    return out


def actuator_groups(body):
    """Ant: one group per leg, i.e. the actuators whose joint lies in each subtree under the torso
    (the rule of experiments/brax_ant/common.leg_map). Humanoid: one group per actuator."""
    env = C.make_env(body)
    if body == "humanoid":
        return [[i] for i in range(env.sys.nu)]
    parent = np.asarray(env.sys.body_parentid)
    jb, trn = np.asarray(env.sys.jnt_bodyid), np.asarray(env.sys.actuator_trnid)[:, 0]

    def subtree(b):
        out, stack = [], [b]
        while stack:
            x = stack.pop(); out.append(x)
            stack += [c for c in range(len(parent)) if parent[c] == x and c != x]
        return set(out)
    groups = []
    for top in [b for b in range(len(parent)) if parent[b] == 1]:
        bodies = subtree(top)
        groups.append(sorted(i for i in range(len(trn)) if jb[trn[i]] in bodies))
    return sorted(groups, key=min)


# ---------------------------------------------------------------- windows, z, sustained statistic
def windowed(x, w):
    """Mean over a trailing window of w steps, along the last time axis; NaN before the first full window."""
    c = np.cumsum(np.concatenate([np.zeros(x.shape[:-1] + (1,)), x], -1), -1)
    out = np.full(x.shape, np.nan)
    out[..., w - 1:] = (c[..., w:] - c[..., :-w]) / w
    return out


def log_window(sig, body):
    """{name: log windowed value, (n, T-1)}; D0 per group -> (n, groups, T-1)."""
    w = C.steps(body, C.WIN_S)
    L = {k: np.log(np.maximum(windowed(sig[k], w), 1e-9)) for k in ("A", "B", "C", "motion")}
    num = windowed(np.moveaxis(sig["D0_num"], -1, 1), w); den = windowed(np.moveaxis(sig["D0_den"], -1, 1), w)
    L["D0"] = np.log(np.clip(num / np.maximum(den, 1e-12), 1e-3, None))
    gnum = windowed(sig["D0_num"].sum(-1), w); gden = windowed(sig["D0_den"].sum(-1), w)
    L["D0_global"] = np.log(np.clip(gnum / np.maximum(gden, 1e-12), 1e-3, None))
    return L


def calibrate(Lcal):
    """Mean and SD of every window value in the calibration episodes (D0 per group)."""
    st = {}
    for k, v in Lcal.items():
        if k == "D0":
            st[k] = (np.nanmean(v, axis=(0, 2)), np.nanstd(v, axis=(0, 2)) + 1e-9)
        else:
            st[k] = (np.nanmean(v), np.nanstd(v) + 1e-9)
    return st


def abs_z(L, st, name):
    if name == "D0":
        m, s = st["D0"]
        return np.nanmax(np.abs((L["D0"] - m[None, :, None]) / s[None, :, None]), axis=1)
    if name == "AB":
        return 0.5 * (abs_z(L, st, "A") + abs_z(L, st, "B"))
    m, s = st[name]
    return np.abs((L[name] - m) / s)


def sustained(az, body):
    """S_t = min |z| over the last PERSIST_S seconds."""
    p = C.steps(body, C.PERSIST_S)
    out = np.full(az.shape, np.nan)
    from numpy.lib.stride_tricks import sliding_window_view
    v = sliding_window_view(np.nan_to_num(az, nan=0.0), p, axis=-1).min(-1)
    out[..., p - 1:] = v
    return out


def episode_scores(Ssus, sp, body):
    """E = max S_t over [t_c + PERSIST, t_c + EVAL_END]; the per-step series is kept for time to detect."""
    a, e = C.steps(body, C.PERSIST_S), C.steps(body, C.EVAL_END_S)
    return np.array([np.nanmax(Ssus[i, s["tc"] + a:min(s["tc"] + e, Ssus.shape[1])]) for i, s in enumerate(sp)])


def time_to_detect(Ssus, sp, body, thr):
    e = C.steps(body, C.EVAL_END_S)
    out = []
    for i, s in enumerate(sp):
        seg = Ssus[i, s["tc"]:min(s["tc"] + e, Ssus.shape[1])]
        hit = np.where(seg >= thr)[0]
        out.append(int(hit[0]) if len(hit) else None)
    return out


def late_signed_z(L, sp, body, cal_L, cal_sp, name):
    """z of the log mean signal over [t_c + 3 s, t_c + 8 s], against the same statistic on calibration episodes."""
    key = "D0_global" if name == "D0" else name
    a, b = C.steps(body, C.LATE_S[0]), C.steps(body, C.LATE_S[1])

    def stat(Lx, spx):
        raw = np.exp(Lx[key])          # back to window means; the late statistic is the mean over [a, b) of the per-step value
        return np.array([np.log(np.nanmean(raw[i, s["tc"] + a:min(s["tc"] + b, raw.shape[1])])) for i, s in enumerate(spx)])
    c = stat(cal_L, cal_sp)
    return (stat(L, sp) - np.nanmean(c)) / (np.nanstd(c) + 1e-9)


# ---------------------------------------------------------------- statistics
def auroc(pos, neg):
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    return float((pos[:, None] > neg[None]).mean() + 0.5 * (pos[:, None] == neg[None]).mean())


def boot_idx(groups, B=10000, seed=0):
    """Stratified resampling indices: within each condition's episode index list."""
    rng = np.random.default_rng(seed)
    return [{g: rng.choice(ix, len(ix)) for g, ix in groups.items()} for _ in range(B)]
