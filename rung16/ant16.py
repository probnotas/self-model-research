"""Rung 16: attribution from physical fingerprints plus a step-elsewhere test (Brax MJX Ant, CPU). SIMULATION ONLY.

Sensors used by the features: joint encoders and IMU (as Rung 10's proprioceptive state, no sensor noise, as in
Rung 10) and foot contact flags. No force sensors. Full spec in RUNG16.md ("Frozen choices").

    python rung16/ant16.py tune      # tuning seeds (Rung 15's): healthy reference + frozen logistic models
    python rung16/ant16.py heldout   # new held-out seeds, with and without the step-elsewhere walk
    python rung16/ant16.py analyze   # AUROC tables, falls, figure -> results/analysis.json, figs/
SCALE=smoke for a tiny check (numbers meaningless).
"""
import json
import os
import pickle
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
FULL = os.environ.get("SCALE", "full") == "full"
RES = os.path.join(HERE, "results" if FULL else "results_smoke")
FIGS = os.path.join(HERE, "figs" if FULL else "figs_smoke")
sys.path.insert(0, os.path.join(HERE, "..", "rung10"))
import common as C10  # noqa: E402
import signals as S10  # noqa: E402

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

BODY, DT = "ant", 0.05
CONDS = ["healthy", "weak", "damp", "payload", "fric_local", "fric_global", "force_local"]
BODYC, WORLDC = ["weak", "damp"], ["fric_local", "fric_global", "force_local"]
R15_ORDER = ["healthy", "weak", "damp", "payload", "weak_slope", "fric_local", "fric_global", "force_local"]
SEED_BASE = dict(tune=1500000, heldout=1610000)         # + 1000 x Rung 15 condition index + i
N = 30 if FULL else 3
STRENGTH = json.load(open(os.path.join(HERE, "..", "rung15", "results", "strengths.json")))["chosen"]
LEGS = [[0, 1], [2, 3], [4, 5], [6, 7]]                 # actuator pairs per leg (Rung 15)
PATCH_R = 1.5                                           # corridor half-width (m) and start margin behind onset
STEP_DIST, MOVE_CAP = 2.5, 80                           # walk 2.5 m along the new heading; give up after 4 s
TC_S = (4.0, 6.0)
PRE, WIN = 20, 100                                      # line from the 1 s before onset; windows of 5 s
B0, B1 = 20, 120                                        # before window = [tc + 1 s, tc + 6 s); step test at tc + 6 s
T = int(round(TC_S[1] / DT)) + B1 + MOVE_CAP + WIN + 2  # 422 steps
TURN = np.pi / 2                                        # fixed rule: turn +90 deg (left) from the onset walking line
ACTION_NOISE = 0.05
FOOT_GEOMS = (8, 11, 14, 17)
BOOT = 10000 if FULL else 200


def seed_of(split, cond, i):
    return SEED_BASE[split] + 1000 * R15_ORDER.index(cond) + i


def spec(split, cond, i):
    seed = seed_of(split, cond, i)
    r = np.random.default_rng(seed)
    tc = int(round(r.uniform(*TC_S) / DT))
    leg = int(r.integers(0, 4))
    fang = float(r.uniform(0, 2 * np.pi))
    return dict(seed=seed, cond=cond, i=i, tc=tc, leg=leg, fang=fang)


# ------------------------------------------------------------------ env, policy, models
_E = {}


def setup():
    if _E:
        return _E
    from brax.training.acme import running_statistics
    from brax.training.agents.ppo import networks as ppo_networks
    env = C10.make_env(BODY)
    params = pickle.load(open(os.path.join(HERE, "..", "rung11", "results", BODY, "policy_params.pkl"), "rb"))
    nets = ppo_networks.make_ppo_networks(env.observation_size, env.action_size,
                                          preprocess_observations_fn=running_statistics.normalize)
    infer = ppo_networks.make_inference_fn(nets)(params, deterministic=True)
    det = pickle.load(open(os.path.join(HERE, "..", "rung11", "results", BODY, "detectors.pkl"), "rb"))
    s = env.sys
    cg = np.asarray(env.reset(jax.random.PRNGKey(0)).pipeline_state.contact.geom)
    assert [int(g) for g in cg[:, 1]] == list(FOOT_GEOMS) and (cg[:, 0] == 0).all(), cg
    parent, gb = np.asarray(s.body_parentid), np.asarray(s.geom_bodyid)
    jb, trn = np.asarray(s.jnt_bodyid), np.asarray(s.actuator_trnid)[:, 0]

    def anc(b):
        out = {b}
        while b > 0:
            b = int(parent[b]); out.add(b)
        return out
    leg_slot = []
    for g in LEGS:
        jbs = {int(jb[trn[a]]) for a in g}
        hit = [k for k, fg in enumerate(FOOT_GEOMS) if jbs & anc(int(gb[fg]))]
        assert len(hit) == 1
        leg_slot.append(hit[0])
    top = [min(int(jb[trn[a]]) for a in g) for g in LEGS]
    while any(parent[b] != 1 for b in top):
        top = [b if parent[b] == 1 else int(parent[b]) for b in top]
    left = [bool(np.asarray(s.body_pos)[b][1] > 0) for b in top]
    assert sum(left) == 2, left
    _E.update(env=env, pol=lambda o: infer(o, jax.random.PRNGKey(0))[0], det=det, leg_slot=leg_slot, left=left,
              W=float(np.asarray(s.body_mass).sum()) * 9.81)
    return _E


def mlp_np(m):
    """Rung 10 fit_mlp model -> numpy predictor in RAW units (outputs un-normalized with ym, ys; see RUNG16.md)."""
    nm = m["norm"]
    return lambda X: S10.apply_mlp(m, X) * nm["ys"] + nm["ym"]


# ------------------------------------------------------------------ rollout
def qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return jnp.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                      w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def heading_frame(ps, th):
    """The state seen by the policy and the self-models: yaw rotated by -th (base linear velocity too; MuJoCo's
    free-joint angular velocity is already in the body frame). th = 0 before the step test."""
    qz = jnp.array([jnp.cos(-th / 2), 0.0, 0.0, jnp.sin(-th / 2)])
    c, s = jnp.cos(-th), jnp.sin(-th)
    v = ps.qd[:3]
    return ps.replace(q=ps.q.at[3:7].set(qmul(qz, ps.q[3:7])),
                      qd=ps.qd.at[:3].set(jnp.array([c * v[0] - s * v[1], s * v[0] + c * v[1], v[2]])))


def make_rollout(record_q=False):
    """record_q (demo rendering only; default off leaves the frozen rollout unchanged): also return qpos after
    every physics substep, shape (T, n_frames, nq)."""
    E = setup()
    env, pol = E["env"], E["pol"]
    sys0, pipe, nfr = env.sys, env._pipeline, env._n_frames
    fz = C10.BODY[BODY]["fall_z"]
    ng = sys0.ngeom
    fg = jnp.array(FOOT_GEOMS)

    def fallen(ps):
        z, up = ps.q[2], 1 - 2 * (ps.q[4] ** 2 + ps.q[5] ** 2)
        return (z < fz) | ~jnp.isfinite(z) | ~jnp.isfinite(up) | ~jnp.all(jnp.isfinite(ps.q)) | (up < 0)

    def in_patch(xy, pc, u):
        d = xy - pc
        along = d @ u
        perp = jnp.abs(d[..., 0] * u[1] - d[..., 1] * u[0])
        return (along >= -PATCH_R) & (perp <= PATCH_R)

    def one(key, ev):
        k_reset, k_noise = jax.random.split(key)
        ps = env.reset(k_reset).pipeline_state
        c0 = dict(ps=ps, k=k_noise, pm=jnp.zeros(2), pc=jnp.zeros(2), u=jnp.array([1.0, 0.0]), th=jnp.array(0.0))

        def step(c, t):
            ps = c["ps"]
            xy = ps.q[:2]
            pm = jnp.where(t == ev["tc"] - PRE, xy, c["pm"])
            dirv = xy - pm
            u_new = dirv / jnp.maximum(jnp.linalg.norm(dirv), 1e-6)
            pc = jnp.where(t == ev["tc"], xy, c["pc"])
            u = jnp.where(t == ev["tc"], u_new, c["u"])
            th = jnp.where((t == ev["tc"] + B1) & ev["turn"], jnp.arctan2(u[1], u[0]) + TURN, c["th"])
            on = t >= ev["tc"]
            feet = ps.geom_xpos[fg, :2]                                          # (4, 2)
            feet_in = in_patch(feet, pc, u) & on
            torso_in = in_patch(xy, pc, u) & on
            local, glob = ev["fmode"] == 1, ev["fmode"] == 2
            m = ev["fric"]
            gscale = jnp.ones(ng)
            gscale = jnp.where(on & glob, m, gscale)
            gscale = gscale.at[0].set(jnp.where(on & (local | glob), m, 1.0))
            gscale = gscale.at[fg].set(jnp.where(local, jnp.where(feet_in, m, 1.0), gscale[fg]))
            sys_t = sys0.replace(
                actuator_gear=sys0.actuator_gear * jnp.where(on, ev["gear"], 1.0)[:, None],
                body_mass=sys0.body_mass * jnp.where(on, ev["mass"], 1.0),
                body_inertia=sys0.body_inertia * jnp.where(on, ev["mass"], 1.0)[:, None],
                dof_damping=sys0.dof_damping * jnp.where(on, ev["damp"], 1.0),
                geom_friction=sys0.geom_friction * gscale[:, None])
            fon = on & ((ev["force_local"] & torso_in) | False)
            xf = jnp.zeros_like(ps.xfrc_applied).at[1, :3].set(jnp.where(fon, ev["force"], 0.0))
            hf = heading_frame(ps, th)
            o = C10.get_obs(env, hf, jnp.zeros(env.action_size))
            k, kn = jax.random.split(c["k"])
            base = jnp.clip(pol(o), -1.0, 1.0)
            a = jnp.clip(base + ACTION_NOISE * jax.random.normal(kn, (env.action_size,)), -1.0, 1.0)
            ps1 = pipe.step(sys_t, ps.replace(xfrc_applied=xf), a)
            def sub(x, _):
                x2 = pipe.step(sys_t, x.replace(xfrc_applied=xf), a)
                return x2, (x2.q if record_q else None)
            ps2, qsub = jax.lax.scan(sub, ps1, (), nfr - 1)
            rec = dict(s=C10.proprio(hf), s_next=C10.proprio(heading_frame(ps2, th)), a=a, contact=ps.contact.dist < 0,
                       foot_v=(ps1.geom_xpos[fg, :2] - feet) / (DT / nfr), xy=xy, fell=fallen(ps), th=th,
                       torso_in=torso_in, feet_in=feet_in)
            if record_q:
                rec["q"] = jnp.concatenate([ps1.q[None], qsub])
            return dict(ps=ps2, k=k, pm=pm, pc=pc, u=u, th=th), rec

        c, rec = jax.lax.scan(step, c0, jnp.arange(T))
        return rec

    return jax.jit(jax.vmap(one))


def ev_arrays(specs, turn):
    E = setup()
    s = E["env"].sys
    n = len(specs)
    gear, mass, damp = np.ones((n, s.nu)), np.ones((n, s.nbody)), np.ones((n, s.nv))
    fmode, fric, force, flocal = np.zeros(n, np.int32), np.ones(n), np.zeros((n, 3)), np.zeros(n, bool)
    trn, dofadr = np.asarray(s.actuator_trnid)[:, 0], np.asarray(s.jnt_dofadr)
    for i, sp in enumerate(specs):
        c = sp["cond"]
        if c == "weak":
            gear[i, LEGS[sp["leg"]]] = STRENGTH["weak"]
        elif c == "damp":
            damp[i, [int(dofadr[trn[a]]) for a in LEGS[sp["leg"]]]] = STRENGTH["damp"]
        elif c == "payload":
            mass[i, 1] = STRENGTH["payload"]
        elif c == "fric_local":
            fmode[i], fric[i] = 1, STRENGTH["fric_local"]
        elif c == "fric_global":
            fmode[i], fric[i] = 2, STRENGTH["fric_global"]
        elif c == "force_local":
            flocal[i] = True
            force[i] = STRENGTH["force_local"] * E["W"] * np.array([np.cos(sp["fang"]), np.sin(sp["fang"]), 0.0])
    f = lambda x, dt=jnp.float32: jnp.asarray(x, dt)
    return dict(tc=f([sp["tc"] for sp in specs], jnp.int32), gear=f(gear), mass=f(mass), damp=f(damp),
                fmode=f(fmode, jnp.int32), fric=f(fric), force=f(force), force_local=jnp.asarray(flocal),
                turn=jnp.full(n, bool(turn)))


def simulate(specs, turn, batch=105, record_q=False):
    E = setup()
    key = "roll_q" if record_q else "roll"
    if key not in E:
        E[key] = make_rollout(record_q)
    ev = ev_arrays(specs, turn)
    keys = jnp.stack([jax.random.PRNGKey(sp["seed"]) for sp in specs])
    out = []
    for b in range(0, len(specs), batch):
        sl = slice(b, b + batch)
        out.append(jax.tree_util.tree_map(np.asarray, E[key](keys[sl], {k: v[sl] for k, v in ev.items()})))
    return {k: np.concatenate([o[k] for o in out]) for k in out[0]}


# ------------------------------------------------------------------ per-window statistics
def window_stats(rec, i, t0, models):
    """Raw stats over transitions t0..t0+WIN-1 of episode i. None if a fall happens in the window."""
    sl = slice(t0, t0 + WIN)
    if t0 + WIN > T or rec["fell"][i, : t0 + WIN].any():
        return None
    S, S2, A = rec["s"][i, sl], rec["s_next"][i, sl], rec["a"][i, sl]
    E = setup()
    inv, fwd = models
    bres = inv(np.concatenate([S, S2], -1)) - A                                   # (WIN, 8)
    legB = np.array([np.linalg.norm(bres[:, g], axis=-1).mean() for g in LEGS])
    acc = ((S2 - S) - fwd(np.concatenate([S, A], -1)))[:, 13:15] / DT              # base x, y velocity residual / dt
    con, fv = rec["contact"][i, sl], np.linalg.norm(rec["foot_v"][i, sl], axis=-1)  # (WIN, 4)
    phases = []
    for f in range(4):
        x = con[:, f].astype(int)
        edges = np.flatnonzero(np.diff(np.r_[0, x, 0]))
        for a, b in zip(edges[::2], edges[1::2]):
            phases.append(np.median(fv[a:b, f]))
    return dict(slip=float(np.median(phases)) if phases else np.nan, legB=legB, acc=acc,
                patch_frac=float(rec["torso_in"][i, sl].mean()))


def episode_windows(rec, specs, models):
    out = []
    for i, sp in enumerate(specs):
        tc = sp["tc"]
        tb, ts = tc + B0, tc + B1
        before = window_stats(rec, i, tb, models)
        after, t_m = None, None
        if before is not None and bool(rec["th"][i, ts] != 0):
            xy = rec["xy"][i]
            hd = np.array([np.cos(rec["th"][i, ts]), np.sin(rec["th"][i, ts])])
            prog = (xy[ts:ts + MOVE_CAP + 1] - xy[ts]) @ hd
            hit = np.flatnonzero(prog >= STEP_DIST)
            if len(hit) and not rec["fell"][i, ts: ts + hit[0] + 1].any():
                t_m = ts + int(hit[0])
                after = window_stats(rec, i, t_m, models)
        out.append(dict(before=before, after=after, t_move=None if t_m is None else (t_m - ts) * DT,
                        fell_before_step=bool(rec["fell"][i, : ts].any()),
                        fell_after_step=bool(rec["fell"][i, ts:].any()), upright_at_step=not bool(rec["fell"][i, : ts + 1].any())))
    return out


def stat_vector(w):
    return np.r_[np.log(w["slip"]), np.log(w["legB"]), w["acc"].mean(0)]


def healthy_reference(wins):
    B = [w["before"] for w in wins if w["before"] is not None and np.isfinite(w["before"]["slip"])]
    V = np.array([stat_vector(b) for b in B])
    return dict(slip0=float(np.median([b["slip"] for b in B])), legB0=np.mean([b["legB"] for b in B], 0).tolist(),
                acc_mean=np.mean(np.concatenate([b["acc"] for b in B]), 0).tolist(),
                v_mean=V.mean(0).tolist(), v_sd=(V.std(0) + 1e-9).tolist(), n=len(B))


FEATURES = ["slip", "share", "asym", "acc_persist", "acc_consist", "step"]
FEATURE_GROUPS = {"1 foot slip": ["slip"], "2 leg locality": ["share", "asym"],
                  "3 whole-body push": ["acc_persist", "acc_consist"], "4 step-elsewhere": ["step"]}


def features(win, ref, left):
    b = win["before"]
    if b is None or not np.isfinite(b["slip"]):
        return None
    r = np.log(b["legB"] / np.array(ref["legB0"]))
    acc = b["acc"] - np.array(ref["acc_mean"])
    mvec = acc.mean(0)
    L, R = np.array(left), ~np.array(left)
    f = dict(slip=float(np.log(b["slip"] / ref["slip0"])),
             share=float(np.abs(r).max() / np.abs(r).sum()),
             asym=float(abs(r[L].mean() - r[R].mean())),
             acc_persist=float(np.log(np.linalg.norm(mvec))),
             acc_consist=float(np.linalg.norm(mvec) / np.linalg.norm(acc, axis=-1).mean()))
    a = win["after"]
    if a is not None and np.isfinite(a["slip"]):
        zb = (stat_vector(b) - ref["v_mean"]) / ref["v_sd"]
        za = (stat_vector(a) - ref["v_mean"]) / ref["v_sd"]
        f["step"] = float(np.log(np.linalg.norm(za) / np.linalg.norm(zb)))
        f["step_missing"] = False
    else:
        f["step"], f["step_missing"] = 0.0, True                                 # imputed: ratio 1 ("follows")
    f["patch_frac_before"] = b["patch_frac"]
    return f


# ------------------------------------------------------------------ phases
def run_split(split, turn):
    E = setup()
    models = (mlp_np(E["det"]["inverse"]), mlp_np(E["det"]["forward"]))
    specs = [spec(split, c, i) for c in CONDS for i in range(N)]
    t0 = time.time()
    rec = simulate(specs, turn)
    wins = episode_windows(rec, specs, models)
    print(f"  {split} turn={turn}: {len(specs)} episodes, {time.time() - t0:.0f} s", flush=True)
    return specs, wins


def fit_logistic(X, y):
    from sklearn.linear_model import LogisticRegression
    mu, sd = X.mean(0), X.std(0) + 1e-9
    m = LogisticRegression().fit((X - mu) / sd, y)
    return dict(mean=mu.tolist(), scale=sd.tolist(), coef=m.coef_[0].tolist(), intercept=float(m.intercept_[0]))


def apply_logistic(m, X):
    return ((X - np.array(m["mean"])) / np.array(m["scale"])) @ np.array(m["coef"]) + m["intercept"]


def phase_tune():
    os.makedirs(RES, exist_ok=True)
    E = setup()
    specs, wins = run_split("tune", True)
    hw = [w for sp, w in zip(specs, wins) if sp["cond"] == "healthy"]
    ref = healthy_reference(hw)
    rows = []
    for sp, w in zip(specs, wins):
        f = features(w, ref, E["left"])
        rows.append(dict(cond=sp["cond"], seed=sp["seed"], **(f or {}), ok=f is not None))
    fit = [r for r in rows if r["ok"] and r["cond"] in BODYC + WORLDC]
    y = np.array([r["cond"] in BODYC for r in fit], int)
    models = dict(all=dict(features=FEATURES, **fit_logistic(np.array([[r[k] for k in FEATURES] for r in fit]), y)))
    for g, ks in FEATURE_GROUPS.items():
        models[g] = dict(features=ks, **fit_logistic(np.array([[r[k] for k in ks] for r in fit]), y))
    frozen = dict(reference=ref, models=models, n_fit=dict(body=int(y.sum()), world=int((1 - y).sum())),
                  left_legs=E["left"], leg_slot=E["leg_slot"], strengths={c: STRENGTH[c] for c in BODYC + WORLDC + ["payload"]})
    json.dump(frozen, open(os.path.join(RES, "frozen.json"), "w"), indent=1)
    json.dump(rows, open(os.path.join(RES, "tune_features.json"), "w"), indent=1)
    from collections import Counter
    print("tuning episodes usable:", dict(Counter(r["cond"] for r in rows if r["ok"])), flush=True)
    for k, m in models.items():
        print(f"  logistic {k}: coef {np.round(m['coef'], 3).tolist()} on {m['features']}", flush=True)


def phase_heldout():
    out = {}
    for turn in (True, False):
        specs, wins = run_split("heldout", turn)
        out["turn" if turn else "noturn"] = [dict(cond=sp["cond"], seed=sp["seed"], leg=sp["leg"], tc=sp["tc"], win=w)
                                             for sp, w in zip(specs, wins)]
    pickle.dump(out, open(os.path.join(RES, "heldout_windows.pkl"), "wb"))


def auroc(pos, neg):
    from scipy.stats import rankdata
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    r = rankdata(np.r_[pos, neg])
    return float((r[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def boot_ci(pos, neg, rng):
    v = [auroc(rng.choice(pos, len(pos)), rng.choice(neg, len(neg))) for _ in range(BOOT)]
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def phase_analyze():
    E = setup()
    frozen = json.load(open(os.path.join(RES, "frozen.json")))
    H = pickle.load(open(os.path.join(RES, "heldout_windows.pkl"), "rb"))
    rng = np.random.default_rng(0)
    rows = []
    for e in H["turn"]:
        f = features(e["win"], frozen["reference"], frozen["left_legs"])
        rows.append(dict(cond=e["cond"], seed=e["seed"], ok=f is not None, **(f or {})))
    ok = [r for r in rows if r["ok"]]
    score = {k: np.array([apply_logistic(m, np.array([r[f] for f in m["features"]])) for r in ok])
             for k, m in frozen["models"].items()}
    cond = np.array([r["cond"] for r in ok])

    def comp(k, A, B, ci=True):
        pa, pb = score[k][np.isin(cond, A)], score[k][np.isin(cond, B)]
        d = dict(auroc=auroc(pa, pb), n_pos=int(len(pa)), n_neg=int(len(pb)))
        if ci:
            d["ci95"] = boot_ci(pa, pb, rng)
        return d
    res = dict(overall=comp("all", BODYC, WORLDC))
    res["pairs"] = {f"{w} vs {b}": comp("all", [b], [w]) for b in BODYC for w in WORLDC}
    res["pairs_per_feature"] = {g: {f"{w} vs {b}": comp(g, [b], [w], ci=False)["auroc"] for b in BODYC for w in WORLDC}
                                for g in FEATURE_GROUPS}
    res["overall_per_feature"] = {g: comp(g, BODYC, WORLDC, ci=False)["auroc"] for g in FEATURE_GROUPS}
    res["global_friction"] = dict(all=comp("all", BODYC, ["fric_global"]),
                                  per_feature={g: comp(g, BODYC, ["fric_global"], ci=False)["auroc"] for g in FEATURE_GROUPS})
    res["payload"] = dict(vs_world={w: comp("all", ["payload"], [w], ci=False)["auroc"] for w in WORLDC},
                          vs_world_pooled=comp("all", ["payload"], WORLDC),
                          vs_body=comp("all", ["payload"], BODYC, ci=False)["auroc"],
                          vs_healthy=comp("all", ["payload"], ["healthy"], ci=False)["auroc"],
                          median_p_body=float(np.median(1 / (1 + np.exp(-score["all"][cond == "payload"])))),
                          per_feature_vs_world={g: comp(g, ["payload"], WORLDC, ci=False)["auroc"] for g in FEATURE_GROUPS})
    res["vs_healthy"] = {c: comp("all", [c], ["healthy"], ci=False)["auroc"] for c in CONDS[1:]}
    # per-condition descriptives
    per = {}
    for c in CONDS:
        rc = [r for r in rows if r["cond"] == c]
        okc = [r for r in rc if r["ok"]]
        wins = [e["win"] for e in H["turn"] if e["cond"] == c]
        per[c] = dict(n=len(rc), usable=len(okc), fell_before_step=int(sum(w["fell_before_step"] for w in wins)),
                      step_missing=int(sum(r["step_missing"] for r in okc)),
                      median_t_move_s=float(np.median([w["t_move"] for w in wins if w["t_move"] is not None])) if any(w["t_move"] is not None for w in wins) else None,
                      **{f"median_{k}": float(np.median([r[k] for r in okc])) for k in FEATURES + ["patch_frac_before"]},
                      median_step_ratio=float(np.exp(np.median([r["step"] for r in okc if not r["step_missing"]]))) if any(not r["step_missing"] for r in okc) else None)
    res["per_condition"] = per
    # falls caused by the step-elsewhere walk: same seeds with and without it, episodes upright at the step time
    fa = {}
    for c in CONDS + ["all"]:
        tw = [e["win"] for e in H["turn"] if c in (e["cond"], "all")]
        nw = [e["win"] for e in H["noturn"] if c in (e["cond"], "all")]
        m = [a["upright_at_step"] and b["upright_at_step"] for a, b in zip(tw, nw)]
        ft = [a["fell_after_step"] for a, k in zip(tw, m) if k]
        fn = [b["fell_after_step"] for b, k in zip(nw, m) if k]
        fa[c] = dict(n=int(sum(m)), fell_with_step=int(sum(ft)), fell_without=int(sum(fn)),
                     excess_pp=100 * (np.mean(ft) - np.mean(fn)) if sum(m) else None)
    res["step_falls"] = fa
    ov = res["overall"]
    decision_pairs = [f"{w} vs {b}" for w in ("fric_local", "force_local") for b in BODYC]
    res["passes"] = dict(overall=bool(ov["auroc"] >= 0.85 and ov["ci95"][0] > 0.70),
                         pairs={p: bool(res["pairs"][p]["auroc"] >= 0.80) for p in decision_pairs})
    res["decision"] = "GO" if res["passes"]["overall"] and all(res["passes"]["pairs"].values()) else "NO-GO"
    json.dump(res, open(os.path.join(RES, "analysis.json"), "w"), indent=1)
    print(f"overall body vs world AUROC {ov['auroc']:.3f} {np.round(ov['ci95'], 3).tolist()}  DECISION {res['decision']}")
    for p, v in res["pairs"].items():
        print(f"  {p:28s} {v['auroc']:.3f} {np.round(v['ci95'], 3).tolist()}  per feature "
              + " ".join(f"{g.split()[0]}:{res['pairs_per_feature'][g][p]:.2f}" for g in FEATURE_GROUPS))
    print("  global friction", round(res["global_friction"]["all"]["auroc"], 3), res["global_friction"]["per_feature"])
    print("  payload vs world", res["payload"]["vs_world"], "p(body) median", round(res["payload"]["median_p_body"], 3))
    print("  step falls", {c: (v["fell_with_step"], v["fell_without"], v["n"]) for c, v in fa.items()})
    plot(rows)


def plot(rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(FIGS, exist_ok=True)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    col = dict(healthy="#555555", weak="#c0392b", damp="#e67e22", payload="#8e44ad", fric_local="#2471a3",
               fric_global="#17a589", force_local="#5dade2")
    for j, (k, lab) in enumerate((("slip", "foot slip: log(median stance slip speed / healthy)"),
                                  ("step", "step-elsewhere: log(deviation after / before)"))):
        for ci, c in enumerate(CONDS):
            v = [r[k] for r in rows if r["ok"] and r["cond"] == c and (k != "step" or not r["step_missing"])]
            x = ci + np.random.default_rng(ci).uniform(-0.2, 0.2, len(v))
            ax[j].scatter(x, v, s=12, color=col[c], alpha=0.8)
            if v:
                ax[j].plot([ci - 0.3, ci + 0.3], [np.median(v)] * 2, color="k", lw=2)
        ax[j].set_xticks(range(len(CONDS)))
        ax[j].set_xticklabels(CONDS, rotation=30)
        ax[j].axhline(0, color="k", lw=0.5)
        if k == "step":
            ax[j].axhline(np.log(0.5), color="k", lw=0.5, ls="--")
        ax[j].set_ylabel(lab, fontsize=8)
    fig.suptitle("Rung 16 held-out episodes, Brax Ant (simulation only)")
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "slip_and_step.png"), dpi=130)


if __name__ == "__main__":
    {"tune": phase_tune, "heldout": phase_heldout, "analyze": phase_analyze}[sys.argv[1]]()
