"""Rung 13, step 1: physics go/no-go for active self-checks (Brax MJX, Ant + humanoid). SIMULATION ONLY.

QUESTION. If a robot adds a small known probe signal on top of its normal actions, does the joint response
separate body faults from world events, using physics alone (no learned model)? If this oracle cannot,
a learned version cannot either, and we stop.

SETUP (fixed before any run; also in RUNG13.md, Section "Pre-registration")
- Bodies and policies: Brax MJX Ant and humanoid with the Rung 11 walking policies reused by Rung 12
  (rung11/results/<body>/policy_params.pkl), unchanged. Rung 10 rollout conventions: action noise 0.05,
  Brax action scaling, fall rule (torso below 0.25 m Ant / 0.8 m humanoid, non-finite state, Ant flipped).
  Control dt: Ant 0.05 s, humanoid 0.015 s.
- Episode: walk from Brax reset; onset t_c ~ U(4, 6) s; the condition is applied from t_c to the end.
- Body faults (Rung 11b calibrated sizes, rung11/11b/PREREG_11b.md Section 13):
    Ant: payload (torso mass and inertia) x8, weak motor = gear x0 on one actuator (11b's chosen "dead motor"),
         damping x64 on the joint of one actuator.
    humanoid: payload x1.25, weak motor gear x0.85, stiffness (and damping, Rung 10's joint change) x4.
  The faulted actuator is drawn uniformly from the PROBED actuators (Ant: all 8; humanoid: the 14 leg and arm
  actuators, abdomen excluded because it is not probed). Humanoid stiffness also excludes hip_z (actuators
  4 and 8): Rung 12 Phase 0 showed stiffness there is an explicit-damping integrator blow-up, not physics.
- World events: impulse push (Rung 10's push: horizontal torso force for 0.2 s, random direction), sustained
  horizontal torso force (random direction, held from t_c to the end of the episode, so through every probe
  window), ground friction drop (all geom friction coefficients x m from t_c on; MJX takes the max of the two
  geoms' friction, so scaling only the floor would do nothing).
- Matched strength (phase "tune", tuning seeds only, before any probe run): extra torso displacement =
  max over the 1 s after onset of |torso position (event fork) - torso position (no-event fork)|, the forks
  taken from the same snapshot at t_c with the same noise. Per condition, the median over 20 tuning episodes.
  Target = median of the three body faults' medians (body-fault sizes are fixed by 11b). Each world event's
  strength is searched (coarse log grid, then up to 4 geometric bisections) for a median within +-25% of the
  target, among strengths where >= 80% of tuning episodes stay upright from t_c to t_c + 7 s. If no working
  strength reaches the band, the largest working strength is used (or the smallest, if even that overshoots)
  and this is recorded.
- Probe: sinusoid added to the policy's action (before the [-1, 1] clip), one joint group at a time.
  Groups: Ant, each leg's hip and knee (4 groups); humanoid, each leg's hip_x, hip_z, hip_y and knee and each
  arm's shoulder1, shoulder2 and elbow (4 groups). Ant 2 Hz, humanoid 4 Hz, 1 s, amplitude 0.1 = 5% of the
  action range [-1, 1]. Probes at t_c + 0.5 s, + 2 s, + 5 s.
- Pairing: at each probe time the sim is snapshotted and forked: one no-probe fork and one fork per group with
  the probe, all with the same noise key and the same condition. Each fork runs 2 s (1 s probe + 1 s
  follow-up for fall counting). Probe response = joint position difference (probe fork - no-probe fork).
- Features (per group): lock-in over the 1 s probe window, least squares of each joint's difference on
  [sin(w t), cos(w t), 1, t]; complex response H_j = (a_j + i b_j) / amplitude, H = vector over the group's
  joints. Reference (30 separate healthy seeds, all 3 probe times pooled): gain_ref = geometric mean of |H|,
  direction u = normalized mean of H / |H|. Gain ratio = |H| / gain_ref; phase difference = angle(<u, H>).
  A probe is valid only if the main run is upright at the probe start and neither fork falls in the 1 s probe.

PRE-REGISTERED SCORE (fixed now): per episode, per probe time, max over valid groups of
|log(gain ratio)| + |phase difference (rad)|; averaged over the 2 s and 5 s probes (whichever are valid;
episodes with neither are excluded from AUROC and counted).

DECISION (fixed now): Go if, on EACH body, body (3 faults pooled, 90) vs world (3 events pooled, 90) AUROC
>= 0.80 with bootstrap 95% CI lower bound > 0.60 (10,000 stratified resamples), AND probe-caused falls
(fall rate within the 2 s fork, probe forks minus no-probe forks, pooled over all conditions, probe times and
groups) <= 5 percentage points. Partial: passes on Ant only (humanoid probe needs redesigning). No-go: fails
on both. Also reported: AUROC per event pair, the 0.5 s probe alone, probe-induced torso displacement.

SEEDS (fresh; disjoint from Rungs 10 to 12 and Phase 0 blocks): tuning 13000000+, reference 13100000+,
held-out 13200000+ (7 conditions x 30, in CONDS order); Ant adds 500000.

    python rung13/probe13.py tune      # matched strengths -> results/tune.json
    python rung13/probe13.py run       # reference + held-out probes -> results/<body>/probes.npz
    python rung13/probe13.py analyze   # scores, AUROC, falls, figure -> results/analysis.json, figs/
SCALE=smoke for a tiny check (numbers meaningless). BODIES=ant,humanoid.
"""
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SCALE = os.environ.get("SCALE", "full")
FULL = SCALE == "full"
OUT = os.environ.get("OUT13", os.path.join(HERE, "results" if FULL else "results_smoke"))
FIGS = os.path.join(HERE, "figs" if FULL else "figs_smoke")
os.environ["OUT"] = OUT
sys.path.insert(0, os.path.join(HERE, "..", "rung10"))
import common as C10  # noqa: E402

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

BODY = C10.BODY
BODIES = tuple(os.environ.get("BODIES", "ant,humanoid").split(","))
steps, make_env, to_ctrl, get_obs = C10.steps, C10.make_env, C10.to_ctrl, C10.get_obs
NOISE = C10.ACTION_NOISE

# ------------------------------------------------------------------ design constants (see header)
TC_S = (4.0, 6.0)
PROBE_T_S = (0.5, 2.0, 5.0)
PROBE_LEN_S, FOLLOW_S = 1.0, 1.0
FREQ = dict(ant=2.0, humanoid=4.0)
AMP = 0.1                                       # 5% of the action range [-1, 1]
MATCH_WIN_S, MATCH_TOL, UPRIGHT_BAR = 1.0, 0.25, 0.80
SPAN_S = 7.0                                    # fall check for tuning: t_c to t_c + 7 s (covers every fork)
PUSH_S = 0.2
FAULT = dict(ant=dict(payload=8.0, weak=0.0, joint=64.0), humanoid=dict(payload=1.25, weak=0.85, joint=4.0))
JOINT_KIND = dict(ant="damp", humanoid="stiff")  # Ant joints have zero stiffness; its joint change is damping
GROUPS = dict(ant=None,                          # filled from rung10 signals.actuator_groups (one per leg)
              humanoid=[[3, 4, 5, 6], [7, 8, 9, 10], [11, 12, 13], [14, 15, 16]])
GROUP_NAMES = dict(ant=["leg A", "leg B", "leg C", "leg D"], humanoid=["right leg", "left leg", "right arm", "left arm"])
HIPZ = (4, 8)
CONDS = ("healthy", "payload", "weak", "joint", "push", "force", "friction")
BODYF, WORLD = ("payload", "weak", "joint"), ("push", "force", "friction")
N_TUNE, N_REF, N_TEST = (20, 30, 30) if FULL else (3, 3, 3)
SEED = dict(tune=13000000, ref=13100000, test=13200000)
OFFSET = dict(humanoid=0, ant=500000)
# strength grids (coarse): push and force in body weights; friction as the multiplier
GRID = dict(push=[0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 1.0, 2.0],
            force=[0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.04, 0.07, 0.1, 0.2, 0.4],
            friction=[0.9, 0.8, 0.7, 0.5, 0.35, 0.2, 0.1, 0.05, 0.02, 0.01, 0.005])
if not FULL:
    GRID = {k: v[::3] for k, v in GRID.items()}
N_BISECT = 4 if FULL else 1
BOOT = 10000 if FULL else 200


def bdir(body):
    d = os.path.join(OUT, body)
    os.makedirs(d, exist_ok=True)
    return d


def groups(body):
    if GROUPS[body] is None:
        import signals as SIG
        GROUPS[body] = [list(map(int, g)) for g in SIG.actuator_groups(body)]
    return GROUPS[body]


def load_policy(env, body):
    import pickle
    from brax.training.acme import running_statistics
    from brax.training.agents.ppo import networks as ppo_networks
    path = os.path.join(HERE, "..", "rung11", "results", body, "policy_params.pkl")
    params = pickle.load(open(path, "rb"))
    nets = ppo_networks.make_ppo_networks(env.observation_size, env.action_size,
                                          preprocess_observations_fn=running_statistics.normalize)
    infer = ppo_networks.make_inference_fn(nets)(params, deterministic=True)
    return lambda obs: infer(obs, jax.random.PRNGKey(0))[0]


# ------------------------------------------------------------------ episode specs and condition arrays
def spec(body, split, i, cond, env):
    seed = SEED[split] + OFFSET[body] + i
    r = np.random.default_rng(seed)
    tc = steps(body, r.uniform(*TC_S))
    ang = r.uniform(0, 2 * np.pi)
    probed = sorted(a for g in groups(body) for a in g)
    act_w = int(probed[r.integers(len(probed))])
    jok = [a for a in probed if not (body == "humanoid" and a in HIPZ)]
    act_j = int(jok[r.integers(len(jok))])
    return dict(seed=int(seed), cond=cond, tc=int(tc), dir=[float(np.cos(ang)), float(np.sin(ang))],
                actuator=act_w if cond == "weak" else (act_j if cond == "joint" else -1))


def cond_arrays(body, env, sp, strength):
    """Per-episode arrays. strength: dict cond -> value for the world events."""
    s = env.sys
    n = len(sp)
    gear, mass = np.ones((n, s.nu), np.float32), np.ones((n, s.nbody), np.float32)
    damp, stiff = np.ones((n, s.nv), np.float32), np.ones((n, s.njnt), np.float32)
    fric, force = np.ones(n, np.float32), np.zeros((n, 3), np.float32)
    fend = np.zeros(n, np.int32)
    trn, dofadr = np.asarray(s.actuator_trnid)[:, 0], np.asarray(s.jnt_dofadr)
    W = float(np.asarray(s.body_mass).sum()) * 9.81
    big = 10 ** 8
    for i, e in enumerate(sp):
        c = e["cond"]
        if c == "payload":
            mass[i, BODY[body]["torso"]] = FAULT[body]["payload"]
        elif c == "weak":
            gear[i, e["actuator"]] = FAULT[body]["weak"]
        elif c == "joint":
            j = int(trn[e["actuator"]])
            damp[i, dofadr[j]] = FAULT[body]["joint"]
            if JOINT_KIND[body] == "stiff":
                stiff[i, j] = FAULT[body]["joint"]
        elif c == "push":
            force[i, :2] = np.array(e["dir"]) * strength["push"] * W
            fend[i] = e["tc"] + steps(body, PUSH_S)
        elif c == "force":
            force[i, :2] = np.array(e["dir"]) * strength["force"] * W
            fend[i] = big
        elif c == "friction":
            fric[i] = strength["friction"]
    f = jnp.asarray
    return dict(gear=f(gear), mass=f(mass), damp=f(damp), stiff=f(stiff), fric=f(fric), force=f(force),
                fend=f(fend), tc=f(np.array([e["tc"] for e in sp], np.int32)))


# ------------------------------------------------------------------ simulation
def make_sim(body, env, pol):
    sys0, pipe, nfr = env.sys, env._pipeline, env._n_frames
    torso, fz, flip = BODY[body]["torso"], BODY[body]["fall_z"], BODY[body]["flip"]
    na = env.action_size
    dt = BODY[body]["dt"]
    w = 2 * np.pi * FREQ[body]
    NP, NF = steps(body, PROBE_LEN_S), steps(body, PROBE_LEN_S + FOLLOW_S)
    T_MAIN = steps(body, TC_S[1] + PROBE_T_S[-1]) + 2

    def fallen(ps):
        z, up = ps.q[2], 1 - 2 * (ps.q[4] ** 2 + ps.q[5] ** 2)
        f = (z < fz) | ~jnp.isfinite(z) | ~jnp.isfinite(up) | ~jnp.all(jnp.isfinite(ps.q)) | ~jnp.all(jnp.isfinite(ps.qd))
        return (f | (up < 0)) if flip else f

    def ctrl_step(ps, a_prev, kn, t, ev, probe):
        on = t >= ev["tc"]
        sys_t = sys0.replace(
            actuator_gear=sys0.actuator_gear * jnp.where(on, ev["gear"], 1.0)[:, None],
            body_mass=sys0.body_mass * jnp.where(on, ev["mass"], 1.0),
            body_inertia=sys0.body_inertia * jnp.where(on, ev["mass"], 1.0)[:, None],
            dof_damping=sys0.dof_damping * jnp.where(on, ev["damp"], 1.0),
            jnt_stiffness=sys0.jnt_stiffness * jnp.where(on, ev["stiff"], 1.0),
            geom_friction=sys0.geom_friction * jnp.where(on, ev["fric"], 1.0))
        o = get_obs(env, ps, to_ctrl(env, body, a_prev))
        base = jnp.clip(pol(o), -1.0, 1.0)
        raw = base + NOISE * jax.random.normal(kn, (na,)) + probe
        a = jnp.clip(raw, -1.0, 1.0)
        fon = on & (t < ev["fend"])
        xf = jnp.zeros_like(ps.xfrc_applied).at[torso, :3].set(jnp.where(fon, ev["force"], 0.0))
        ps2 = jax.lax.scan(lambda x, _: (pipe.step(sys_t, x.replace(xfrc_applied=xf), to_ctrl(env, body, a)), None),
                           ps, (), nfr)[0]
        return ps2, a, jnp.abs(raw - a) > 1e-7

    def main(key, ev, snap_t):
        """Walk T_MAIN steps; snapshot (state at the start of step snap_t[i], previous action)."""
        k_reset, k_noise = jax.random.split(key)
        ps = env.reset(k_reset).pipeline_state
        a0 = jnp.zeros(na)
        snaps = jax.tree_util.tree_map(lambda x: jnp.stack([x] * len(PROBE_T_S + (0,))), ps)
        sa = jnp.zeros((len(PROBE_T_S) + 1, na))

        def step(c, t):
            ps, a_prev, k, snaps, sa, dead = c
            hit = snap_t == t
            snaps = jax.tree_util.tree_map(
                lambda S, x: jnp.where(hit.reshape((-1,) + (1,) * x.ndim), x[None], S), snaps, ps)
            sa = jnp.where(hit[:, None], a_prev[None], sa)
            k, kn = jax.random.split(k)
            ps2, a, _ = ctrl_step(ps, a_prev, kn, t, ev, jnp.zeros(na))
            dead = dead | fallen(ps)
            return (ps2, a, k, snaps, sa, dead), dead

        c, dead = jax.lax.scan(step, (ps, a0, k_noise, snaps, sa, jnp.array(False)), jnp.arange(T_MAIN))
        return c[3], c[4], dead

    def fork(ps, a_prev, t0, key, ev, gmask, nsteps):
        def step(c, k):
            ps, a_prev, kk = c
            kk, kn = jax.random.split(kk)
            pr = AMP * gmask * jnp.sin(w * k * dt) * (k < NP)
            ps2, a, clipped = ctrl_step(ps, a_prev, kn, t0 + k, ev, pr)
            return (ps2, a, kk), (ps2.q, fallen(ps2), jnp.any(clipped & (gmask > 0)) & (k < NP))
        return jax.lax.scan(step, (ps, a_prev, key), jnp.arange(nsteps))[1]

    main_j = jax.jit(jax.vmap(main))
    fork_j = {n: jax.jit(jax.vmap(lambda ps, a, t0, k, ev, g, n=n: fork(ps, a, t0, k, ev, g, n))) for n in (NF, steps(body, SPAN_S))}
    return dict(main=main_j, fork=fork_j, NP=NP, NF=NF, T_MAIN=T_MAIN)


def batched(fn, args, batch=256):
    n = jax.tree_util.tree_leaves(args)[0].shape[0]
    outs = []
    for b in range(0, n, batch):
        sl = slice(b, min(b + batch, n))
        outs.append(jax.tree_util.tree_map(np.asarray, fn(*jax.tree_util.tree_map(lambda x: x[sl], args))))
    return jax.tree_util.tree_map(lambda *xs: np.concatenate(xs), *outs)


def take(tree, idx):
    return jax.tree_util.tree_map(lambda x: jnp.asarray(np.asarray(x)[idx]), tree)


def run_main(body, sim, env, sp, strength):
    ev = cond_arrays(body, env, sp, strength)
    keys = jnp.stack([jax.random.PRNGKey(e["seed"]) for e in sp])
    snap_t = jnp.asarray(np.array([[e["tc"] + steps(body, p) for p in PROBE_T_S] + [e["tc"]] for e in sp], np.int32))
    out = []
    for b in range(0, len(sp), 128):
        sl = slice(b, b + 128)
        r = sim["main"](keys[sl], {k: v[sl] for k, v in ev.items()}, snap_t[sl])
        out.append(jax.tree_util.tree_map(np.asarray, r))
    snaps, sa, dead = jax.tree_util.tree_map(lambda *xs: np.concatenate(xs), *out)
    return ev, snaps, sa, dead, np.asarray(snap_t)


# ------------------------------------------------------------------ phase: tune (matched strengths)
def displacement_and_falls(body, sim, env, sp, ev_on, snaps, sa, snap_t):
    """Fork at t_c (snapshot slot 3): condition on vs nothing, same noise, SPAN_S long."""
    n = len(sp)
    ev_off = dict(ev_on)
    s = env.sys
    ev_off.update(gear=jnp.ones((n, s.nu)), mass=jnp.ones((n, s.nbody)), damp=jnp.ones((n, s.nv)),
                  stiff=jnp.ones((n, s.njnt)), fric=jnp.ones(n), force=jnp.zeros((n, 3)))
    ps0 = jax.tree_util.tree_map(lambda x: jnp.asarray(x[:, 3]), snaps)
    a0, t0 = jnp.asarray(sa[:, 3]), jnp.asarray(snap_t[:, 3])
    keys = jnp.stack([jax.random.fold_in(jax.random.PRNGKey(e["seed"]), 7) for e in sp])
    g0 = jnp.zeros((n, env.action_size))
    NS = steps(body, SPAN_S)
    cat = lambda a, b: jax.tree_util.tree_map(lambda x, y: jnp.concatenate([x, y]), a, b)
    q, fell, _ = batched(sim["fork"][NS], (cat(ps0, ps0), jnp.concatenate([a0, a0]), jnp.concatenate([t0, t0]),
                                            jnp.concatenate([keys, keys]), cat(ev_on, ev_off), jnp.concatenate([g0, g0])))
    qe, qn = q[:n], q[n:]
    m = steps(body, MATCH_WIN_S)
    d = np.linalg.norm(qe[:, :m, :3] - qn[:, :m, :3], axis=-1)
    disp = np.nanmax(np.where(np.isfinite(d), d, np.inf), axis=1)
    return disp, fell[:n].any(1), fell[n:].any(1)


def tune():
    res = dict(scale=SCALE, rule="see probe13.py header, 'Matched strength'", n_tune=N_TUNE, bodies={})
    for body in BODIES:
        t0 = time.time()
        env = make_env(body)
        pol = load_policy(env, body)
        sim = make_sim(body, env, pol)
        rows = {}

        def evaluate(cond, strength_val):
            sp = [spec(body, "tune", i, cond, env) for i in range(N_TUNE)]
            st = dict(push=0.0, force=0.0, friction=1.0)
            if cond in WORLD:
                st[cond] = strength_val
            ev, snaps, sa, dead, snap_t = run_main(body, sim, env, sp, st)
            up_at_tc = np.array([not dead[i, : sp[i]["tc"]].any() for i in range(len(sp))])
            disp, fe, fn = displacement_and_falls(body, sim, env, sp, ev, snaps, sa, snap_t)
            k = up_at_tc
            r = dict(strength=strength_val, n=int(k.sum()), median_disp=float(np.median(disp[k])),
                     disp_q25_q75=[float(np.percentile(disp[k], 25)), float(np.percentile(disp[k], 75))],
                     upright=float(1 - fe[k].mean()), nofork_fell=int(fn[k].sum()))
            print(f"  {body} {cond:9s} s={strength_val!s:8s} median disp {r['median_disp']:.4f} m  "
                  f"upright {r['upright']:.2f} (n={r['n']})", flush=True)
            return r

        for c in BODYF:
            rows[c] = evaluate(c, FAULT[body][c])
        target = float(np.median([rows[c]["median_disp"] for c in BODYF]))
        lo, hi = (1 - MATCH_TOL) * target, (1 + MATCH_TOL) * target
        print(f"  {body} target {target:.4f} m, band [{lo:.4f}, {hi:.4f}]", flush=True)
        chosen = {}
        for c in WORLD:
            tried = [evaluate(c, s) for s in GRID[c]]
            # order by effect strength (friction: smaller multiplier = stronger)
            key_s = (lambda r: -np.log(r["strength"])) if c == "friction" else (lambda r: np.log(r["strength"]))
            for _ in range(N_BISECT):
                tried.sort(key=key_s)
                work = [r for r in tried if r["upright"] >= UPRIGHT_BAR]
                if any(lo <= r["median_disp"] <= hi for r in work):
                    break
                br = [(a, b) for a, b in zip(tried, tried[1:]) if a["upright"] >= UPRIGHT_BAR and b["upright"] >= UPRIGHT_BAR
                      and a["median_disp"] < target < b["median_disp"]]
                if not br:
                    break
                a, b = br[0]
                tried.append(evaluate(c, float(np.sqrt(a["strength"] * b["strength"]))))
            tried.sort(key=key_s)
            work = [r for r in tried if r["upright"] >= UPRIGHT_BAR]
            inband = [r for r in work if lo <= r["median_disp"] <= hi]
            if inband:
                pick = min(inband, key=lambda r: abs(np.log(r["median_disp"] / target)))
                note = "matched (within +-25% of the target)"
            elif work and all(r["median_disp"] < lo for r in work):
                pick = work[-1]
                note = ("cannot reach the target without falling: largest working strength used"
                        if len(work) < len(tried) else "cannot reach the target within the grid: largest strength used")
            elif work and all(r["median_disp"] > hi for r in work):
                pick = work[0]
                note = "even the weakest strength overshoots the target: weakest used"
            elif work:
                pick = min(work, key=lambda r: abs(np.log(max(r["median_disp"], 1e-9) / target)))
                note = "no strength in the band (non-monotone): closest working strength used"
            else:
                pick = tried[0]
                note = "no strength keeps >= 80% upright: weakest strength used"
            chosen[c] = dict(pick, note=note)
            rows[c + "_tried"] = tried
            print(f"  {body} {c}: chose {pick['strength']} ({note})", flush=True)
        res["bodies"][body] = dict(target=target, band=[lo, hi], faults=FAULT[body], body_faults={c: rows[c] for c in BODYF},
                                   chosen=chosen, tried={c: rows[c + "_tried"] for c in WORLD}, seconds=time.time() - t0)
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, "tune.json")
    if os.path.exists(path):                                  # keep the other body's result when run per body
        old = json.load(open(path))
        res["bodies"] = {**old.get("bodies", {}), **res["bodies"]}
    json.dump(res, open(path, "w"), indent=1)


# ------------------------------------------------------------------ phase: run (reference + held-out probes)
def lockin(dq, body):
    """dq (..., NP, J) -> complex response per joint (..., J), per unit probe amplitude."""
    NP = dq.shape[-2]
    t = np.arange(NP) * BODY[body]["dt"]
    w = 2 * np.pi * FREQ[body]
    X = np.stack([np.sin(w * t), np.cos(w * t), np.ones(NP), t / t[-1]], 1)
    P = np.linalg.pinv(X)                                    # (4, NP)
    coef = np.einsum("cn,...nj->...cj", P, dq)
    return (coef[..., 0, :] + 1j * coef[..., 1, :]) / AMP


def run():
    tune_res = json.load(open(os.path.join(OUT, "tune.json")))
    for body in BODIES:
        t0 = time.time()
        env = make_env(body)
        pol = load_policy(env, body)
        sim = make_sim(body, env, pol)
        strength = {c: tune_res["bodies"][body]["chosen"][c]["strength"] for c in WORLD}
        G = groups(body)
        trn, qadr = np.asarray(env.sys.actuator_trnid)[:, 0], np.asarray(env.sys.jnt_qposadr)
        jq = [[int(qadr[trn[a]]) for a in g] for g in G]
        JM = max(len(g) for g in G)
        sp = [spec(body, "ref", i, "healthy", env) for i in range(N_REF)]
        sp += [spec(body, "test", k * N_TEST + i, c, env) for k, c in enumerate(CONDS) for i in range(N_TEST)]
        split = np.array(["ref"] * N_REF + ["test"] * (len(sp) - N_REF))
        ev, snaps, sa, dead, snap_t = run_main(body, sim, env, sp, strength)
        n, P, NG = len(sp), len(PROBE_T_S), len(G)
        up_start = np.array([[not dead[i, : snap_t[i, p] + 1].any() for p in range(P)] for i in range(n)])
        # forks: per (episode, probe time): branch 0 = no probe, 1..NG = probe on group g
        idx_e = np.repeat(np.arange(n), P * (NG + 1))
        idx_p = np.tile(np.repeat(np.arange(P), NG + 1), n)
        idx_g = np.tile(np.arange(NG + 1), n * P)
        gm = np.zeros((NG + 1, env.action_size), np.float32)
        for gi, g in enumerate(G):
            gm[gi + 1, g] = 1.0
        ps = jax.tree_util.tree_map(lambda x: jnp.asarray(np.asarray(x)[idx_e, idx_p]), snaps)
        a0 = jnp.asarray(sa[idx_e, idx_p])
        t0s = jnp.asarray(snap_t[idx_e, idx_p])
        keys = jnp.stack([jax.random.fold_in(jax.random.PRNGKey(sp[e]["seed"]), 100 + p) for e, p in zip(idx_e, idx_p)])
        evf = {k: jnp.asarray(np.asarray(v)[idx_e]) for k, v in ev.items()}
        q, fell, clip = batched(sim["fork"][sim["NF"]], (ps, a0, t0s, keys, evf, jnp.asarray(gm[idx_g])))
        NP = sim["NP"]
        q = q.reshape(n, P, NG + 1, sim["NF"], -1)
        fell = fell.reshape(n, P, NG + 1, sim["NF"])
        clip = clip.reshape(n, P, NG + 1, sim["NF"])
        H = np.full((n, P, NG, JM), np.nan + 0j)
        valid = np.zeros((n, P, NG), bool)
        tdisp = np.full((n, P, NG), np.nan)
        for gi in range(NG):
            dq = q[:, :, gi + 1, :NP][..., jq[gi]] - q[:, :, 0, :NP][..., jq[gi]]
            ok = up_start & ~fell[:, :, 0, :NP].any(-1) & ~fell[:, :, gi + 1, :NP].any(-1) & np.isfinite(dq).all((-1, -2))
            H[:, :, gi, : len(jq[gi])] = np.where(ok[..., None], lockin(np.nan_to_num(dq), body), np.nan)
            valid[:, :, gi] = ok
            d = np.linalg.norm(q[:, :, gi + 1, :NP, :3] - q[:, :, 0, :NP, :3], axis=-1)
            tdisp[:, :, gi] = np.where(up_start, np.nanmax(np.where(np.isfinite(d), d, np.nan), -1), np.nan)
        np.savez_compressed(os.path.join(bdir(body), "probes.npz"), H=H, valid=valid, up_start=up_start,
                            fork_fell=fell.any(-1), clip_frac=clip[..., :NP].mean(-1), tdisp=tdisp,
                            main_fell=dead.any(1), cond=np.array([e["cond"] for e in sp]), split=split,
                            seed=np.array([e["seed"] for e in sp]), actuator=np.array([e["actuator"] for e in sp]),
                            jlen=np.array([len(j) for j in jq]))
        print(f"  {body}: {n} episodes, {len(idx_e)} forks, {time.time() - t0:.0f} s", flush=True)


# ------------------------------------------------------------------ phase: analyze
def auroc(pos, neg):
    pos, neg = np.asarray(pos), np.asarray(neg)
    allv = np.concatenate([pos, neg])
    from scipy.stats import rankdata
    r = rankdata(allv)
    return float((r[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def boot_ci(pos, neg, rng):
    pos, neg = np.asarray(pos), np.asarray(neg)
    v = [auroc(rng.choice(pos, len(pos)), rng.choice(neg, len(neg))) for _ in range(BOOT)]
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def features(d):
    """Reference from the ref split (all probe times pooled); per probe: log gain ratio and phase difference."""
    H, valid, split = d["H"], d["valid"], d["split"]
    n, P, NG, JM = H.shape
    ref = split == "ref"
    lg, ph = np.full((n, P, NG), np.nan), np.full((n, P, NG), np.nan)
    refstats = []
    for g in range(NG):
        J = int(d["jlen"][g])
        Hg = H[:, :, g, :J]
        mag = np.linalg.norm(np.nan_to_num(Hg), axis=-1)
        rv = valid[ref][:, :, g]
        Hr, mr = Hg[ref][rv], mag[ref][rv]
        gref = float(np.exp(np.mean(np.log(np.maximum(mr, 1e-9)))))
        u = (Hr / np.maximum(mr, 1e-12)[:, None]).mean(0)
        u = u / np.linalg.norm(u)
        lg[:, :, g] = np.where(valid[:, :, g], np.log(np.maximum(mag, 1e-9) / gref), np.nan)
        ph[:, :, g] = np.where(valid[:, :, g], np.angle(np.nan_to_num(Hg) @ u.conj()), np.nan)
        refstats.append(dict(gain_ref=gref, sd_log_gain=float(np.nanstd(lg[ref][:, :, g])),
                             sd_phase=float(np.nanstd(ph[ref][:, :, g])), n_probes=int(rv.sum()),
                             direction_coherence=float(np.linalg.norm((Hr / np.maximum(mr, 1e-12)[:, None]).mean(0)))))
    return lg, ph, refstats


def episode_score(lg, ph, times):
    s = np.abs(lg) + np.abs(ph)                               # (n, P, NG)
    with np.errstate(all="ignore"):
        per_t = np.where(np.isfinite(s).any(-1), np.nanmax(np.where(np.isfinite(s), s, -np.inf), -1), np.nan)
        return np.nanmean(per_t[:, list(times)], 1) if len(times) > 1 else per_t[:, times[0]]


def analyze():
    import warnings
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    tune_res = json.load(open(os.path.join(OUT, "tune.json")))
    rng = np.random.default_rng(0)
    out = dict(scale=SCALE, bodies={})
    plotdata = {}
    for body in BODIES:
        d = dict(np.load(os.path.join(bdir(body), "probes.npz")))
        lg, ph, refstats = features(d)
        test = d["split"] == "test"
        cond = d["cond"]
        sc = episode_score(lg, ph, (1, 2))
        sc05 = episode_score(lg, ph, (0,))
        res = dict(reference=[dict(group=GROUP_NAMES[body][g], **r) for g, r in enumerate(refstats)],
                   strengths={c: tune_res["bodies"][body]["chosen"][c] for c in WORLD},
                   target_disp=tune_res["bodies"][body]["target"])
        per = {}
        for c in CONDS:
            m = test & (cond == c)
            per[c] = dict(n=int(m.sum()), scored=int(np.isfinite(sc[m]).sum()), excluded_no_valid_probe=int((~np.isfinite(sc[m])).sum()),
                          main_fell=int(d["main_fell"][m].sum()), median_score=float(np.nanmedian(sc[m])),
                          median_score_05=float(np.nanmedian(sc05[m])),
                          median_probe_torso_disp_m=float(np.nanmedian(d["tdisp"][m][:, :, :])),
                          probe_clip_frac=float(np.nanmean(d["clip_frac"][m][:, :, 1:])))
        res["per_condition"] = per

        def comp(score, A, B):
            pa = score[test & np.isin(cond, A)]; pb = score[test & np.isin(cond, B)]
            pa, pb = pa[np.isfinite(pa)], pb[np.isfinite(pb)]
            return dict(auroc=auroc(pa, pb), ci95=boot_ci(pa, pb, rng), n_pos=len(pa), n_neg=len(pb))
        res["auroc_body_vs_world"] = comp(sc, BODYF, WORLD)
        res["auroc_pairs"] = {f"{a} vs {b}": comp(sc, [a], [b]) for a in BODYF for b in WORLD}
        res["auroc_vs_healthy"] = {c: comp(sc, [c], ["healthy"]) for c in BODYF + WORLD}
        res["probe_0.5s"] = dict(body_vs_world=comp(sc05, BODYF, WORLD),
                                 pairs={f"{a} vs {b}": comp(sc05, [a], [b]) for a in BODYF for b in WORLD})
        # probe-caused falls: forks started upright; probe forks vs the shared no-probe fork
        ff, us = d["fork_fell"], d["up_start"]
        tm = test[:, None] & us                                   # (n, P)
        np_rate = float(ff[:, :, 0][tm].mean())
        p_rate = float(ff[:, :, 1:][tm].mean())
        res["probe_falls"] = dict(noprobe_rate=np_rate, probe_rate=p_rate, excess_pp=100 * (p_rate - np_rate),
                                  n_noprobe=int(tm.sum()), n_probe=int(tm.sum() * (ff.shape[2] - 1)),
                                  per_time={f"{t}s": dict(noprobe=float(ff[:, i, 0][tm[:, i]].mean()), probe=float(ff[:, i, 1:][tm[:, i]].mean()))
                                            for i, t in enumerate(PROBE_T_S)},
                                  per_condition={c: dict(noprobe=float(ff[:, :, 0][tm & (cond == c)[:, None]].mean()),
                                                         probe=float(ff[:, :, 1:][tm & (cond == c)[:, None]].mean())) for c in CONDS})
        bw = res["auroc_body_vs_world"]
        res["passes"] = dict(auroc=bool(bw["auroc"] >= 0.80 and bw["ci95"][0] > 0.60),
                             falls=bool(res["probe_falls"]["excess_pp"] <= 5.0))
        res["passes"]["go"] = res["passes"]["auroc"] and res["passes"]["falls"]
        out["bodies"][body] = res
        plotdata[body] = dict(lg=lg, test=test, cond=cond, split=d["split"])
        print(f"{body}: AUROC body vs world {bw['auroc']:.3f} {bw['ci95']}, probe falls +{res['probe_falls']['excess_pp']:.1f} pp", flush=True)
    passes = {b: out["bodies"][b]["passes"]["go"] for b in out["bodies"]}
    if all(passes.get(b, False) for b in ("ant", "humanoid")):
        dec = "GO"
    elif passes.get("ant") and not passes.get("humanoid"):
        dec = "PARTIAL (Ant only; the humanoid probe needs redesigning)"
    elif passes.get("humanoid") and not passes.get("ant"):
        dec = "humanoid only (not a pre-defined outcome)"
    else:
        dec = "NO-GO"
    out["decision"] = dec
    json.dump(out, open(os.path.join(OUT, "analysis.json"), "w"), indent=1)
    print("DECISION:", dec)
    plot(plotdata)


def plot(pd):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(FIGS, exist_ok=True)
    fig, axes = plt.subplots(1, len(pd), figsize=(6 * len(pd), 4), squeeze=False)
    colors = dict(healthy="#555555", body="#c0392b", world="#2471a3")
    for ax, (body, p) in zip(axes[0], pd.items()):
        lg = p["lg"][:, 1:3]                                   # 2 s and 5 s probes, all groups pooled
        sets = dict(healthy=p["test"] & (p["cond"] == "healthy"), body=p["test"] & np.isin(p["cond"], BODYF),
                    world=p["test"] & np.isin(p["cond"], WORLD))
        allv = lg[np.isfinite(lg)]
        bins = np.linspace(np.percentile(allv, 0.5), np.percentile(allv, 99.5), 50)
        for k, m in sets.items():
            v = lg[m]; v = v[np.isfinite(v)]
            ax.hist(np.clip(v, bins[0], bins[-1]), bins=bins, histtype="step", density=True, lw=2, color=colors[k],
                    label=f"{k} (n={len(v)} probes)")
        ax.axvline(0, color="k", lw=0.5)
        ax.set_xlabel("log gain ratio (probe response vs healthy reference)")
        ax.set_ylabel("density")
        ax.set_title(f"{body}: 2 s and 5 s probes, all joint groups (sim only)")
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "gain_ratio.png"), dpi=130)


if __name__ == "__main__":
    {"tune": tune, "run": run, "analyze": analyze}[sys.argv[1]]()
