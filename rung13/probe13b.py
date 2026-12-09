"""Rung 13b: contact-gated active probing with per-group normalization (Brax MJX, Ant + humanoid). SIMULATION ONLY.

Same as Rung 13 (probe13.py) except the changes listed here. Unchanged: bodies and policies, body faults,
matched world events (rung13/results/tune.json, tuning seeds), onset t_c ~ U(4, 6) s, probe times t_c + 0.5,
2, 5 s, pairing by fork from one snapshot with the same noise, amplitude 0.1 (5% of the action range),
joint groups, lock-in model [sin, cos, 1, t], reference construction (geometric-mean gain, mean unit
direction), decision bar, probe-caused-fall bar.

CHANGES (fixed before running; see RUNG13B.md)
1. Contact gating of leg groups (Ant: all 4 legs; humanoid: both legs).
   - Foot contact = the MJX contact slot between that leg's foot geom and the floor has dist < 0.
   - Swing = a run of control steps with the foot out of contact, bounded by contact on both sides.
   - Leg probe frequency (phase "diag", healthy reference seeds only): median swing duration D (samples) over
     all swings from t_c to the end of the main run in the 30 reference episodes. If one cycle of the Rung 13
     frequency (Ant 2 Hz, humanoid 4 Hz) fits in D samples it is kept; otherwise the frequency is raised to
     exactly one cycle in D samples: f = 1 / (D * dt). Cycle length C = ceil(1 / (f * dt)) samples.
   - Probe slot per (probe time p, leg group): the first swing onset in the main run in [t_c + p, t_c + p + 1 s)
     whose main-run swing lasts >= C samples. No such onset = no probe possible (counted and reported).
   - The sim is snapshotted at that onset and forked (probe / no probe, same noise). In the probe fork the
     sinusoid starts at onset (phase 0) and stops for good once that fork's probed foot touches down (cap 1 s).
   - Lock-in window W = samples before the first touchdown of either fork (cap 1 s). Valid only if W >= C,
     the main run is upright at the snapshot, and neither fork falls while the probe is on.
   Humanoid arms: probed as in Rung 13 step 2: from t_c + p, 1 s at 4 Hz, lock-in on the first 35 samples
   (0.525 s); valid if upright at the start and neither fork falls in the 1 s probe.
2. Per-group normalization and score. From the reference seeds (all probe times pooled), per group: SD of the
   log gain ratio and SD of the phase difference. z_gain = log gain ratio / SD, z_phase = phase diff / SD.
   Group magnitude = |z_gain| + |z_phase|. Per probe time: mean of the two largest group magnitudes among
   valid groups (one valid group: that one; none: missing). Episode score: mean over the valid 2 s and 5 s
   probe times; episodes with neither are excluded from AUROC and counted.
3. Decision (unchanged bar): on EACH body, body (3 faults pooled) vs world (3 events pooled) AUROC >= 0.80
   with bootstrap 95% CI lower bound > 0.60 (10,000 stratified resamples), and probe-caused falls (2 s fork;
   probe forks minus their paired no-probe forks, pooled) <= 5 percentage points. GO = both bodies,
   PARTIAL = Ant only, NO-GO = neither.
   STOP RULE: if 13b is NO-GO on both bodies, the simulation track for attribution ends; the next
   attribution test is on hardware with motor current sensing.
SEEDS: reference 13100000+ (the Rung 13 reference episodes), held-out 13400000+ (never used); Ant +500000.

    python rung13/probe13b.py diag     # reference only: swing stats, leg frequency, gated healthy spread
    python rung13/probe13b.py run      # held-out probes -> results_13b/<body>/probes.npz
    python rung13/probe13b.py analyze  # -> results_13b/analysis.json, figs_13b/
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
FULL = os.environ.get("SCALE", "full") == "full"
OUTB = os.path.join(HERE, "results_13b" if FULL else "results_13b_smoke")
os.environ["OUT13"] = OUTB
sys.path.insert(0, HERE)
import probe13 as P  # noqa: E402

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

FIGS = os.path.join(HERE, "figs_13b" if FULL else "figs_13b_smoke")
P.SEED["test"] = 13400000
ARM_FREQ, ARM_WIN = 4.0, 35
SEARCH_S, CAP_S = 1.0, 1.0
TUNE = os.path.join(HERE, "results" if FULL else "results_smoke", "tune.json")
DIAG = os.path.join(OUTB, "diag.json")
STEP2_DIAG = os.path.join(HERE, "results_step2", "diag.json")


def odir(body, split):
    d = os.path.join(OUTB, body, split)
    os.makedirs(d, exist_ok=True)
    return d


def foot_slots(body, env):
    """Per joint group: index of its foot-floor contact slot, or -1 (humanoid arms)."""
    s = env.sys
    cg = np.asarray(env.reset(jax.random.PRNGKey(0)).pipeline_state.contact.geom)
    parent, gb = np.asarray(s.body_parentid), np.asarray(s.geom_bodyid)
    jb, trn = np.asarray(s.jnt_bodyid), np.asarray(s.actuator_trnid)[:, 0]

    def anc(b):
        out = {b}
        while b > 0:
            b = int(parent[b]); out.add(b)
        return out
    slots = []
    for g in P.groups(body):
        jbs = {int(jb[trn[a]]) for a in g}
        hit = [k for k in range(len(cg)) if cg[k, 0] == 0 and jbs & anc(int(gb[cg[k, 1]]))]
        assert len(hit) <= 1, (body, g, hit)
        slots.append(hit[0] if hit else -1)
    if body == "ant":
        assert sorted(slots) == [0, 1, 2, 3], slots
    else:
        assert slots == [0, 1, -1, -1], slots
    return slots


# ------------------------------------------------------------------ simulation
def make_sim(body, env, pol):
    sys0, pipe, nfr = env.sys, env._pipeline, env._n_frames
    torso, fz, flip = P.BODY[body]["torso"], P.BODY[body]["fall_z"], P.BODY[body]["flip"]
    na, dt = env.action_size, P.BODY[body]["dt"]
    NF, NCAP = P.steps(body, 2.0), P.steps(body, CAP_S)
    T_MAIN = P.steps(body, P.TC_S[1] + P.PROBE_T_S[-1] + SEARCH_S + 1.0)

    def fallen(ps):
        z, up = ps.q[2], 1 - 2 * (ps.q[4] ** 2 + ps.q[5] ** 2)
        f = (z < fz) | ~jnp.isfinite(z) | ~jnp.isfinite(up) | ~jnp.all(jnp.isfinite(ps.q)) | ~jnp.all(jnp.isfinite(ps.qd))
        return (f | (up < 0)) if flip else f

    def contact(ps):
        return ps.contact.dist < 0

    def ctrl_step(ps, a_prev, kn, t, ev, probe):                       # identical to probe13.make_sim.ctrl_step
        on = t >= ev["tc"]
        sys_t = sys0.replace(
            actuator_gear=sys0.actuator_gear * jnp.where(on, ev["gear"], 1.0)[:, None],
            body_mass=sys0.body_mass * jnp.where(on, ev["mass"], 1.0),
            body_inertia=sys0.body_inertia * jnp.where(on, ev["mass"], 1.0)[:, None],
            dof_damping=sys0.dof_damping * jnp.where(on, ev["damp"], 1.0),
            jnt_stiffness=sys0.jnt_stiffness * jnp.where(on, ev["stiff"], 1.0),
            geom_friction=sys0.geom_friction * jnp.where(on, ev["fric"], 1.0))
        o = P.get_obs(env, ps, P.to_ctrl(env, body, a_prev))
        base = jnp.clip(pol(o), -1.0, 1.0)
        raw = base + P.NOISE * jax.random.normal(kn, (na,)) + probe
        a = jnp.clip(raw, -1.0, 1.0)
        fon = on & (t < ev["fend"])
        xf = jnp.zeros_like(ps.xfrc_applied).at[torso, :3].set(jnp.where(fon, ev["force"], 0.0))
        ps2 = jax.lax.scan(lambda x, _: (pipe.step(sys_t, x.replace(xfrc_applied=xf), P.to_ctrl(env, body, a)), None),
                           ps, (), nfr)[0]
        return ps2, a, jnp.abs(raw - a) > 1e-7

    def main(key, ev, snap_t):
        """snap_t (S,): snapshot the state at the start of those steps. Also returns per-step dead and contact
        (both of the state at the start of the step)."""
        k_reset, k_noise = jax.random.split(key)
        ps = env.reset(k_reset).pipeline_state
        S = snap_t.shape[0]
        snaps = jax.tree_util.tree_map(lambda x: jnp.stack([x] * S), ps)
        sa = jnp.zeros((S, na))

        def step(c, t):
            ps, a_prev, k, snaps, sa, dead = c
            hit = snap_t == t
            snaps = jax.tree_util.tree_map(lambda Sx, x: jnp.where(hit.reshape((-1,) + (1,) * x.ndim), x[None], Sx), snaps, ps)
            sa = jnp.where(hit[:, None], a_prev[None], sa)
            k, kn = jax.random.split(k)
            ps2, a, _ = ctrl_step(ps, a_prev, kn, t, ev, jnp.zeros(na))
            dead = dead | fallen(ps)
            return (ps2, a, k, snaps, sa, dead), (dead, contact(ps))

        c, (dead, con) = jax.lax.scan(step, (ps, jnp.zeros(na), k_noise, snaps, sa, jnp.array(False)), jnp.arange(T_MAIN))
        return c[3], c[4], dead, con

    def fork(ps, a_prev, t0, key, ev, gmask, slot, freq, gated):
        w = 2 * jnp.pi * freq
        sl = jnp.maximum(slot, 0)

        def step(c, k):
            ps, a_prev, kk, touched = c
            kk, kn = jax.random.split(kk)
            touched = touched | (gated & (k > 0) & contact(ps)[sl])
            active = (k < NCAP) & ~touched
            pr = AMP * gmask * jnp.sin(w * k * dt) * active
            ps2, a, clipped = ctrl_step(ps, a_prev, kn, t0 + k, ev, pr)
            return (ps2, a, kk, touched), (ps2.q, fallen(ps2), contact(ps2)[sl] & gated, active,
                                          jnp.any(clipped & (gmask > 0)) & active)
        return jax.lax.scan(step, (ps, a_prev, key, jnp.array(False)), jnp.arange(NF))[1]

    return dict(main=jax.jit(jax.vmap(main)), fork=jax.jit(jax.vmap(fork)), NF=NF, NCAP=NCAP, T_MAIN=T_MAIN)


AMP = P.AMP


def run_main(body, sim, env, sp, strength, snap_t):
    ev = P.cond_arrays(body, env, sp, strength)
    keys = jnp.stack([jax.random.PRNGKey(e["seed"]) for e in sp])
    out = []
    for b in range(0, len(sp), 128):
        sl = slice(b, b + 128)
        out.append(jax.tree_util.tree_map(np.asarray, sim["main"](keys[sl], {k: v[sl] for k, v in ev.items()}, jnp.asarray(snap_t[sl]))))
    return (ev,) + tuple(jax.tree_util.tree_map(lambda *xs: np.concatenate(xs), *out))


def swing_runs(con_row, t_from, t_to):
    """Swings (onset, length) of one foot in [t_from, t_to): no-contact runs bounded by contact on both sides."""
    x = con_row[t_from:t_to].astype(int)
    ch = np.flatnonzero(np.diff(x) != 0) + 1
    out = []
    starts = [i for i in ch if x[i] == 0]
    for s in starts:
        e = s
        while e < len(x) and x[e] == 0:
            e += 1
        if e < len(x):                                            # bounded by contact at the end too
            out.append((t_from + s, e - s))
    return out


# ------------------------------------------------------------------ one block of episodes (ref or test)
def probe_block(body, env, sim, sp, strength, leg):
    """leg = dict(freq, C). Returns a dict of arrays for these episodes."""
    G, slots = P.groups(body), foot_slots(body, env)
    NG, NPT, n = len(G), len(P.PROBE_T_S), len(sp)
    dt = P.BODY[body]["dt"]
    trn, qadr = np.asarray(env.sys.actuator_trnid)[:, 0], np.asarray(env.sys.jnt_qposadr)
    jq = [[int(qadr[trn[a]]) for a in g] for g in G]
    tc = np.array([e["tc"] for e in sp])
    probe_t = np.array([[e["tc"] + P.steps(body, p) for p in P.PROBE_T_S] for e in sp])       # (n, P)
    # pass 1: contacts and falls of the main run
    _, _, _, dead, con = run_main(body, sim, env, sp, strength, np.full((n, NPT * NG), -1, np.int32))
    up_probe_t = np.array([[not dead[i, : probe_t[i, p] + 1].any() for p in range(NPT)] for i in range(n)])
    snap = np.repeat(probe_t[:, :, None], NG, 2).copy()                                       # (n, P, NG)
    possible = np.ones((n, NPT, NG), bool)
    n_swings = np.zeros((n, NG), int)
    S = P.steps(body, SEARCH_S)
    for i in range(n):
        for g in range(NG):
            if slots[g] < 0:
                continue
            sw = swing_runs(con[i, :, slots[g]], int(tc[i]), con.shape[1])
            n_swings[i, g] = len(sw)
            for pi in range(NPT):
                cand = [s for s, L in sw if probe_t[i, pi] <= s < probe_t[i, pi] + S and L >= leg["C"]]
                if cand:
                    snap[i, pi, g] = cand[0]
                else:
                    possible[i, pi, g] = False
    # pass 2: same episodes, snapshots at the chosen steps
    ev, snaps, sa, dead2, _ = run_main(body, sim, env, sp, strength, snap.reshape(n, -1).astype(np.int32))
    assert (dead2 == dead).all()
    up = np.array([[[not dead[i, : snap[i, p, g] + 1].any() for g in range(NG)] for p in range(NPT)] for i in range(n)])
    # forks: per (episode, probe time, group): branch 0 no probe, branch 1 probe
    ie = np.repeat(np.arange(n), NPT * NG * 2)
    isl = np.tile(np.repeat(np.arange(NPT * NG), 2), n)
    ig = isl % NG
    ib = np.tile([0, 1], n * NPT * NG)
    gm = np.zeros((NG, env.action_size), np.float32)
    for g, a in enumerate(G):
        gm[g, a] = 1.0
    gated = np.array([slots[g] >= 0 for g in range(NG)])
    freq = np.where(gated, leg["freq"], ARM_FREQ)
    ps = jax.tree_util.tree_map(lambda x: jnp.asarray(np.asarray(x)[ie, isl]), snaps)
    keys = jnp.stack([jax.random.fold_in(jax.random.PRNGKey(sp[e]["seed"]), 1000 + s) for e, s in zip(ie, isl)])
    evf = {k: jnp.asarray(np.asarray(v)[ie]) for k, v in ev.items()}
    args = (ps, jnp.asarray(sa[ie, isl]), jnp.asarray(snap.reshape(n, -1)[ie, isl].astype(np.int32)), keys, evf,
            jnp.asarray(gm[ig] * ib[:, None]), jnp.asarray(np.array(slots)[ig]), jnp.asarray(freq[ig].astype(np.float32)),
            jnp.asarray(gated[ig]))
    q, fell, fcon, active, clip = P.batched(sim["fork"], args)
    NF = sim["NF"]
    rs = lambda x: x.reshape((n, NPT, NG, 2) + x.shape[1:])
    q, fell, fcon, active, clip = map(rs, (q, fell, fcon, active, clip))
    JM = max(len(j) for j in jq)
    H = np.full((n, NPT, NG, JM), np.nan + 0j)
    W = np.zeros((n, NPT, NG), int)
    valid = np.zeros((n, NPT, NG), bool)
    tdisp = np.full((n, NPT, NG), np.nan)
    for g in range(NG):
        if gated[g]:
            td = np.where(fcon[:, :, g].any(-1), fcon[:, :, g].argmax(-1), NF)               # (n, P, 2)
            Wg = np.minimum(td.min(-1), sim["NCAP"])
            on_len = active[:, :, g, 1].sum(-1)                                              # steps the probe was on
            ok = possible[:, :, g] & up[:, :, g] & (Wg >= leg["C"])
            C, f = leg["C"], leg["freq"]
        else:
            Wg = np.full((n, NPT), ARM_WIN)
            on_len = np.full((n, NPT), sim["NCAP"])
            ok = up[:, :, g].copy()
            f = ARM_FREQ
        t_idx = np.arange(NF)
        in_probe = t_idx[None, None, :] < on_len[..., None]
        ok &= ~(fell[:, :, g, 0] & in_probe).any(-1) & ~(fell[:, :, g, 1] & in_probe).any(-1)
        dq = q[:, :, g, 1][..., jq[g]] - q[:, :, g, 0][..., jq[g]]                            # (n, P, NF, J)
        ok &= np.isfinite(dq).all((-1, -2))
        for w_ in np.unique(Wg[ok]):
            m = ok & (Wg == w_)
            H[m, g, : len(jq[g])] = lockin(np.nan_to_num(dq[m][:, :w_]), f, dt)
        W[:, :, g], valid[:, :, g] = Wg, ok
        d = np.linalg.norm(q[:, :, g, 1, :, :3] - q[:, :, g, 0, :, :3], axis=-1)
        tdisp[:, :, g] = np.where(ok, np.nanmax(np.where(t_idx < Wg[..., None], d, np.nan), -1), np.nan)
    probe_on = active[:, :, :, 1].any(-1)
    return dict(H=H, W=W, valid=valid, possible=possible, up=up, up_probe_t=up_probe_t, n_swings=n_swings, tdisp=tdisp,
                fork_fell=fell.any(-1), probe_on=probe_on, clip_frac=clip[:, :, :, 1].sum(-1) / np.maximum(active[:, :, :, 1].sum(-1), 1),
                main_fell=dead.any(1), cond=np.array([e["cond"] for e in sp]), seed=np.array([e["seed"] for e in sp]),
                actuator=np.array([e["actuator"] for e in sp]), jlen=np.array([len(j) for j in jq]), gated=gated,
                swing_lengths=np.array([L for i in range(n) for g in range(NG) if slots[g] >= 0
                                        for _, L in swing_runs(con[i, :, slots[g]], int(tc[i]), con.shape[1])]))


def lockin(dq, f, dt):
    """dq (m, W, J) -> complex response per joint (m, J), per unit probe amplitude."""
    Wn = dq.shape[-2]
    t = np.arange(Wn) * dt
    w = 2 * np.pi * f
    X = np.stack([np.sin(w * t), np.cos(w * t), np.ones(Wn), t / t[-1]], 1)
    coef = np.einsum("cn,mnj->mcj", np.linalg.pinv(X), dq)
    return (coef[:, 0] + 1j * coef[:, 1]) / AMP


def setup(body):
    env = P.make_env(body)
    pol = P.load_policy(env, body)
    return env, make_sim(body, env, pol)


def strengths(body):
    t = json.load(open(TUNE))
    return {c: t["bodies"][body]["chosen"][c]["strength"] for c in P.WORLD}


def ref_specs(body, env):
    return [P.spec(body, "ref", i, "healthy", env) for i in range(P.N_REF)]


# ------------------------------------------------------------------ features
def reference(d):
    """Per group from reference data: gain_ref, direction u, SD of log gain ratio and of phase difference."""
    out = []
    for g in range(d["H"].shape[2]):
        J = int(d["jlen"][g])
        Hr = d["H"][:, :, g, :J][d["valid"][:, :, g]]
        mr = np.linalg.norm(Hr, axis=-1)
        gref = float(np.exp(np.mean(np.log(np.maximum(mr, 1e-9)))))
        unit = Hr / np.maximum(mr, 1e-12)[:, None]
        coh = float(np.linalg.norm(unit.mean(0)))
        u = unit.mean(0) / np.linalg.norm(unit.mean(0))
        lg, ph = np.log(np.maximum(mr, 1e-9) / gref), np.angle(Hr @ u.conj())
        out.append(dict(gain_ref=gref, u=u, sd_log_gain=float(lg.std()), sd_phase=float(ph.std()), n=int(len(Hr)),
                        gain_cv=float(mr.std() / mr.mean()), direction_coherence=coh))
    return out


def zfeatures(d, ref):
    n, NPT, NG, _ = d["H"].shape
    zg, zp = np.full((n, NPT, NG), np.nan), np.full((n, NPT, NG), np.nan)
    for g, r in enumerate(ref):
        J = int(d["jlen"][g])
        Hg = np.nan_to_num(d["H"][:, :, g, :J])
        mag = np.linalg.norm(Hg, axis=-1)
        v = d["valid"][:, :, g]
        zg[:, :, g] = np.where(v, np.log(np.maximum(mag, 1e-9) / r["gain_ref"]) / r["sd_log_gain"], np.nan)
        zp[:, :, g] = np.where(v, np.angle(Hg @ r["u"].conj()) / r["sd_phase"], np.nan)
    return zg, zp


def episode_score(zg, zp, times):
    m = np.abs(zg) + np.abs(zp)                                              # (n, P, NG)
    srt = -np.sort(-np.where(np.isfinite(m), m, -np.inf), -1)               # descending, invalid last
    nv = np.isfinite(m).sum(-1)
    top2 = np.where(nv >= 2, (srt[..., 0] + srt[..., 1]) / 2, np.where(nv == 1, srt[..., 0], np.nan))
    with np.errstate(all="ignore"):
        return np.nanmean(top2[:, list(times)], 1)


# ------------------------------------------------------------------ phases
def diag():
    out = dict(rule="see probe13b.py header", bodies={})
    for body in P.BODIES:
        env, sim = setup(body)
        sp = ref_specs(body, env)
        dt = P.BODY[body]["dt"]
        # swing statistics from pass 1 of the reference main runs
        tc = np.array([e["tc"] for e in sp])
        slots = foot_slots(body, env)
        nsl = len(P.PROBE_T_S) * len(slots)
        _, _, _, dead, con = run_main(body, sim, env, sp, strengths(body), np.full((len(sp), nsl), -1, np.int32))
        L = np.array([Ln for i in range(len(sp)) for s in slots if s >= 0 for _, Ln in swing_runs(con[i, :, s], int(tc[i]), con.shape[1])])
        D = int(np.median(L))
        f0 = P.FREQ[body]
        c0 = int(np.ceil(1.0 / (f0 * dt) - 1e-9))
        if c0 <= D:
            f, C, note = f0, c0, f"one {f0} Hz cycle ({c0} samples) fits in the median swing ({D} samples): kept"
        else:
            f, C = 1.0 / (D * dt), D
            note = f"one {f0} Hz cycle ({c0} samples) is longer than the median swing ({D} samples): raised to 1/(D dt)"
        leg = dict(freq=float(f), C=int(C))
        blk = probe_block(body, env, sim, sp, strengths(body), leg)
        np.savez_compressed(os.path.join(odir(body, "ref"), "probes.npz"), **blk)
        ref = reference(blk)
        before = json.load(open(STEP2_DIAG))["bodies"][body]["spread"]["window_chosen"] if os.path.exists(STEP2_DIAG) else None
        rows = []
        for g, r in enumerate(ref):
            b = before[g]["pooled"] if before else {}
            rows.append(dict(group=P.GROUP_NAMES[body][g], gated=bool(blk["gated"][g]),
                             after=dict(n=r["n"], sd_log_gain=r["sd_log_gain"], sd_phase_rad=r["sd_phase"],
                                        gain_cv=r["gain_cv"], direction_coherence=r["direction_coherence"]),
                             before_rung13_step2=dict(n=b.get("n"), sd_log_gain=b.get("sd_log_gain"), sd_phase_rad=b.get("sd_phase_rad"),
                                                      gain_cv=b.get("gain_cv"), direction_coherence=b.get("direction_coherence"))))
        lg = blk["gated"]
        out["bodies"][body] = dict(
            swing=dict(n=int(len(L)), median_samples=D, median_s=D * dt, q25_s=float(np.percentile(L, 25) * dt),
                       q75_s=float(np.percentile(L, 75) * dt), frac_ge_C=float(np.mean(L >= C))),
            leg_freq_hz=float(f), cycle_samples=int(C), cycle_s=float(C * dt), freq_note=note,
            ref_leg_slots=int(blk["possible"][:, :, lg].size), ref_leg_possible=int(blk["possible"][:, :, lg].sum()),
            ref_leg_valid=int(blk["valid"][:, :, lg].sum()),
            ref_leg_window_median_s=float(np.median(blk["W"][:, :, lg][blk["valid"][:, :, lg]]) * dt),
            spread=rows)
        print(f"{body}: median swing {D} samples ({D * dt:.3f} s, n={len(L)}); leg probe {f:.3f} Hz, cycle {C} samples; "
              f"ref leg probes possible {out['bodies'][body]['ref_leg_possible']}/{out['bodies'][body]['ref_leg_slots']}, "
              f"valid {out['bodies'][body]['ref_leg_valid']}", flush=True)
        for r in rows:
            a, b = r["after"], r["before_rung13_step2"]
            print(f"  {r['group']:10s} gated={r['gated']}  SD log gain {b['sd_log_gain']:.2f} -> {a['sd_log_gain']:.2f}  "
                  f"SD phase {b['sd_phase_rad']:.2f} -> {a['sd_phase_rad']:.2f}  coherence {b['direction_coherence']:.2f} -> "
                  f"{a['direction_coherence']:.2f}  (n {b['n']} -> {a['n']})", flush=True)
    os.makedirs(OUTB, exist_ok=True)
    if os.path.exists(DIAG):
        out["bodies"] = {**json.load(open(DIAG))["bodies"], **out["bodies"]}
    json.dump(out, open(DIAG, "w"), indent=1)


def run():
    dg = json.load(open(DIAG))["bodies"]
    for body in P.BODIES:
        env, sim = setup(body)
        leg = dict(freq=dg[body]["leg_freq_hz"], C=dg[body]["cycle_samples"])
        sp = [P.spec(body, "test", k * P.N_TEST + i, c, env) for k, c in enumerate(P.CONDS) for i in range(P.N_TEST)]
        blk = probe_block(body, env, sim, sp, strengths(body), leg)
        np.savez_compressed(os.path.join(odir(body, "test"), "probes.npz"), **blk)
        print(f"  {body}: {len(sp)} held-out episodes done", flush=True)


def analyze():
    import warnings
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    rng = np.random.default_rng(0)
    dg = json.load(open(DIAG))["bodies"]
    out = dict(scale="full" if FULL else "smoke", held_out_seed_base=P.SEED["test"], bodies={})
    plot = {}
    for body in P.BODIES:
        R = dict(np.load(os.path.join(odir(body, "ref"), "probes.npz")))
        T = dict(np.load(os.path.join(odir(body, "test"), "probes.npz")))
        ref = reference(R)
        zg, zp = zfeatures(T, ref)
        cond = T["cond"]
        sc, sc05 = episode_score(zg, zp, (1, 2)), episode_score(zg, zp, (0,))
        lg = T["gated"]
        res = dict(leg_freq_hz=dg[body]["leg_freq_hz"], cycle_samples=dg[body]["cycle_samples"],
                   reference=[dict(group=P.GROUP_NAMES[body][g], gated=bool(R["gated"][g]), sd_log_gain=r["sd_log_gain"],
                                   sd_phase=r["sd_phase"], n=r["n"]) for g, r in enumerate(ref)])

        def comp(score, A, B):
            pa, pb = score[np.isin(cond, A)], score[np.isin(cond, B)]
            pa, pb = pa[np.isfinite(pa)], pb[np.isfinite(pb)]
            return dict(auroc=P.auroc(pa, pb), ci95=P.boot_ci(pa, pb, rng), n_pos=len(pa), n_neg=len(pb))
        res["auroc_body_vs_world"] = comp(sc, P.BODYF, P.WORLD)
        res["auroc_pairs"] = {f"{a} vs {b}": comp(sc, [a], [b]) for a in P.BODYF for b in P.WORLD}
        res["auroc_vs_healthy"] = {c: comp(sc, [c], ["healthy"]) for c in P.BODYF + P.WORLD}
        res["probe_0.5s"] = dict(body_vs_world=comp(sc05, P.BODYF, P.WORLD))
        per = {}
        for c in P.CONDS:
            m = cond == c
            per[c] = dict(n=int(m.sum()), scored=int(np.isfinite(sc[m]).sum()), excluded_no_valid_probe=int((~np.isfinite(sc[m])).sum()),
                          fell_before_probe={f"{t}s": int((~T["up_probe_t"][m][:, i]).sum()) for i, t in enumerate(P.PROBE_T_S)},
                          leg_swings_per_episode_median=float(np.median(T["n_swings"][m][:, lg].sum(-1))),
                          leg_probes_possible_per_episode=dict(median=float(np.median(T["possible"][m][:, :, lg].sum((1, 2)))),
                                                               min=int(T["possible"][m][:, :, lg].sum((1, 2)).min()),
                                                               of=int(T["possible"][:, :, lg].shape[1] * lg.sum())),
                          leg_probes_valid_per_episode=dict(median=float(np.median(T["valid"][m][:, :, lg].sum((1, 2)))),
                                                            min=int(T["valid"][m][:, :, lg].sum((1, 2)).min())),
                          valid_groups_per_probe_2s_5s_median=float(np.median(T["valid"][m][:, 1:].sum(-1))),
                          leg_window_median_s=float(np.median(T["W"][m][:, :, lg][T["valid"][m][:, :, lg]]) * P.BODY[body]["dt"]),
                          median_score=float(np.nanmedian(sc[m])),
                          median_probe_torso_disp_m=float(np.nanmedian(T["tdisp"][m])),
                          probe_clip_frac=float(np.nanmean(T["clip_frac"][m][T["valid"][m]])))
        res["per_condition"] = per
        # probe-caused falls: slots whose main run was upright at the snapshot and a probe was possible
        ff = T["fork_fell"]                                                   # (n, P, NG, 2)
        s_ok = T["up"] & T["possible"]
        res["probe_falls"] = dict(noprobe_rate=float(ff[..., 0][s_ok].mean()), probe_rate=float(ff[..., 1][s_ok].mean()),
                                  n_pairs=int(s_ok.sum()))
        res["probe_falls"]["excess_pp"] = 100 * (res["probe_falls"]["probe_rate"] - res["probe_falls"]["noprobe_rate"])
        bw = res["auroc_body_vs_world"]
        res["passes"] = dict(auroc=bool(bw["auroc"] >= 0.80 and bw["ci95"][0] > 0.60), falls=bool(res["probe_falls"]["excess_pp"] <= 5.0))
        res["passes"]["go"] = res["passes"]["auroc"] and res["passes"]["falls"]
        out["bodies"][body] = res
        plot[body] = (sc, cond)
        print(f"{body}: AUROC body vs world {bw['auroc']:.3f} {bw['ci95']}, probe falls {res['probe_falls']['excess_pp']:+.2f} pp", flush=True)
    ps = {b: out["bodies"][b]["passes"]["go"] for b in out["bodies"]}
    if ps.get("ant") and ps.get("humanoid"):
        dec = "GO"
    elif ps.get("ant"):
        dec = "PARTIAL (Ant only)"
    elif ps.get("humanoid"):
        dec = "humanoid only (not a pre-defined outcome)"
    else:
        dec = "NO-GO (stop rule: the simulation track for attribution ends)"
    out["decision"] = dec
    json.dump(out, open(os.path.join(OUTB, "analysis.json"), "w"), indent=1)
    print("DECISION:", dec)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(FIGS, exist_ok=True)
    fig, axes = plt.subplots(1, len(plot), figsize=(6 * len(plot), 4), squeeze=False)
    col = dict(healthy="#555555", body="#c0392b", world="#2471a3")
    for ax, (body, (sc, cond)) in zip(axes[0], plot.items()):
        sets = dict(healthy=cond == "healthy", body=np.isin(cond, P.BODYF), world=np.isin(cond, P.WORLD))
        allv = sc[np.isfinite(sc)]
        bins = np.linspace(allv.min(), np.percentile(allv, 99), 30)
        for k, m in sets.items():
            v = sc[m & np.isfinite(sc)]
            ax.hist(np.clip(v, bins[0], bins[-1]), bins=bins, histtype="step", density=True, lw=2, color=col[k], label=f"{k} (n={len(v)})")
        ax.set_xlabel("episode score (mean of top-2 group |z_gain| + |z_phase|)")
        ax.set_ylabel("density")
        ax.set_title(f"{body}: Rung 13b held-out episodes (sim only)")
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "scores.png"), dpi=130)


if __name__ == "__main__":
    {"diag": diag, "run": run, "analyze": analyze}[sys.argv[1]]()
