"""Rung 13, step 2: the step-1 probe test re-run on FRESH held-out seeds after two reference-only checks. SIMULATION ONLY.

Why a step 2: step 1 (probe13.py) already ran its held-out probes and recorded NO-GO. The checks below were asked
for "before the held-out probe runs", so they cannot be applied to step 1 after the fact. They are applied here,
fixed on the 30 healthy reference seeds only, and then the probes run on held-out seeds never used before.

PHASE diag (reference seeds only, 13100000+, the same 30 healthy seeds step 1 used for its reference):
  (a) spread of the probe response across forks, per joint group and probe time: gain CV (SD/mean of |H|),
      SD of log gain, SD of the phase difference to the reference direction, direction coherence;
      for the 1 s window and the chosen window.
  (b) divergence time: first control step at which the probe fork's torso position (x, y, z) differs from the
      no-probe fork's by more than 2 cm. Probes that never cross within the 2 s fork count as "later than any
      window" (they enter the median as +inf). Median pooled over all valid probes (groups and times), per body.
  Window rule (fixed before running diag): if the median divergence time is inside the 1 s probe window, the
  lock-in uses only samples before it: window = number of samples strictly before the median divergence
  sample, but never less than one full probe cycle (Ant 10 samples = 0.5 s; humanoid 17 samples = 0.255 s).
  Otherwise the 1 s window is kept. The probe itself still runs 1 s and the validity rule (no fork falls in
  the 1 s probe) is unchanged.
PHASE run: reference (13100000+) + held-out seeds 13300000+ (Ant +500000; never used in Rungs 10 to 13 step 1),
  7 conditions x 30, world-event strengths from step 1's tune.json (tuning seeds), lock-in on the chosen window.
PHASE analyze: probe13.analyze() unchanged (score, thresholds, decision rule as pre-registered in step 1), plus
  per condition the number of held-out episodes that fell before each probe time (these episodes' probes at and
  after that time are invalid and drop out; an episode with no valid 2 s or 5 s probe is excluded from AUROC).

    python rung13/step2.py diag ; python rung13/step2.py run ; python rung13/step2.py analyze
"""
import json
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
OUT2 = os.path.join(HERE, "results_step2" if os.environ.get("SCALE", "full") == "full" else "results_step2_smoke")
os.environ["OUT13"] = OUT2
sys.path.insert(0, HERE)
import probe13 as P  # noqa: E402

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

P.FIGS = os.path.join(HERE, "figs_step2" if P.FULL else "figs_step2_smoke")
P.SEED["test"] = 13300000
DIV_M = 0.02
DIAG = os.path.join(OUT2, "diag.json")


def cycle_samples(body):
    return int(np.ceil(1.0 / P.FREQ[body] / P.BODY[body]["dt"]))


def ref_forks(body):
    """Same reference episodes and forks as probe13.run (same seeds and keys); returns full fork trajectories."""
    env = P.make_env(body)
    pol = P.load_policy(env, body)
    sim = P.make_sim(body, env, pol)
    G = P.groups(body)
    trn, qadr = np.asarray(env.sys.actuator_trnid)[:, 0], np.asarray(env.sys.jnt_qposadr)
    jq = [[int(qadr[trn[a]]) for a in g] for g in G]
    sp = [P.spec(body, "ref", i, "healthy", env) for i in range(P.N_REF)]
    ev, snaps, sa, dead, snap_t = P.run_main(body, sim, env, sp, dict(push=0.0, force=0.0, friction=1.0))
    n, NPT, NG = len(sp), len(P.PROBE_T_S), len(G)
    up_start = np.array([[not dead[i, : snap_t[i, p] + 1].any() for p in range(NPT)] for i in range(n)])
    idx_e = np.repeat(np.arange(n), NPT * (NG + 1))
    idx_p = np.tile(np.repeat(np.arange(NPT), NG + 1), n)
    idx_g = np.tile(np.arange(NG + 1), n * NPT)
    gm = np.zeros((NG + 1, env.action_size), np.float32)
    for gi, g in enumerate(G):
        gm[gi + 1, g] = 1.0
    ps = jax.tree_util.tree_map(lambda x: jnp.asarray(np.asarray(x)[idx_e, idx_p]), snaps)
    keys = jnp.stack([jax.random.fold_in(jax.random.PRNGKey(sp[e]["seed"]), 100 + p) for e, p in zip(idx_e, idx_p)])
    evf = {k: jnp.asarray(np.asarray(v)[idx_e]) for k, v in ev.items()}
    q, fell, _ = P.batched(sim["fork"][sim["NF"]], (ps, jnp.asarray(sa[idx_e, idx_p]), jnp.asarray(snap_t[idx_e, idx_p]),
                                                     keys, evf, jnp.asarray(gm[idx_g])))
    NF, NP = sim["NF"], sim["NP"]
    q = q.reshape(n, NPT, NG + 1, NF, -1)
    fell = fell.reshape(n, NPT, NG + 1, NF)
    valid = np.zeros((n, NPT, NG), bool)
    for gi in range(NG):
        valid[:, :, gi] = up_start & ~fell[:, :, 0, :NP].any(-1) & ~fell[:, :, gi + 1, :NP].any(-1)
    return q, valid, jq, NP, NF, up_start


def spread(H, valid, J):
    """H (n, P, J) complex for one group; stats over valid forks."""
    Hv = H[valid][:, :J]
    mag = np.linalg.norm(Hv, axis=-1)
    if len(Hv) < 2:
        return dict(n=int(len(Hv)))
    unit = Hv / np.maximum(mag, 1e-12)[:, None]
    u = unit.mean(0)
    coh = float(np.linalg.norm(u))
    u = u / np.linalg.norm(u)
    ph = np.angle(Hv @ u.conj())
    lg = np.log(np.maximum(mag, 1e-9))
    return dict(n=int(len(Hv)), mean_gain=float(mag.mean()), gain_cv=float(mag.std() / mag.mean()),
                sd_log_gain=float(lg.std()), sd_phase_rad=float(ph.std()), direction_coherence=coh)


def diag():
    out = dict(rule="see step2.py header", div_threshold_m=DIV_M, bodies={})
    for body in P.BODIES:
        q, valid, jq, NP, NF, up_start = ref_forks(body)
        n, NPT, NG1 = q.shape[:3]
        NG = NG1 - 1
        dt = P.BODY[body]["dt"]
        # (b) divergence: first sample k with ||torso_probe - torso_noprobe|| > 2 cm; sample k is the state after k+1 steps
        d = np.linalg.norm(q[:, :, 1:, :, :3] - q[:, :, :1, :, :3], axis=-1)          # (n, P, NG, NF)
        cross = np.where(np.isfinite(d), d, np.inf) > DIV_M
        kdiv = np.where(cross.any(-1), cross.argmax(-1), np.inf).astype(float)        # inf = never within the 2 s fork
        kv = kdiv[valid]
        med_k = float(np.median(kv))
        inside = med_k < NP
        cyc = cycle_samples(body)
        win = int(max(cyc, med_k)) if inside else NP                                   # samples 0..med_k-1 precede divergence
        win = min(win, NP)

        def tsec(k):
            return None if not np.isfinite(k) else float((k + 1) * dt)
        div = dict(n_valid_probes=int(valid.sum()),
                   median_sample=None if not np.isfinite(med_k) else med_k, median_time_s=tsec(med_k),
                   q25_time_s=tsec(float(np.percentile(kv, 25))), q75_time_s=tsec(float(np.percentile(kv, 75))),
                   frac_within_1s=float(np.mean(kv < NP)), frac_never_within_2s=float(np.mean(~np.isfinite(kv))),
                   per_group_median_time_s=[tsec(float(np.median(kdiv[:, :, g][valid[:, :, g]]))) for g in range(NG)],
                   per_time_median_time_s={f"{t}s": tsec(float(np.median(kdiv[:, i][valid[:, i]]))) for i, t in enumerate(P.PROBE_T_S)})
        # (a) spread, 1 s window and chosen window
        sp = {}
        for label, W in (("window_1s", NP), ("window_chosen", win)):
            rows = []
            for g in range(NG):
                dq = q[:, :, g + 1, :W][..., jq[g]] - q[:, :, 0, :W][..., jq[g]]
                H = P.lockin(np.nan_to_num(dq), body)
                rows.append(dict(group=P.GROUP_NAMES[body][g], pooled=spread(H, valid[:, :, g], len(jq[g])),
                                 per_time={f"{t}s": spread(H[:, i:i + 1], valid[:, i:i + 1, g], len(jq[g]))
                                           for i, t in enumerate(P.PROBE_T_S)}))
            sp[label] = rows
        out["bodies"][body] = dict(divergence=div, divergence_inside_1s=bool(inside), cycle_samples=cyc,
                                   window_samples=int(win), window_s=float(win * dt), full_window_samples=int(NP),
                                   ref_fell_before_probe=int((~up_start).sum()), spread=sp)
        print(f"{body}: median divergence {div['median_time_s']} s (within 1 s: {100 * div['frac_within_1s']:.0f}%), "
              f"window {win} samples = {win * dt:.3f} s", flush=True)
        for r1, r2 in zip(sp["window_1s"], sp["window_chosen"]):
            a, b = r1["pooled"], r2["pooled"]
            print(f"  {r1['group']:10s} 1s: cv {a['gain_cv']:.2f} sdlog {a['sd_log_gain']:.2f} sdph {a['sd_phase_rad']:.2f} coh {a['direction_coherence']:.2f}"
                  f" | chosen: cv {b['gain_cv']:.2f} sdlog {b['sd_log_gain']:.2f} sdph {b['sd_phase_rad']:.2f} coh {b['direction_coherence']:.2f}", flush=True)
    os.makedirs(OUT2, exist_ok=True)
    if os.path.exists(DIAG):
        old = json.load(open(DIAG))
        out["bodies"] = {**old.get("bodies", {}), **out["bodies"]}
    json.dump(out, open(DIAG, "w"), indent=1)


def install_window():
    dg = json.load(open(DIAG))["bodies"]
    orig = P.lockin

    def lockin(dq, body):
        return orig(dq[..., : dg[body]["window_samples"], :], body)
    P.lockin = lockin


def run():
    src = os.path.join(HERE, "results" if P.FULL else "results_smoke", "tune.json")
    os.makedirs(OUT2, exist_ok=True)
    shutil.copy(src, os.path.join(OUT2, "tune.json"))
    install_window()
    P.run()


def analyze():
    P.analyze()
    path = os.path.join(OUT2, "analysis.json")
    a = json.load(open(path))
    a["lockin_window"] = {b: dict(samples=v["window_samples"], seconds=v["window_s"])
                          for b, v in json.load(open(DIAG))["bodies"].items()}
    a["held_out_seed_base"] = P.SEED["test"]
    for body in P.BODIES:
        d = np.load(os.path.join(P.bdir(body), "probes.npz"))
        test, cond, us = d["split"] == "test", d["cond"], d["up_start"]
        a["bodies"][body]["fell_before_probe"] = {
            c: {f"{t}s": int((~us[test & (cond == c), i]).sum()) for i, t in enumerate(P.PROBE_T_S)} for c in P.CONDS}
    json.dump(a, open(path, "w"), indent=1)
    for body in P.BODIES:
        print(body, "fell before probe (held-out, per condition, at 0.5/2/5 s):",
              {c: list(v.values()) for c, v in a["bodies"][body]["fell_before_probe"].items()})


if __name__ == "__main__":
    {"diag": diag, "run": run, "analyze": analyze}[sys.argv[1]]()
