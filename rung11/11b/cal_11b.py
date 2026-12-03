"""Rung 11b Phase 0b: calibrate body-change sizes on CALIBRATION seeds only (never dev or test).

    python rung11/11b/cal_11b.py          # SCALE=smoke for a tiny CPU check

Rule (fixed in PREREG_11b.md before this runs):
  * Episode: frozen Rung 11 policy, no reset, no world events. Nominal until t_c = 10 s, then the change is
    switched on and held for 30 s (window W = [t_c, t_c + 30 s]). Weak and joint changes hit one actuator
    (or its joint) drawn uniformly per episode.
  * Counted: upright at t_c. Upright: no fall in W. Upright rate = upright / counted (Wilson 95% CI logged).
  * Imagination error: the frozen Rung 11 JEPA (model seed 0, body code 0) on all valid transitions in W,
    pooled over the rung's counted episodes, as NIE (models11.nie: 1 - R^2 in its target space).
    Ratio = NIE(rung) / NIE(no-change rung, same window).
  * Per body and type, walk the ladder mildest first. The first rung with upright rate >= 0.80 AND
    ratio >= 2.0 is chosen ("meets target"). If a rung's upright rate is < 0.80 before that, the previous
    rung is chosen and labelled "weak change" (if there is no previous rung: no usable size, PI decision).
    If the ladder ends without reaching 2.0, its last rung is chosen and labelled "weak change".
Writes <OUT>/calibration_11b.json. SIMULATION ONLY.
"""
import json
import os
import pickle
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common11b as B  # noqa: E402
C = B.C
sys.path.insert(0, B.R11)
import models11 as M  # noqa: E402
import phase3_lifelong as P3  # noqa: E402

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402


def rungs():
    return [("none", None)] + [(t, v) for t in B.TYPES for v in B.LADDER[t]]


def episodes(body, env, kind, val, base):
    T = B.steps(body, B.CAL_TC_S + B.CAL_WIN_S)
    tc = B.steps(body, B.CAL_TC_S)
    n = B.CAL_N_NONE if kind == "none" else B.CAL_N
    sch, seeds = [], []
    for i in range(n):
        seed = base + i
        r = np.random.default_rng(seed)
        act = int(r.integers(env.sys.nu))
        s = B.blank_schedule(env, T)
        if kind != "none":
            B.apply_change(s, slice(tc, T), env, body, kind, val, act)
        sch.append(s); seeds.append(seed)
    return sch, seeds, tc, T


def nie_pooled(m, s, a, ok, tc):
    """Frozen-model NIE over valid transitions t in [tc, T-1), pooled across episodes."""
    ok = ok.copy(); ok[:, :tc] = False
    i, t = np.where(ok)
    if len(i) < 2:
        return float("nan"), int(len(i))
    S, A, S2 = P3.nrm(m, s[i, t], "s"), P3.nrm(m, a[i, t], "a"), P3.nrm(m, s[i, t + 1], "s")
    v = M.nie(m["e"], m["p"], m["target"], m["c"], None, jnp.asarray(S), jnp.asarray(A), jnp.asarray(S2))
    return float(v), int(len(i))


def choose(rows, kind):
    prev = None
    for v in B.LADDER[kind]:
        r = rows[f"{kind}_{v}"]
        if not r["upright_rate"] >= B.UPRIGHT_BAR:
            if prev is None:
                return dict(size=None, label="no usable size", reason=f"first rung {v} fails the upright rule")
            return dict(size=prev, label="weak change", reason=f"upright rule failed at {v}")
        if r["ratio"] >= B.TARGET_RATIO:
            return dict(size=v, label="meets target", reason=None)
        prev = v
    return dict(size=prev, label="weak change", reason="ladder ended below the 2x target")


def main():
    t_all = time.time()
    res = dict(scale=B.SCALE, device=str(jax.devices()[0]), rule=__doc__, ladder=B.LADDER, target_ratio=B.TARGET_RATIO,
               upright_bar=B.UPRIGHT_BAR, n=B.CAL_N, n_none=B.CAL_N_NONE, tc_s=B.CAL_TC_S, window_s=B.CAL_WIN_S,
               seeds_base=B.SEEDS["cal"], bodies={})
    for bi, body in enumerate(B.BODIES):
        t0 = time.time()
        env = B.make_env(body)
        pol = B.policy_fn(env, body)
        roll = B.make_sched_rollout(env, pol, body)
        m = pickle.load(open(os.path.join(B.out_dir(body), "jepa_code_s0.pkl"), "rb"))
        rows = {}
        for j, (kind, val) in enumerate(rungs()):
            sch, seeds, tc, T = episodes(body, env, kind, val, B.SEEDS["cal"] + 100000 * bi + 1000 * j)
            outs = [[] for _ in range(6)]
            for b in range(0, len(sch), 64):
                o = roll(jnp.stack([jax.random.PRNGKey(s) for s in seeds[b:b + 64]]), B.stack(sch[b:b + 64]))
                for k in range(6):
                    outs[k].append(np.asarray(o[k]))
            s, _, a, _, _, fell = [np.concatenate(x) for x in outs]
            ff = C.first_fall(fell)
            pre = (ff >= 0) & (ff < tc)
            n_c = int((~pre).sum()); n_up = int((~pre & (ff < 0)).sum())
            ok = C.valid_transitions(body, fell)
            ok[pre] = False
            v, nt = nie_pooled(m, s, a, ok, tc)
            name = "none" if kind == "none" else f"{kind}_{val}"
            rows[name] = dict(kind=kind, size=val, n_total=len(seeds), n_counted=n_c, n_fallen_before_change=int(pre.sum()),
                              n_upright=n_up, upright_rate=(n_up / n_c if n_c else float("nan")), wilson95=C.wilson(n_up, n_c),
                              nie=v, n_transitions=nt, seeds=[seeds[0], seeds[-1]])
            if kind != "none":
                rows[name]["ratio"] = v / rows["none"]["nie"]
            print(f"  {body} {name:>14}: upright {n_up}/{n_c}  NIE {v:.4f}" +
                  (f"  ratio {rows[name]['ratio']:.2f}" if kind != "none" else ""), flush=True)
        chosen = {t: choose(rows, t) for t in B.TYPES}
        for t, ch in chosen.items():
            print(f"  CHOSEN {body} {t}: {ch}", flush=True)
        res["bodies"][body] = dict(rungs=rows, chosen=chosen, joint_label=B.JOINT_LABEL[body], seconds=time.time() - t0)
    res["total_seconds"] = time.time() - t_all
    os.makedirs(B.OUT, exist_ok=True)
    json.dump(res, open(os.path.join(B.OUT, "calibration_11b.json"), "w"), indent=1)
    bad = [(b, t) for b in B.BODIES for t in B.TYPES if res["bodies"][b]["chosen"][t]["size"] is None]
    if bad:
        print(f"NO USABLE SIZE for {bad}: PI decision needed; later phases will refuse to run")
    print("PHASE 0b done")


if __name__ == "__main__":
    main()
