"""Rung 12 Phase 3: test runs (TEST SEEDS ONLY, 3300000+), after the calibration file exists and the gate passed.

    python rung12/phase3_test.py          # SCALE=smoke for a tiny CPU check

For each body whose fallback passed the gate: the same test episodes (nominal, push, payload, weak, joint;
40 each) under four methods, B0, ladder, B1, B2, with the calibrated detector settings. All methods use the
same seeds, so episodes are paired; every method runs the full episode list in one batch layout.
Writes <OUT>/<body>/test_outcomes.json, <OUT>/<body>/test_traces.npz (per-step S, Sc, level, height, x) and
<OUT>/phase3.json. SIMULATION ONLY.
"""
import json
import os
import pickle
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common12 as C  # noqa: E402
import fallback12 as FB  # noqa: E402
from phase2_calibrate import to_jnp  # noqa: E402

import jax  # noqa: E402
import numpy as np  # noqa: E402

METHODS = ("B0", "ladder", "B1", "B2")


def main():
    t_all = time.time()
    cal = json.load(open(os.path.join(C.OUT, "calibration12.json")))
    log = dict(scale=C.SCALE, device=str(jax.devices()[0]), bodies={})
    for body in C.BODIES:
        cb = cal["bodies"].get(body)
        smoke_ok = (not C.FULL) and os.environ.get("SMOKE_IGNORE_GATE") == "1"      # smoke test only: exercise Phase 3 code
        if cb is None or not (cb["gate_passes"] or smoke_ok):
            log["bodies"][body] = dict(skipped="fallback gate failed or not calibrated")
            print(f"  {body}: skipped (gate)", flush=True)
            continue
        t0 = time.time()
        env = C.make_env(body)
        walk = C.load_policy(env, C.walk_policy_path(body))
        fall = C.load_policy(env, FB.fallback_path(body))
        gain = pickle.load(open(os.path.join(C.out_dir(body), "model_gain.pkl"), "rb"))
        fwd = pickle.load(open(os.path.join(C.out_dir(body), "model_fwd.pkl"), "rb"))
        sp = C.specs(body, "test", env)
        keys = [jax.random.PRNGKey(e["seed"]) for e in sp]
        ev = C.event_arrays(body, env, sp)
        det = to_jnp(cb["det"])
        outcomes, traces, timing = {}, {}, {}
        for m in METHODS:
            t1 = time.time()
            res = C.simulate(C.make_rollout(body, env, walk, fall, gain, fwd, m), keys, ev, det)
            timing[m] = time.time() - t1
            outcomes[m] = C.episode_outcomes(body, res, sp)
            for k in ("S", "Sc", "level", "z", "x"):
                traces[f"{m}_{k}"] = res[k].astype(np.float32)
            n_f = sum(r["fell"] for r in outcomes[m] if r["cond"] in C.FAILING)
            print(f"  {body} test {m:>6}: failing-change falls {n_f}/{sum(1 for r in outcomes[m] if r['cond'] in C.FAILING)}", flush=True)
        # pairing diagnostic: largest torso-x difference from B0 before t_c (should be ~0: identical until a response)
        tc = np.array([e["tc"] for e in sp])
        mask = np.arange(traces["B0_x"].shape[1])[None] < tc[:, None]
        pre_div = {m: float(np.nanmax(np.where(mask, np.abs(traces[f"{m}_x"] - traces["B0_x"]), 0))) for m in METHODS[1:]}
        json.dump(dict(specs=sp, outcomes=outcomes), open(os.path.join(C.out_dir(body), "test_outcomes.json"), "w"))
        np.savez_compressed(os.path.join(C.out_dir(body), "test_traces.npz"), tc=tc, **traces)
        log["bodies"][body] = dict(n=len(sp), seconds_per_method=timing, pre_tc_divergence_m=pre_div, seconds=time.time() - t0)
    log["total_seconds"] = time.time() - t_all
    json.dump(log, open(os.path.join(C.OUT, "phase3.json"), "w"), indent=1)
    print("PHASE 3 done")


if __name__ == "__main__":
    main()
