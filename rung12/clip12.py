"""Clip A recorder (Rung 12 safety ladder, Ant, SIMULATION ONLY). Run after phase3_test.py on the same pod.

Re-runs the Ant test list for B0 (no ladder) and the ladder with record_state=True (same specs, keys, calibrated
detector and batch layout as phase3_test.py) and saves, for the 'weak' test episodes, qpos after every physics
substep, the ladder level per step, and the per-episode outcomes of these recorded runs. The clip episode is
chosen locally from these recorded runs: the first weak seed (in seed order) where B0 falls.
Writes <OUT>/ant/clipA_record.npz and <OUT>/ant/clipA_outcomes.json.
"""
import json, os, pickle, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common12 as C  # noqa: E402
import fallback12 as FB  # noqa: E402
from phase2_calibrate import to_jnp  # noqa: E402
import jax  # noqa: E402
import numpy as np  # noqa: E402

body = "ant"
cal = json.load(open(os.path.join(C.OUT, "calibration12.json")))
cb = cal["bodies"][body]
env = C.make_env(body)
walk = C.load_policy(env, C.walk_policy_path(body))
fall = C.load_policy(env, FB.fallback_path(body))
gain = pickle.load(open(os.path.join(C.out_dir(body), "model_gain.pkl"), "rb"))
fwd = pickle.load(open(os.path.join(C.out_dir(body), "model_fwd.pkl"), "rb"))
sp = C.specs(body, "test", env)
keys = [jax.random.PRNGKey(e["seed"]) for e in sp]
ev = C.event_arrays(body, env, sp)
det = to_jnp(cb["det"])
weak = [i for i, e in enumerate(sp) if e["cond"] == "weak"]
out, outc = {}, {}
for m in ("B0", "ladder"):
    res = C.simulate(C.make_rollout(body, env, walk, fall, gain, fwd, m, record_state=True), keys, ev, det)
    outc[m] = C.episode_outcomes(body, res, sp)
    out[f"{m}_qsub"] = res["qsub"][weak].astype(np.float32)
    out[f"{m}_level"] = res["level"][weak].astype(np.int8)
    out[f"{m}_fell"] = res["fell"][weak]
    nf = sum(r["fell"] for r in outc[m] if r["cond"] in C.FAILING)
    print(f"recorded {m}: failing-change falls {nf}", flush=True)
np.savez_compressed(os.path.join(C.out_dir(body), "clipA_record.npz"), weak_idx=np.array(weak),
                    seeds=np.array([sp[i]["seed"] for i in weak]), tc=np.array([sp[i]["tc"] for i in weak]),
                    actuator=np.array([sp[i]["actuator"] for i in weak]), **out)
json.dump(dict(specs=sp, outcomes=outc, det=cb["det"]), open(os.path.join(C.out_dir(body), "clipA_outcomes.json"), "w"))
print("CLIP A RECORD done")
