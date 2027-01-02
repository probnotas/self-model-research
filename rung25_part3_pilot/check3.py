"""Checks before freezing. Training seeds. SIMULATION ONLY."""
import json, os, numpy as np
import core3 as K, sim3, run24, run3
from core3 import D, Q
out = {}
for b in K.ROBOTS:
    S = run24.strength(b); same = []
    for c in D.conds(b):
        if c == "load": continue
        sp = Q.spec("fit", b, c, 481, onset=(30, 31), after=5); o, _ = Q.simulate(sp, S); o2, _ = sim3.rollout(b, sp["seed"], sp["T"], [dict(c=c, joint=sp["joint"], tc=sp["tc"], ramp=sp["ramp"])], S); same.append(all(np.array_equal(o[k], o2[k], equal_nan=True) for k in o))
    ep = K.episode("train", b, "healthy", 7); o, g, q = K.readings(ep, "moderate"); st = K.Stream(b, q, 1); bad = 0
    for k in ("vel", "contact", "xy", "friction", "torque", "onset", "off", "drift"):
        try: K.Signals(dict(q, **{k: q["q"]}), 1, "grounded", .02)
        except Exception: bad += 1
    X, e, *_ = Q.method(b, K.C.load(b), K.Q.normal(b), q, 1); m = K.clf_of(b); s = K.checks(st, K.frozen(b), Q.WARM, m); R = run3.load(f"out/train_pick_{b}.pkl"); ordered = all(x["update"] is None or x["update"] > x["request"] for r in R for h in r["m"].values() for x in h["log"])
    out[b] = dict(one_event_runs_identical=f"{sum(same)}/{len(same)}", hidden_signals_refused=f"{bad}/8", scores_as_stage3=bool(np.array_equal(s[0], K.P.score(m, np.array(X, np.float32).astype(float)))), updates_only_after_a_request=ordered, updates_on_world_or_healthy=sum(bool(h["log"]) for r in R if r["kind"] in ("world", "long") for h in r["m"].values())); print(b, out[b], flush=True)
json.dump(out, open("results/checks.json", "w"), indent=1)
