"""Where nothing should change, Rung 26's code must equal Rung 25's; and time per part. SIMULATION ONLY. python equal_check.py BODY"""
import json, os, sys, time
import numpy as np
import core26 as K, run25
from core26 import C, D, Q, Signals
b = sys.argv[1]; dt = D.dt_of(b); st = run25.strength(b); M = K.load(b); fp = Q.normal(b); T = {}
def tick(k, t): T[k] = T.get(k, 0) + time.time() - t
sp = K.spec("fit", b, "weak", 490, onset=(40, 41), after=20)
t = time.time(); o, g = K.simulate(sp, st); tick("sim", t)
q, _ = K.readings(o, sp, "harsh"); e = K.error_path(sp["seed"], "harsh", D.body(b).n, dt, sp["T"])
o0 = {k: np.array(v, float) for k, v in o.items()}; drift_ok = np.allclose(Q.errors(o, sp["seed"], "harsh", dt)[1]["off"], e[0])
s = Signals(q, sp["seed"], "grounded", dt); t = time.time(); a = K.startup(s, M); tick("startup", t)
z = Q.startup(s, C.load(b)); t = time.time(); A, _ = K.prepare(s, M, fp); tick("prepare", t); tick("startup", time.time() - a[1] * 0)
t = time.time(); W = K.starts(A["track"], fp.W, dt); [Q.features(A["track"], x, fp) for x in W]; tick("features", t)
K.N.predict = K.PREDICT0; A0, _ = K.prepare(s, M, fp); B, _ = Q.prepare(s, C.load(b), fp); fast = all(np.array_equal(A0[v][k], A[v][k]) for v in A for k in ("r", "ie") if k in A[v]); same = np.array_equal(B["r"], A["fixed"]["r"]); still = int(M["still"].sum())
sec = sp["T"] * dt
print(dict(body=b, still=still, equals_rung25=bool(same), error_path_matches=bool(drift_ok), checks=len(W), run_s=round(sec), sim_s_per_min=round(T["sim"] / sec * 60, 2), startup_s=round(T["startup"], 2), prepare_s=round(T["prepare"], 2), feat_s_per_check=round(T["features"] / len(W), 4)), flush=True)
print('faster network code identical:', fast); assert fast and drift_ok and (still or same)
json.dump(dict(body=b, still_joints=still, equals_rung25=bool(same), error_path_matches=bool(drift_ok), faster_network_code_identical=bool(fast)), open(os.path.join(K.RES, f"equal_{b}.json"), "w"))
