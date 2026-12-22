"""Recompute the headline numbers from the per-episode rows alone, plus post-hoc comparisons. No GPU, no simulator."""
import json, math, os
import numpy as np
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
L = lambda n: json.load(open(os.path.join(R, n)))
T = L("test21.json"); tr = L("train21.json")
BODY = ["weak", "damp", "weak_g", "damp_g", "weak_s", "damp_s"]; WORLD = ["fric_local", "fric_global", "force_local", "fric_global_s"]
rows = {(p, v): L(f"rows_{p}_{v}.json") for p in ("grounded", "stress") for v in "ABC"}
isbody = lambda r: r["logit"] is not None and r["logit"] > 0
sel = lambda rs, cs: [r for r in rs if r["cond"] in cs]
def mcnemar(x, y):
    b, c = sum(a and not q for a, q in zip(x, y)), sum(q and not a for a, q in zip(x, y)); n = b + c
    return b, c, min(1.0, 2 * sum(math.comb(n, k) for k in range(min(b, c) + 1)) / 2 ** n) if n else 1.0
out = {}
for (p, v), rs in rows.items():
    assert len(rs) == 420 and len({r["seed"] for r in rs}) == 420
    b, w, h = (sum(map(isbody, sel(rs, c))) for c in (BODY, WORLD, ["healthy"]))
    s = T["results"][p][v]
    assert (b, w, h, b + 120 - w) == tuple(s[k]["k"] for k in ("repair_on_body", "false_repair_world", "false_repair_normal", "accuracy"))
    out[f"{p}|{v}"] = dict(body=b, world=w, normal=h, acc=b + 120 - w)
print("rows agree with test21.json", out)
for p in ("grounded", "stress"):
    s = T["results"][p]["C"]
    print(p, {k: (s[k]["k"], s[k]["n"], [round(100 * x, 1) for x in s[k]["boot95"]], [round(100 * x, 1) for x in s[k]["wilson95"]]) for k in
              ("repair_on_body", "false_repair_world", "false_repair_normal", "accuracy", "accuracy_no_decision_wrong", "accuracy_no_decision_excluded", "classifier_on_noticed")}, "auroc", s["auroc_noticed"])
    for v in "AB":
        for name, f, cs in (("noticed slow", lambda r: r["detected"], BODY[2:]), ("repair body", isbody, BODY)):
            x, y = ([f(r) for r in sel(rows[p, q], cs)] for q in ("C", v))
            print(f"   C vs {v} {name}: {sum(x)} vs {sum(y)}, McNemar only-C/only-{v}/p {mcnemar(x, y)}")
# A at stress inside Rung 20's 42.8 s allowance, on Rung 20's mix
for v in "AC":
    rs = rows["stress", v]
    f = lambda cs, lim: (sum(r["detected"] and r["trigger"] < r["tc"] + lim for r in sel(rs, cs)), sum(isbody(r) and r["trigger"] < r["tc"] + lim for r in sel(rs, cs)))
    print(f"stress {v}: (noticed, repair) within 42.8 s: sudden {f(BODY[:2], 2140)}, 40 s {f(BODY[2:4], 2140)}; within 70 s {f(BODY[:2], 3500)}, {f(BODY[2:4], 3500)}")
# how much of the 120 s ramp had happened at the trigger, for the weak leg
for p in ("grounded", "stress"):
    for c, ramp in (("weak_s", 6000), ("damp_s", 6000), ("weak_g", 2000)):
        rs = [r for r in sel(rows[p, "C"], [c]) if r["detected"]]
        fr = np.array([min(1, max(0, (r["trigger"] - r["tc"]) / ramp)) for r in rs]); y = np.array([isbody(r) for r in rs])
        print(p, c, "median ramp fraction at trigger", round(float(np.median(fr)), 2), "called body by fraction <.33,.33-.66,>.66:",
              [f"{int(y[m].sum())}/{int(m.sum())}" for m in (fr < .33, (fr >= .33) & (fr < .66), fr >= .66)],
              "median logit", round(float(np.median([r["logit"] for r in rs])), 2))
print({p: {k: T["results"][p]["C"][k] for k in ("no_decision", "normal_triggered", "body_loss")} for p in ("grounded", "stress")})
print("fell world", {c: sum(r["fell_any"] for r in sel(rows["stress", "C"], [c])) for c in WORLD + BODY + ["healthy"]},
      "pre-onset triggers", {k: sum(0 <= r["trigger"] < r["tc"] for r in v) for k, v in {f"{p}{v}": rows[p, v] for p, v in rows}.items()})
print({p: {c: T["results"][p]["C"]["per_condition"][c]["median_delay_s"] for c in BODY + WORLD} for p in ("grounded", "stress")})
print({f"{p}{v}": {k: T["results"][p][v]["noticed"][k]["median_delay_s"] for k in ("sudden", "slow40", "slow120")} for p, v in rows})
# Rung 20's exact terms (post hoc): sudden and 40 s faults, triggers up to 42.8 s after onset, stress noise
M = BODY[:4]; ok = lambda r: isbody(r) and r["trigger"] < r["tc"] + 2140
x, y, z = ([ok(r) for r in sel(rows["stress", v], M)] for v in "CAB")
print("Rung 20 terms, repair on body: C", sum(x), "A", sum(y), "B", sum(z), "of", len(x), "McNemar C vs A", mcnemar(x, y))
for v in "AC":
    h = sel(rows["stress", v], ["healthy"]); w = sel(rows["stress", v], WORLD[:3])
    print("  ", v, "normal walks triggered in that time", sum(r["detected"] and r["trigger"] < r["tc"] + 2140 for r in h), "/ 120; world called body", sum(map(ok, w)), "/ 90")
