"""Recompute the headline numbers from the per-walk rows alone, plus post-hoc looks. No GPU, no simulator."""
import json, math, os
import numpy as np
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results"); L = lambda n: json.load(open(os.path.join(R, n)))
T = L("test22.json")["results"]
BODY = ["weak", "damp", "weak_g", "damp_g", "weak_s", "damp_s"]; WORLD = ["fric_local", "fric_global", "force_local", "fric_global_s"]
NW, NB = ["fric_one", "push_hi", "floor_half"], ["weak_mild", "damp_mild"]
def ask(r, K):
    s = r["logits"]
    if K == 0: return 0 if s and s[0] > 0 else None
    return next((j for j in range(K - 1, len(s)) if all(x > 0 for x in s[j - K + 1:j + 1])), None)
def fisher(a, n, b, m):
    k, N = a + b, n + m; p = lambda x: math.comb(n, x) * math.comb(m, k - x) / math.comb(N, k)
    return sum(p(x) for x in range(max(0, k - m), min(n, k) + 1) if p(x) <= p(a) * (1 + 1e-9))
for p in ("grounded", "stress"):
    rows = L(f"rows_{p}.json"); assert len(rows) == 600 == len({r["seed"] for r in rows})
    sel = lambda cs: [r for r in rows if r["cond"] in cs]; n = lambda cs, K: sum(ask(r, K) is not None for r in sel(cs))
    for K in (0, 1, 2, 3, 4, 6):
        s = T[p]["single" if K == 0 else f"K{K}"]
        got = [n(c, K) for c in (BODY, WORLD, ["healthy"], ["weak_s"], NW, NB)]
        assert got == [s[q]["k"] for q in ("body", "world", "normal", "weak_s", "new_world", "new_body")], (p, K, got)
    s = T[p]["K3"]; print("==", p, "rows agree")
    for q in ("body", "world", "normal", "weak_s", "new_world", "new_body", "accuracy", "accuracy_fall_wrong", "accuracy_fall_left_out"):
        print("  ", q, f"{s[q]['k']}/{s[q]['n']}", "boot", [round(100 * v, 1) for v in s[q]["boot95"]], "wilson", [round(100 * v, 1) for v in s[q]["wilson95"]])
    print("   paired vs single", T[p]["paired_vs_single"])
    for c in WORLD + NW + ["healthy"]:
        rs = sel([c]); no = sum(not r["detected"] for r in rs); short = sum(r["detected"] and len(r["logits"]) < 3 for r in rs)
        print(f"   {c}: n {len(rs)} unnoticed {no}, noticed but under 3 checks (fell or late) {short}, 3+ checks {len(rs) - no - short}, repair {n([c], 3)}, single {n([c], 0)}, fell {sum(r['fell_at'] is not None for r in rs)}")
    pu = sel(["force_local"]); hit = [r for r in pu if ask(r, 3) is not None]
    print("   pushes blamed on body: angles (deg)", sorted(round(math.degrees(r["fang"])) for r in hit), "median logits", [round(float(np.median(r["logits"])), 1) for r in hit])
    a = [r for r in pu if r["detected"]]; print("   all noticed push angles", sorted(round(math.degrees(r["fang"])) for r in a))
    print("   mild", {c: (sum(r["detected"] for r in sel([c])), n([c], 3), n([c], 0)) for c in NB}, "pre-onset", sum(0 <= r["trigger"] < r["tc"] for r in rows))
    print("   notice s", {c: s["per_condition"][c]["median_notice_s"] for c in BODY + NB}); print("   repair s", {c: s["per_condition"][c]["median_repair_s"] for c in BODY + NB})
print("push false repairs, Rung 21 rows under 3-in-a-row 1/30 vs here 6/60, Fisher p", round(fisher(1, 30, 6, 60), 2))
