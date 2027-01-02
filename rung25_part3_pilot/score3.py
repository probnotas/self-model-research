"""Part 3 pilot scoring. SIMULATION ONLY. Rules are in PREREG.md."""
import numpy as np
import core3 as K
from core3 import D, P, Q
med = lambda x: float(np.median(x)) if len(x) else None
limit = lambda e: D.span(e["c"]) + Q.WIN + 1e-6             # Stage 3's deadline for a request, from the onset


def judge(r, how):
    """One episode, one method."""
    log = r["m"][how]["log"]; req = [x["request"] for x in log]; upd = [x["update"] for x in log]; U = r["m"][how]["upd"]; on = r["onset"]; fell = r["fell"] or np.inf; o = dict(kind=r["kind"], i=r["i"], updates=sum(u is not None for u in upd), requests=len(req))
    if r["kind"] in ("world", "long", "healthy"): return dict(o, fell=r["fell"] is not None)
    A, B = r["ev"]; o["fault"] = A["c"]; o["early"] = bool(req and req[0] < on[0]); ok = bool(req and on[0] <= req[0] <= on[0] + limit(A)); o["confirmed"] = ok; o["counted"] = ok or fell > on[0]
    done = ok and upd[0] is not None and len(U) > 0 and "faulty" in U[0]; o["updated"] = done
    if done:
        o.update({k: U[0][k] for k in ("faulty", "all", "others", "faulty_frozen", "all_frozen")}, forget=U[0]["forget"]["unaffected"], forget_bad=U[0]["forget"]["affected"]); o["reflag"] = any(upd[0] < x < on[1] for x in req)
        # the next event: a request under way when it starts makes the robot blind to it, and that counts as wrong
        blind = any(x < on[1] and (u or np.inf) > on[1] for x, u in zip(req, upd)); hit = any(on[1] <= x <= on[1] + limit(B) for x in req); body = B["c"] in K.faults(r["body"]); seen = fell > on[1] + 20 + Q.WIN
        o.update(next=B["c"], next_body=body, next_counted=(fell > on[1] and (hit or blind or fell > on[1] + 20)) if body else (hit or blind or seen), next_right=(hit and not blind) if body else not (hit or blind))
        k = next((k for k, x in enumerate(req) if x >= on[1]), None)
        if r["kind"] == "seq" and k is not None and len(U) > k and "faulty" in U[k]: o["second"] = dict(faulty=U[k]["faulty"], all=U[k]["all"], forget=U[k]["forget"]["unaffected"], again=any(x > upd[k] for x in req[k + 1:]))
    return o


def summary(rows, bar=1.25):
    rows = [r for r in rows if "error" not in r and "m" in r and r["m"]]; out = {}
    for how in rows[0]["m"]:
        J = [judge(r, how) for r in rows]; s = {}; S = [o for o in J if o["kind"] == "single"]; E = [o for o in J if o["kind"] == "seq"]; cf = [o for o in S if o["confirmed"]]; u = [o for o in S + E if o["updated"]]; su = [o for o in S if o["updated"]]
        frac = lambda x: [int(sum(x)), len(x)]; s["confirmed"] = frac([o["confirmed"] for o in S if o["counted"]])
        if su:
            s["recovered_faulty"] = frac([o["faulty"] <= bar for o in su]); s["recovered_all"] = frac([o["all"] <= bar for o in su]); s["recovered_frozen"] = [sum(o["faulty_frozen"] <= bar for o in su), sum(o["all_frozen"] <= bar for o in su)]
            for k in ("faulty", "all", "others", "faulty_frozen", "all_frozen", "forget", "forget_bad"): s["med_" + k] = med([o[k] for o in su])
            s["mean_forget"] = float(np.mean([o["forget"] for o in su])); s["max_forget"] = float(np.max([o["forget"] for o in su])); s["reflag"] = frac([o["reflag"] for o in su]); nb = [o["next_right"] for o in su if o["next_counted"] and o["next_body"]]; nw = [o["next_right"] for o in su if o["next_counted"] and not o["next_body"]]; s["new_body"], s["new_world"] = frac(nb), frac(nw)
            s["per"] = {f: dict(faulty=med([o["faulty"] for o in su if o["fault"] == f]), frozen=med([o["faulty_frozen"] for o in su if o["fault"] == f]), rec=frac([o["faulty"] <= bar for o in su if o["fault"] == f]), reflag=frac([o["reflag"] for o in su if o["fault"] == f])) for f in dict.fromkeys(o["fault"] for o in su)}
        e = [o for o in E if o["updated"]]
        if e: s["seq"] = dict(confirmed=frac([o["confirmed"] for o in E]), b_right=frac([o["next_right"] for o in e if o["next_counted"]]), a_reflag=frac([o["reflag"] for o in e]), both=frac([o["next_right"] and not o["reflag"] for o in e if o["next_counted"]]), second=[o.get("second") and round(o["second"]["faulty"], 2) for o in e], again=frac([o["second"]["again"] for o in e if "second" in o]))
        for k in ("world", "long"):
            x = [o for o in J if o["kind"] == k]
            if x: s[k] = dict(with_update=sum(o["updates"] > 0 for o in x), with_request=sum(o["requests"] > 0 for o in x), n=len(x))
        out[how] = s
    return out


def show(S):
    for how, s in S.items():
        print(how, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in s.items() if k != "per"}, flush=True)
        for f, x in s.get("per", {}).items(): print("     ", f, {k: round(v, 2) if isinstance(v, float) else v for k, v in x.items()})
