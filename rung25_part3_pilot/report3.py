"""Part 3 pilot verdicts, written before the test. SIMULATION ONLY.   python report3.py"""
import json, os
import numpy as np
import core3 as K, run3, score3 as Z
FULL = {"g1": 212, "panda": 270}


def ci(x, f=np.mean, n=10000):
    x = np.asarray(x, float); r = np.random.default_rng(0); return None if not len(x) else [float(v) for v in np.percentile([f(x[r.integers(0, len(x), len(x))]) for _ in range(n)], [2.5, 97.5])]


def table(rows, how):
    J = [Z.judge(r, how) for r in rows if "error" not in r and r["m"]]; S = [o for o in J if o["kind"] == "single"]; su = [o for o in S if o["updated"]]; E = [o for o in J if o["kind"] == "seq"]; eu = [o for o in E if o["updated"]]; G = [o for o in J if o["kind"] in ("world", "long")]
    fr = lambda x: dict(k=int(sum(x)), n=len(x), rate=float(np.mean(x)) if len(x) else None, ci=ci(x)); nw = [o for o in su if o["next_counted"]]; eb = [o for o in eu if o["next_counted"]]; per = {}
    for f in dict.fromkeys(o["fault"] for o in S): x = [o for o in su if o["fault"] == f]; per[f] = dict(n=sum(o["fault"] == f for o in S), confirmed=sum(o["confirmed"] for o in S if o["fault"] == f), recovered=fr([o["faulty"] <= 1.25 for o in x]), ratio=Z.med([o["faulty"] for o in x]), ratio_all=Z.med([o["all"] for o in x]), before=Z.med([o["faulty_frozen"] for o in x]), reflag=fr([o["reflag"] for o in x]), forget=float(np.mean([o["forget"] for o in x])) if x else None)
    return dict(confirmed=fr([o["confirmed"] for o in S if o["counted"]]), updated=len(su), H1=fr([o["faulty"] <= 1.25 for o in su]), H1_all_joints=fr([o["all"] <= 1.25 for o in su]), ratio=dict(median=Z.med([o["faulty"] for o in su]), ci=ci([o["faulty"] for o in su], np.median), all=Z.med([o["all"] for o in su]), before=Z.med([o["faulty_frozen"] for o in su]), before_all=Z.med([o["all_frozen"] for o in su])),
                forget=dict(mean=float(np.mean([o["forget"] for o in su])), ci=ci([o["forget"] for o in su]), worst=float(max(o["forget"] for o in su)), faulty_joints=float(np.mean([o["forget_bad"] for o in su]))), new=fr([o["next_right"] for o in nw]), new_body=fr([o["next_right"] for o in nw if o["next_body"]]), new_world=fr([o["next_right"] for o in nw if not o["next_body"]]), new_not_counted=len(su) - len(nw),
                H3=fr([o["reflag"] for o in su]), seq=dict(n=len(E), updated=len(eu), b=fr([o["next_right"] for o in eb]), a_again=fr([o["reflag"] for o in eu]), both=fr([o["next_right"] and not o["reflag"] for o in eb]), b_not_counted=len(eu) - len(eb), second_recovered=fr([o["second"]["faulty"] <= 1.25 for o in eu if "second" in o]), second_ratio=Z.med([o["second"]["faulty"] for o in eu if "second" in o]), second_forget=Z.med([o["second"]["forget"] for o in eu if "second" in o]), b_again=fr([o["second"]["again"] for o in eu if "second" in o])),
                H5=fr([o["updates"] > 0 for o in G]), H5_world=fr([o["updates"] > 0 for o in G if o["kind"] == "world"]), H5_long=fr([o["updates"] > 0 for o in G if o["kind"] == "long"]), requests_world_long=sum(o["requests"] > 0 for o in G), per=per)


def verdict(t):
    return dict(H1=t["H1"]["rate"] >= .90, H2=t["forget"]["mean"] <= .05 and (t["new"]["rate"] or 0) >= .90, H2a=t["forget"]["mean"] <= .05, H2b=(t["new"]["rate"] or 0) >= .90, H3=t["H3"]["rate"] <= .05, H4=(t["seq"]["both"]["rate"] or 0) >= .85, H5=t["H5"]["rate"] <= .02)


if __name__ == "__main__":
    W = json.load(open(os.path.join(K.RES, "choice.json")))["primary"]; out = dict(primary=W)
    for b in K.ROBOTS:
        rows = run3.load(os.path.join(K.OUT, f"test_moderate_{b}.pkl")); g = run3.load(os.path.join(K.OUT, f"test_grounded_{b}.pkl"))
        if not rows: continue
        out[b] = dict(episodes=len(rows), complete=len(rows) == FULL[b], errors=sum("error" in r for r in rows), methods={h: table(rows, h) for h in "ABCD"}, no_added_errors=table(g, W) if g else None, hours_long=sum(min(r["fell"] or 1e9, r["end"]) for r in rows if r["kind"] == "long") / 3600)
        ok = [r for r in rows if r["kind"] == "single"]; out[b]["task"] = {k: [float(np.median([r["task"][s][k] for r in ok if r["task"][s][k] is not None])) for s in (0, 1)] for k in ok[0]["task"][0]}; out[b]["fell_after_A"] = sum(r["fell"] is not None and r["fell"] < r["onset"][1] for r in ok); out[b]["verdict"] = verdict(out[b]["methods"][W]); print(b, out[b]["episodes"], "episodes", out[b]["verdict"])
        for h in "ABCD": t = out[b]["methods"][h]; print("  ", h, {k: (t[k]["k"], t[k]["n"]) for k in ("confirmed", "H1", "H1_all_joints", "new", "new_body", "new_world", "H3", "H5")}, "ratio", t["ratio"]["before"], t["ratio"]["median"], "forget", t["forget"]["mean"], "seq", {k: (t["seq"][k]["k"], t["seq"][k]["n"]) for k in ("b", "a_again", "both", "b_again")})
    json.dump(out, open(os.path.join(K.RES, "summary_test.json"), "w"), indent=1, default=float)
