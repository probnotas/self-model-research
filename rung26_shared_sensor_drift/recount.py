"""Independent recount from the saved test scores. Does not use score24.py or score26.py. SIMULATION ONLY."""
import json, pickle
import core25 as Q, core26 as K
D = Q.D; BODIES = ["g1", "g1_carry", "h1", "go1", "anymal", "ant", "panda", "wx250s", "so100", "iiwa14", "sawyer", "ur5e"]; ARMS = BODIES[6:]
RAMP = dict(creep=600.0, creep30=1800.0); extra = {}


def first(s, e, cut):
    run = 0
    for x, y in zip(s, e):
        run = run + 1 if x > cut else 0
        if run == 3: return float(y)
    return None


H1 = {"track": 0, "fixed": 0, "old": 0}; H3 = dict(H1); n1 = n3 = 0; checked = 0
for b in BODIES:
    clf = dict(pickle.load(open(f"out/clf_{b}.pkl", "rb")), old=pickle.load(open(f"../rung25_drift_delay/out/clf_{b}.pkl", "rb")))
    rows = pickle.load(open(f"out/rows_test_{b}.pkl", "rb")); ref = json.load(open(f"results/test_{b}.json"))
    assert all(r["seed"] >= 8000000 for r in rows) and len({r["seed"] for r in rows}) == len(rows)
    for v in ref["cuts"]:
        cut = clf[v]["cut"]; assert cut == ref["cuts"][v]
        for p, z in ref[v].items():
            ok = {"body": [], "world": []}; fal = [0, 0]; lf = 0; sp = {c: [0, 0] for c in ("long30", "creep", "creep30", "fast", "weak0")}; times = []
            for r in rows:
                c = r["cond"]
                if c == "load" or p not in r or v not in r[p]: continue
                x = r[p][v]; s, e = x["score"], x["end"]; on, fell = r["onset"], r["fell_by"][p]
                assert fell is None or not len(e) or e[-1] <= fell + 1e-6, (b, p, r["seed"], "a verdict after the fall")
                if c == "weak0":
                    if len(e) >= 3: sp[c][1] += 1; sp[c][0] += first(s[e <= 120], e[e <= 120], cut) is not None
                    continue
                if c in ("long", "long30", "fast"):
                    t = first(s, e, cut)
                    if c == "long": lf += t is not None
                    else: sp[c][0] += t is not None; sp[c][1] += 1
                    if t is not None: times.append((c, r["seed"], round(t)))
                    continue
                if c in RAMP:
                    t = first(s, e, cut); sp[c][1] += 1; hit = t is not None and on <= t <= on + RAMP[c] + 30 + .5; sp[c][0] += hit; continue
                k = e <= on + D.span(c) + 10 + 1e-6; t = first(s[k], e[k], cut); pre = fell is not None and fell < on and c != "healthy"
                if c == "healthy":
                    if t is not None or k.sum() >= 3: fal[0] += t is not None; fal[1] += 1
                elif c.split("_")[0] in ("weak", "damp", "stick"):
                    if (t is not None and t < on) or not pre: ok["body"].append(t is not None and t >= on)
                elif t is not None or (not pre and (e[k] - 10 >= on).sum() >= 3): ok["world"].append(t is None); fal[0] += t is not None; fal[1] += 1
            got = [[sum(ok["body"]), len(ok["body"])], [sum(ok["world"]), len(ok["world"])], fal, lf]
            assert got == [z["body"], z["world_right"], z["false"], z["long_false"]], (b, v, p, got, z["body"], z["world_right"], z["false"], z["long_false"])
            for c, q in z["special"].items():
                w = [q["caught"], q["counted"]] if c == "weak0" else [q["caught"], q["n"]] if c in RAMP else [q["false"], q["n"]]
                assert sp[c] == w, (b, v, p, c, sp[c], w)
            acc = (sum(ok["body"]) / len(ok["body"]) + sum(ok["world"]) / len(ok["world"])) / 2; assert abs(acc - z["accuracy"]) < 1e-12
            extra[f"{b}/{v}/{p}"] = times; checked += 1
            if p == "sep_harsh" and b in ARMS: H1[v] += lf; H3[v] += sp["creep"][0]
print(f"recount matches the scorer on {checked} body/method/level sets"); print("arms, separate, harsh: long false of 108", H1, "| 10 min faults caught of 120", H3)
json.dump(extra, open("results/false_repair_times.json", "w"), indent=0)
for p in ("sep_harsh", "sh_harsh"):
    for v in ("track", "fixed"):
        for c in ("long30", "fast"): print(v, p, c, {b: [t for k, _, t in extra[f"{b}/{v}/{p}"] if k == c] for b in BODIES if f"{b}/{v}/{p}" in extra})
