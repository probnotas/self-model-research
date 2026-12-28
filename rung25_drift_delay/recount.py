"""Independent recount from the saved scores, not using score24.py."""
import pickle, sys, json, numpy as np
import core25 as Q; D = Q.D
tot = {}
for b in D.BODIES:
    cut = pickle.load(open(f"out/clf_{b}.pkl", "rb"))["cut"]; rows = pickle.load(open(f"out/rows_test_{b}.pkl", "rb")); assert all(r["seed"] >= 7000000 for r in rows) and len({r["seed"] for r in rows}) == len(rows)
    ref = json.load(open(f"results/test_{b}.json"))
    for L in Q.LEVELS:
        ok = {"body": [], "world": []}; fal = [0, 0]; lf = 0
        for r in rows:
            c = r["cond"]
            if c in ("weak0", "load"): continue
            s, e = r[L]["score"], r[L]["end"]; on, fell = r["onset"], r["fell"]
            if c != "long": k = e <= on + D.span(c) + 10 + 1e-6; s, e = s[k], e[k]
            run = 0; t = None
            for x, y in zip(s, e):
                run = run + 1 if x > cut else 0
                if run == 3: t = y; break
            pre = fell is not None and fell < on and c != "healthy"
            if c == "long": lf += t is not None; continue
            if c == "healthy":
                if t is not None or len(e) >= 3: fal[0] += t is not None; fal[1] += 1
            elif c.split("_")[0] in ("weak", "damp", "stick"):
                if (t is not None and t < on) or not pre: ok["body"].append(t is not None and t >= on)
            elif t is not None or (not pre and (e - 10 >= on).sum() >= 3): ok["world"].append(t is None); fal[0] += t is not None; fal[1] += 1
        z = ref[L]; same = [sum(ok["body"]), len(ok["body"])] == z["body"] and [sum(ok["world"]), len(ok["world"])] == z["world_right"] and fal == z["false"] and lf == z["long_false"]
        assert same, (b, L, ok["body"].count(True), len(ok["body"]), sum(ok["world"]), len(ok["world"]), fal, lf, z["body"], z["world_right"], z["false"], z["long_false"])
        a = tot.setdefault(L, [0] * 7); 
        for i, v in enumerate([sum(ok["body"]), len(ok["body"]), sum(ok["world"]), len(ok["world"]), *fal, lf]): a[i] += v
print("recount matches on all bodies and levels", tot)
