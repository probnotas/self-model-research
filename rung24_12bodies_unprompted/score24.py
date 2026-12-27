"""Rung 24 scoring, written before the test. SIMULATION ONLY. Rules are in PREREG.md, "Scoring"."""
import numpy as np
import core24 as C
from core24 import D, P


def ask_time(v, end):
    k = P.ask(v); return None if k is None else float(end[k])


def outcome(b, r, p, cut, key="score"):
    """One episode -> dict(kind, ask, valid, right, false_repair)."""
    c, x = r["cond"], r[p]; end = x["end"]; body, world = C.is_body(b, c), C.is_world(b, c); long = c == "long"
    limit = np.inf if long else r["onset"] + D.span(c) + C.WIN + 1e-6
    use = end <= limit; t = ask_time(np.asarray(x[key])[use] > cut, end[use]); fell = r["fell"]
    early_fall = fell is not None and fell < r["onset"] and not long and c != "healthy"
    after = int(((end - C.WIN >= r["onset"]) & use).sum())                   # full checks after the change
    o = dict(cond=c, t=None if t is None else t - r["onset"], ask=t is not None, fell=fell is not None, after=after, early=t is not None and not long and c != "healthy" and t < r["onset"])
    if body: o.update(kind="body", valid=o["early"] or not early_fall, right=t is not None and t >= r["onset"], false=o["early"])
    elif world: o.update(kind="world", valid=o["ask"] or (not early_fall and after >= C.K), right=t is None, false=t is not None, prefall=early_fall)
    else: o.update(kind="load" if c == "load" else "long" if long else "normal", valid=o["ask"] or len(end) >= C.K, right=t is None, false=t is not None)
    return o


def summary(b, rows, cut, notice=None, key="score"):
    out = dict(body=b, cut=cut)
    for p in P.PROFILES:
        O = [outcome(b, r, p, cut, key) for r in rows]; core = [o for o in O if o["cond"] not in ("weak8", "obst2")]; per = {}
        for c in dict.fromkeys(o["cond"] for o in O):
            x = [o for o in O if o["cond"] == c]; v = [o for o in x if o["valid"]]; ok = [o["t"] if o["ask"] and not o["early"] else np.inf for o in v]
            md = float(np.median(ok)) if ok else np.inf
            per[c] = dict(n=len(x), counted=len(v), repair=sum(o["ask"] and not o["early"] for o in v), early=sum(o["early"] for o in v), falls=sum(o["fell"] for o in x), median_s=md if np.isfinite(md) else None)
        B = [o["right"] for o in core if o["kind"] == "body" and o["valid"]]; Wd = [o["right"] for o in core if o["kind"] == "world" and o["valid"]]
        W1 = [o["right"] for o in core if o["kind"] == "world" and not o["prefall"]]
        F = [o["false"] for o in core if o["kind"] in ("world", "normal") and o["valid"]]
        bal = lambda b_, w_: float((np.mean(b_) + np.mean(w_)) / 2) if b_ and w_ else None
        L = [r for r in rows if r["cond"] == "long"]
        s = dict(per=per, accuracy=bal(B, Wd), accuracy_stage1_rule=bal(B, W1), body=[sum(B), len(B)], world_right=[sum(Wd), len(Wd)], false=[sum(F), len(F)], rate=float(np.mean(F)) if F else None,
                 body_ok=[int(x) for x in B], world_ok=[int(x) for x in Wd], long_false=sum(o["false"] for o in O if o["kind"] == "long"),
                 long_hours=float(sum(min(r["fell"] or 600.0, 600.0) for r in L) / 3600))
        if notice is not None:
            nb = nw = 0; nz = []; j = lambda r: r["names"].index("size")
            for r, o in zip(rows, O):
                if not o["valid"] or o["cond"] in ("weak8", "obst2", "long", "load") or not len(r[p]["X"]): continue
                e = r[p]["end"]; k = P.ask(r[p]["X"][:, j(r)] > notice); t = None if k is None else e[k] - r["onset"]
                nz.append((o["kind"], t is not None and (o["kind"] == "normal" or t >= 0), o["false"]))
            s["noticed"] = {k: [sum(z[1] for z in nz if z[0] == k), sum(z[0] == k for z in nz)] for k in ("body", "world", "normal")}
            s["world_noticed_and_called_body"] = sum(z[1] and z[2] for z in nz if z[0] == "world")
            s["naive_accuracy"] = bal([z[1] for z in nz if z[0] == "body"], [not z[1] for z in nz if z[0] == "world"])
        out[p] = s
    return out


def show(b, tag, S):
    for p in P.PROFILES:
        s = S[p]; f = lambda x: "-" if x is None else f"{100 * x:.1f}%"
        print(f"  {b} {tag} {p}: acc {f(s['accuracy'])} (Stage 1 rule {f(s['accuracy_stage1_rule'])}) body {s['body']} world right {s['world_right']} false {s['false']} | " +
              ", ".join(f"{c} {v['repair']}/{v['counted']}" + (f" early {v['early']}" if v["early"] else "") + (f" fell {v['falls']}" if v["falls"] else "") for c, v in s["per"].items()) +
              (f" | long {s['long_false']} in {s['long_hours']:.1f} h" if s["long_hours"] else ""), flush=True)
