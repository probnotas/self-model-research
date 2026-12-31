"""Rung 26 scoring, written before the test. SIMULATION ONLY. Core runs use Rung 24's rules unchanged (score24.py)."""
import numpy as np
import core26 as K
from core26 import C, D, P, Q
import score24
SPECIAL = ("long30", "creep", "creep30", "fast", "weak0")


def view(rows, p, v, score="score"):
    """Rows as score24 expects them, for one profile and one method."""
    return [dict({k: r[k] for k in ("seed", "body", "cond", "i", "joint", "T", "onset")}, fell=r["fell_by"][p], **{p: dict(end=r[p][v]["end"], score=r[p][v][score])}) for r in rows if p in r and v in r[p]]


def core(b, rows, p, v, cut):
    keep = P.PROFILES; P.PROFILES = [p]
    try: return score24.summary(b, view([r for r in rows if r["cond"] not in SPECIAL], p, v), cut)[p]
    finally: P.PROFILES = keep


def special(b, rows, p, v, cut):
    dt, out = D.dt_of(b), {}
    for c in SPECIAL:
        R = view([r for r in rows if r["cond"] == c], p, v)
        if not R: continue
        if c == "weak0":
            x = [r for r in R if len(r[p]["end"]) >= Q.K]; use = lambda r: r[p]["end"] <= 120
            out[c] = dict(caught=sum(P.ask(r[p]["score"][use(r)] > cut) is not None for r in x), counted=len(x), n=len(R)); continue
        t = [score24.ask_time(r[p]["score"] > cut, r[p]["end"]) for r in R]
        if c in K.CREEP:                                  # caught: first request between the onset and 30 s after the fault is complete
            T = [None if a is None else a - r["onset"] for a, r in zip(t, R)]; ok = [a for a in T if a is not None and a >= 0]
            out[c] = dict(caught=len(ok), n=len(R), early=sum(a is not None and a < 0 for a in T), fell=sum(r["fell"] is not None for r in R), median_s=float(np.median(ok)) if ok else None)
        else: out[c] = dict(false=sum(a is not None for a in t), n=len(R), hours=float(sum(r["T"] * dt if r["fell"] is None else r["fell"] for r in R) / 3600))
    return out


def summary(b, rows, cuts):
    out = dict(body=b, cuts=cuts)
    for v, cut in cuts.items():
        out[v] = {}
        for p in K.profs(b):
            if v == "old" and p not in K.HARD: continue
            out[v][p] = dict(core(b, rows, p, v, cut), special=special(b, rows, p, v, cut))
    return out


def show(b, tag, S):
    f = lambda x: "-" if x is None else f"{100 * x:.1f}%"
    for v in S["cuts"]:
        for p, s in S[v].items():
            print(f"  {b} {tag} {v}/{p}: acc {f(s['accuracy'])} body {s['body']} world right {s['world_right']} false {s['false']} long {s['long_false']} in {s['long_hours']:.1f} h | " + ", ".join(f"{c} {x['repair']}/{x['counted']}" + (f"+{x['early']}early" if x["early"] else "") for c, x in s["per"].items()) + " | " + str({c: tuple(None if a is None else round(a, 1) for a in x.values()) for c, x in s["special"].items()}), flush=True)
