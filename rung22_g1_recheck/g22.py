"""Rung 22: keep checking before asking for a repair. SIMULATION ONLY. See PREREG.md. Policy, self-models, detector C and
classifier are all frozen from Rung 21; the only new part is the 3-in-a-row rule. Reuses Rung 21's code.

    python g22.py repro    # Rung 21's saved test walks: this code must give Rung 21's triggers and decisions
    python g22.py test     # new test seeds, simulated once (saved): grounded profile first, then stress
"""
import glob, inspect, json, math, os, re, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "rung21_g1_grounded"))
import g21 as X  # noqa: E402
M, D, G, R20, jax, jnp = X.M, X.D, X.G, X.R20, X.jax, X.jnp
RES = os.path.join(HERE, "results" if G.FULL else "results_smoke")
os.makedirs(RES, exist_ok=True)
TAG, BASE = ("r22", 2500000) if G.FULL else ("r22_smoke", 2600000)
BATCH = 112                                   # same in the smoke test, so the compiled rollout is reused
RULE, RULES = 3, (1, 2, 3, 4, 6)              # body verdicts in a row; 3 is the preregistered rule
EVERY, WIN = 250, 500                         # a 10 s window every 5 s
T21 = json.load(open(os.path.join(HERE, "..", "rung21_g1_grounded", "results", "train21.json")))
SET = {p: T21["cells"][f"{p}|C"]["chosen"] for p in X.PROFILES}
SCALE, H = np.array(T21["scales"]["25"]), 25
REF = D.REFS["long"]
assert T21["primary"] == "C" and X.NAMES == ["share", "asym", "acc_persist", "acc_consist"]

BODY, WORLD = X.BODY, X.WORLD
NEW = dict(fric_one=("fric_local", 0.25), push_hi=("force_local", 0.15), floor_half=("fric_global", 0.5),
           weak_mild=("weak", 0.8), damp_mild=("damp", 4))
NEW_WORLD, NEW_BODY = ["fric_one", "push_hi", "floor_half"], ["weak_mild", "damp_mild"]
CONDS = X.CONDS + list(NEW)
COUNT = {c: 30 for c in CONDS} | dict(healthy=120, force_local=60)
if not G.FULL:
    COUNT = {c: 2 for c in CONDS}
X.SPAN.update({c: 3500 for c in NEW})          # new types are sudden: triggers up to 70 s after onset, as in Rung 21


def save(name, obj):
    json.dump(obj, open(os.path.join(RES, name), "w"), indent=1)


# ------------------------------------------------------------------ specs and rollouts
def spec(c, i):
    seed = BASE + 1000 * CONDS.index(c) + i
    r = np.random.default_rng(seed)
    return dict(seed=seed, cond=c, i=i, tc=int(round(r.uniform(*G.TC_S) / G.DT)), leg=int(r.integers(0, 2)),
                fang=float(r.uniform(0, 2 * np.pi)))


def specs_of(k):
    return [spec(c, i) for c in CONDS if X.klass(c) == k for i in range(COUNT[c])]


def ev_of(sp):
    b, s = NEW.get(sp["cond"], (X.base(sp["cond"]), None))
    ev = G.ev_arrays([dict(sp, cond=b)], False, {b: D.STRENGTH.get(b) if s is None else s})
    ev["ramp"] = jnp.asarray([X.RAMPS.get(sp["cond"][-2:], 0)], jnp.float32)
    ev["fmask"] = jnp.asarray([[sp["cond"] != "fric_one" or f == sp["leg"] for f in (0, 1)]])
    return ev


def make_rollout():
    """Rung 18d's rollout with one change: a patch can be limited to one foot (all feet for every earlier type)."""
    src, old = inspect.getsource(D.make_rollout), "jnp.where(local & feet_in,"
    assert src.count(old) == 1
    ns = dict(vars(D))
    exec(src.replace(old, 'jnp.where(local & feet_in & ev["fmask"],'), ns)
    return ns["make_rollout"](False)


_ROLL = {}


def simulate(specs, k):
    G.T = X.T_OF[k]
    if k not in _ROLL:
        _ROLL[k] = make_rollout()
    padded = specs + [specs[-1]] * ((-len(specs)) % BATCH)
    evs = [ev_of(sp) for sp in padded]
    ev = {q: jnp.concatenate([e[q] for e in evs]) for q in evs[0]}
    keys = jnp.stack([jax.random.PRNGKey(sp["seed"]) for sp in padded])
    out = []
    for b in range(0, len(padded), BATCH):
        o = _ROLL[k](keys[b:b + BATCH], {q: v[b:b + BATCH] for q, v in ev.items()})
        out.append({q: np.asarray(o[q]) for q in ("s", "s2", "a", "fell", "feet_in")})
        print(f"    {k} batch {b // BATCH + 1}/{len(padded) // BATCH}", flush=True)
    rec = {q: np.concatenate([o[q] for o in out])[:len(specs)] for q in out[0]}
    rec["s"], rec["s2"], rec["a"] = (rec[q].astype(np.float32) for q in ("s", "s2", "a"))
    assert rec["s"].shape[1] == X.T_OF[k]
    assert all(np.isfinite(rec["s"][i][~rec["fell"][i]]).all() for i in range(len(specs))), "non-finite rollout"
    return rec


# ------------------------------------------------------------------ detector, repeated classifier
def logit(leg, acc):
    """Rung 20's frozen no-foot-slip classifier on one 10 s window of self-model errors."""
    r = np.log(leg.mean(0) / np.array(REF["legB0"]))
    a = acc - np.array(REF["acc_mean"])
    m = a.mean(0)
    f = np.array([np.abs(r).max() / np.abs(r).sum(), abs(r[0] - r[1]), np.log(np.linalg.norm(m)),
                  np.linalg.norm(m) / np.linalg.norm(a, axis=-1).mean()])
    return float(G.apply_logistic(X.CLF, f[None])[0])


def rows_of(rec, specs, profile, mods):
    nrec = X.add_noise(rec, specs, profile)
    ch, legs = SET[profile], G.setup()["legs"]
    trig = X.first_cross(D.cusum(M.fast_errors(nrec, H, SCALE), ch["d"]), specs, ch["h"])
    Tn, out = nrec["fell"].shape[1], []
    for i, sp in enumerate(specs):
        t, dead = int(trig[i]), sp["tc"] + X.SPAN[sp["cond"]]
        fell = np.flatnonzero(nrec["fell"][i])
        fa = int(fell[0]) if len(fell) else None
        seq = []
        if t >= 0:
            S, S2, A = np.nan_to_num(nrec["s"][i]), np.nan_to_num(nrec["s2"][i]), nrec["a"][i]
            b = mods[0](np.concatenate([S, S2], -1)) - A
            leg = np.stack([np.linalg.norm(b[:, g], axis=-1) for g in legs], -1)
            acc = ((S2 - S) - mods[1](np.concatenate([S, A], -1)))[:, G.LINV] / G.DT
            last = min((Tn if fa is None else fa) - WIN, dead)
            seq = [logit(leg[q:q + WIN], acc[q:q + WIN]) for q in range(t, last + 1, EVERY)]
            assert np.isfinite(seq).all()
        out.append(dict(seed=sp["seed"], cond=sp["cond"], i=sp["i"], leg=sp["leg"], tc=sp["tc"], fang=sp.get("fang"), trigger=t,
                        detected=t >= 0, deadline=dead, fell_at=fa, logits=seq,
                        foot_on_patch=[float(x) for x in rec["feet_in"][i].mean(0)] if "feet_in" in rec else None))
    return out


# ------------------------------------------------------------------ scoring (needs only the saved rows)
def ask(r, K):
    """Check at which a repair is requested: K body verdicts in a row. K = 0 is Rung 21's rule: only the first counts."""
    s = r["logits"]
    if K == 0:
        return 0 if s and s[0] > 0 else None
    run = 0
    for j, l in enumerate(s):
        run = run + 1 if l > 0 else 0
        if run >= K:
            return j
    return None


def rate(x):
    x = np.asarray(x, bool)
    return dict(k=int(x.sum()), n=len(x), rate=float(x.mean()), boot95=D.boot_ci(x), wilson95=M.wilson(int(x.sum()), len(x)))


def med(v):
    m = float(np.median(v)) if len(v) else np.inf
    return m if np.isfinite(m) else None


def summarize(rows, K):
    a = {r["seed"]: ask(r, K) for r in rows}
    hit = lambda r: a[r["seed"]] is not None
    sel = lambda cs: [r for r in rows if r["cond"] in cs]
    nodec = lambda r: not hit(r) and r["fell_at"] is not None and r["fell_at"] < r["deadline"] + WIN
    when = lambda r: (r["trigger"] - r["tc"]) * G.DT + 10 + 5 * a[r["seed"]] if hit(r) else np.inf
    notice = lambda r: (r["trigger"] - r["tc"]) * G.DT if r["detected"] else np.inf
    per = {c: dict(n=len(sel([c])), detected=sum(r["detected"] for r in sel([c])), repair=sum(map(hit, sel([c]))),
                   no_decision_fell=sum(map(nodec, sel([c]))), falls=sum(r["fell_at"] is not None for r in sel([c])),
                   checks=sum(len(r["logits"]) for r in sel([c])), before_onset=sum(0 <= r["trigger"] < r["tc"] for r in sel([c])),
                   median_notice_s=med([notice(r) for r in sel([c])]), median_repair_s=med([when(r) for r in sel([c])]))
           for c in CONDS}
    chg = sel(BODY + WORLD)
    ok = [hit(r) == (r["cond"] in BODY) for r in chg]
    out = dict(body=rate([hit(r) for r in sel(BODY)]), world=rate([hit(r) for r in sel(WORLD)]),
               normal=rate([hit(r) for r in sel(["healthy"])]), weak_s=rate([hit(r) for r in sel(["weak_s"])]),
               new_world=rate([hit(r) for r in sel(NEW_WORLD)]), new_body=rate([hit(r) for r in sel(NEW_BODY)]),
               noticed_body=rate([r["detected"] for r in sel(BODY)]), normal_triggered=rate([r["detected"] for r in sel(["healthy"])]),
               accuracy=rate(ok), accuracy_fall_wrong=rate([o and not nodec(r) for o, r in zip(ok, chg)]),
               accuracy_fall_left_out=rate([o for o, r in zip(ok, chg) if not nodec(r)]), per_condition=per)
    return out


def paired(rows, cs):
    x = [(ask(r, RULE) is not None, ask(r, 0) is not None) for r in rows if r["cond"] in cs]
    b, c = sum(p and not q for p, q in x), sum(q and not p for p, q in x)
    n = b + c
    return dict(only_recheck=b, only_single=c, p=min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n) if n else 1.0)


def show(name, s):
    f = lambda d: f"{d['k']}/{d['n']}"
    print(f"  {name}: body {f(s['body'])}, world {f(s['world'])}, normal {f(s['normal'])}, weak 120 s {f(s['weak_s'])}, new world "
          f"{f(s['new_world'])}, mild body {f(s['new_body'])}, accuracy {f(s['accuracy'])} (falls wrong {f(s['accuracy_fall_wrong'])})", flush=True)


def check_seeds():
    bases = set()
    for p in glob.glob(os.path.join(HERE, "..", "rung1[789]*", "g1*.py")) + glob.glob(os.path.join(HERE, "..", "rung2[01]*", "g2*.py")):
        bases |= {int(x) for x in re.findall(r"\b(?:1[789]|2[0-9])\d{5}\b", open(p).read())}
    lo, hi = BASE, BASE + 1000 * len(CONDS) - 1
    bad = [b for b in bases if b <= hi and b + 14999 >= lo]
    assert 2300000 in bases and not bad, f"test seeds overlap {bad}"
    print(f"  seed check: test {lo} to {hi}, clear of {len(bases)} earlier bases (highest {max(bases)})", flush=True)


# ------------------------------------------------------------------ steps
def step_repro():
    """PREREG step 2: on Rung 21's saved walks this code must give Rung 21's triggers and first verdicts."""
    t0, mods, out = time.time(), R20.fast_models(), {}
    recs = {}
    for k in X.T_OF:
        z = np.load(os.path.join(G.OUT, f"r21_test_{k}.npz"))
        recs[k] = {q: z[q] for q in ("s", "s2", "a", "fell")}
    for p in X.PROFILES:
        old = json.load(open(os.path.join(HERE, "..", "rung21_g1_grounded", "results", f"rows_{p}_C.json")))
        new = []
        for k in X.T_OF:
            sp = [r for r in old if X.klass(r["cond"]) == k]
            new += list(zip(sp, rows_of(recs[k], sp, p, mods)))
        d = [abs(a["logit"] - b["logits"][0]) for a, b in new if a["logit"] is not None]
        out[p] = dict(n=len(new), trigger_mismatch=sum(a["trigger"] != b["trigger"] for a, b in new),
                      call_mismatch=sum((a["logit"] is not None and a["logit"] > 0) != (ask(b, 0) is not None) for a, b in new),
                      missing_mismatch=sum((a["logit"] is None) != (not b["logits"]) for a, b in new), max_logit_diff=max(d),
                      three_in_a_row={c: sum(ask(b, RULE) is not None for a, b in new if a["cond"] == c) for c in X.CONDS})
        print(f"  reproduction {p}: {out[p]}  [{time.time() - t0:.0f} s]", flush=True)
        assert len(new) == 420 and out[p]["call_mismatch"] == 0 and out[p]["trigger_mismatch"] == 0 and out[p]["missing_mismatch"] == 0
    save("repro22.json", out)
    print("RUNG22 REPRO done", flush=True)


def step_test():
    t0 = time.time()
    check_seeds()
    mods, sp, rec = R20.fast_models(), {k: specs_of(k) for k in X.T_OF}, {}
    for k in X.T_OF:
        path = os.path.join(G.OUT, f"{TAG}_test_{k}.npz")
        if os.path.exists(path):
            rec[k] = dict(np.load(path))
        else:
            rec[k] = simulate(sp[k], k)
            np.savez(path, **rec[k])
        assert len(rec[k]["s"]) == len(sp[k])
    print(f"  test rollouts: {({k: len(v) for k, v in sp.items()})}, falls "
          f"{sum(int(r['fell'].any(1).sum()) for r in rec.values())}, {time.time() - t0:.0f} s", flush=True)
    one = [(s, rec["short"]["feet_in"][i].any(0).tolist()) for i, s in enumerate(sp["short"]) if s["cond"] == "fric_one"]
    print(f"  one-foot strip: {len(one)} walks, both feet entered the corridor in {sum(all(f) for _, f in one)}; only foot 'leg' is slippery", flush=True)
    res, hyp = {}, {}
    for p in X.PROFILES:
        rows = [r for k in X.T_OF for r in rows_of(rec[k], sp[k], p, mods)]
        save(f"rows_{p}.json", rows)
        nm = float(np.mean([r["detected"] for r in rows if r["cond"] == "healthy"]))
        print(f"  {p}: detector fires on {nm:.3f} of normal test walks", flush=True)
        if nm > 0.30:
            res[p] = dict(stopped=True, normal_triggered=nm)
            print(f"  STOP RULE: {p} profile stopped", flush=True)
        else:
            res[p] = {("single" if K == 0 else f"K{K}"): summarize(rows, K) for K in (0,) + RULES}
            res[p]["paired_vs_single"] = {n: paired(rows, cs) for n, cs in dict(body=BODY, world=WORLD, new_world=NEW_WORLD, new_body=NEW_BODY).items()}
            for n in ("K3", "single", "K1", "K2", "K4", "K6"):
                show(f"{p} {n}" + (" (PRIMARY)" if n == "K3" else ""), res[p][n])
            s = res[p]["K3"]
            print("      " + "; ".join(f"{c} det {v['detected']}/{v['n']} repair {v['repair']} fell {v['no_decision_fell']} t {v['median_repair_s']}"
                                       for c, v in s["per_condition"].items()), flush=True)
            v = {q: s[q]["rate"] for q in ("body", "world", "normal", "weak_s", "new_world")}
            hyp.update(dict(G1=v["body"] >= 0.95, G2=v["world"] <= 0.05, G3=v["normal"] <= 0.05, G4=v["weak_s"] >= 0.80,
                            N1=v["new_world"] <= 0.10) if p == "grounded" else
                       dict(S1=v["body"] >= 0.90, S2=v["world"] <= 0.05, S3=v["normal"] <= 0.05))
        save("test22.json", dict(rule=RULE, results=res, hypotheses=hyp))
        print(f"  [{time.time() - t0:.0f} s]", flush=True)
    print(f"  hypotheses {hyp}", flush=True)
    print("RUNG22 TEST done", flush=True)


if __name__ == "__main__":
    dict(repro=step_repro, test=step_test)[sys.argv[1]]()
