"""Settings sweep. TRAINING SEEDS ONLY. Only the first update of each episode: recovery, forgetting, re-flags until the next event.   python sweep3.py TAG BODY lo:hi 'NAME=HOW{json}' ..."""
import json, os, pickle, sys, time
import numpy as np
import core3 as K, run3
from core3 import D, P, Q


def one(a):
    ep, cfg = a; b = ep["body"]; o, g, q = K.readings(ep, "moderate"); st = K.Stream(b, q, ep["seed"]); clf = K.clf_of(b); sc, e, R0 = K.checks(st, K.frozen(b), Q.WARM, clf); k = P.ask(sc > clf["cut"]); dt = st.dt; on = [x["tc"] * dt for x in ep["ev"]]
    out = dict(i=ep["i"], ev=[x["c"] + str(x["joint"]) for x in ep["ev"]], r={})
    if k is None or e[k] < on[0] or e[k] > on[0] + 161: return dict(out, skip=True)
    for nm, (how, S) in cfg.items():
        S = dict(K.SET, **S); ts = e[k] + S["wait"]; tu = ts + S["window"] + S["gap"]
        if tu > on[1] - 60: continue
        t = time.time(); nets = st.learn(K.frozen(b), ts, how, ep["seed"], dict(S, lam=1.0)); t = time.time() - t; cal = nets[0].cal
        for lam in (S["lam"] if isinstance(S["lam"], list) else [S["lam"]]):
            if cal is not None: nets[0].cal = cal * lam
            m = run3.measure(ep, st, [dict(request=float(e[k]))], [(0, K.frozen(b)), (tu, nets)], how)[0]
            if "faulty" not in m: continue
            s2, e2, _ = K.checks(st, nets, tu, clf); u = e2 <= on[1]; v = s2[u] > clf["cut"]; out["r"][f"{nm}/{lam}"] = dict(faulty=m["faulty"], all=m["all"], forget=m["forget"]["unaffected"], reflag=P.ask(v) is not None, above=float(v.mean()), score=float(np.median(s2[u])), sec=t, frozen=m["faulty_frozen"])
    return out


if __name__ == "__main__":
    from multiprocessing import get_context
    tag, b, r = sys.argv[1:4]; lo, hi = map(int, r.split(":")); cfg = {}
    for x in sys.argv[4:]: nm, v = x.split("=", 1); cfg[nm] = (v[0], json.loads(v[1:] or "{}"))
    with get_context("spawn").Pool(int(os.environ.get("WORKERS", "3"))) as p: rows = list(p.imap_unordered(one, [(K.episode("train", b, "single", i), cfg) for i in range(lo, hi)]))
    rows.sort(key=lambda r: r["i"]); pickle.dump((cfg, rows), open(f"out/sweep_{tag}_{b}.pkl", "wb")); print(b, tag, "skipped", sum("skip" in r for r in rows))
    for nm in dict.fromkeys(k for r in rows for k in r['r']):
        x = [r["r"][nm] for r in rows if nm in r["r"]]; g = lambda k: np.array([z[k] for z in x])
        print(f"{nm:>18}: n {len(x)} recovered {int((g('faulty') <= 1.25).sum())} faulty med {np.median(g('faulty')):.2f} all med {np.median(g('all')):.2f} forget mean {100 * g('forget').mean():.1f}% max {100 * g('forget').max():.0f}% reflag {int(g('reflag').sum())} checks above cut {g('above').mean():.2f} sec {g('sec').mean():.0f} |", " ".join(f"{r['ev'][0]}:{r['r'][nm]['faulty']:.2f}{'*' if r['r'][nm]['reflag'] else ''}" for r in rows if nm in r["r"]), flush=True)
