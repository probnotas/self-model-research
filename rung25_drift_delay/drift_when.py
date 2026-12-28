"""From the test runs, no new episodes: when do long harsh runs ask for a repair, and is it the runs with the largest drift?"""
import pickle, json, numpy as np
import core25 as Q; D, P = Q.D, Q.P; out = {}; T, big = [], []
for b in D.BODIES:
    cut = pickle.load(open(f"out/clf_{b}.pkl", "rb"))["cut"]; rows = [r for r in pickle.load(open(f"out/rows_test_{b}.pkl", "rb")) if r["cond"] == "long"]; t = []
    for r in rows:
        k = P.ask(r["harsh"]["score"] > cut); t.append(None if k is None else float(r["harsh"]["end"][k]))
        if not D.is_leg(b):
            nj = len(D.body(b).qa); g = np.random.default_rng([r["seed"], 2, 2500]); g.uniform(-1, 1, nj); T.append((b, t[-1], 10 * float(np.abs(g.uniform(-1, 1, nj)).max())))
    out[b] = [x for x in t if x is not None]
a = [t for _, t, _ in T if t is not None]; print({b: len(v) for b, v in out.items()}); print("arm asks by minute", np.histogram(a, bins=np.arange(0, 660, 60))[0], "first", min(a), "median", np.median(a))
y, z = [d for _, t, d in T if t is not None], [d for _, t, d in T if t is None]; print(f"largest joint drift, mrad per 10 min: asked {np.median(y):.1f}, quiet {np.median(z):.1f}")
json.dump(dict(asks=out, by_minute=np.histogram(a, bins=np.arange(0, 660, 60))[0].tolist(), max_drift_asked=float(np.median(y)), max_drift_quiet=float(np.median(z))), open("results/drift_when.json", "w"), indent=1)
