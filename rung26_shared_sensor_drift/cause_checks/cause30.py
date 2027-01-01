"""Why do arms give false repair requests in 30-minute normal runs? TRAINING SEEDS ONLY (7,620,000 range, run numbers 10 up, never used before). Exploratory, no bar. SIMULATION ONLY.
Arms, separate set-up, harsh. Each simulated run is read five ways; models, normal ranges, classifier and cutoff are Rung 26's, frozen:
  full     the drift as in the test
  none     the same run with the drift taken out (offset, delay and jitter kept)
  hold     the drift stops after 15 minutes and stays where it is: size without speed
  output   the drift reaches only the reading being forecast, not the readings the self-model forecasts from
  input    the drift reaches only the readings the self-model forecasts from
With SPLIT=1 the ways are instead: full, still (only joints that never move drift), moving (only the other joints drift)
The start-up check is done once, on the full readings, and shared by all five."""
import os, pickle, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, ".."))
import numpy as np
import core26 as K
from core26 import D, P, Q, Signals
WAYS = ["full", "none", "hold", "output", "input"]; HOLD = 900.0
if os.environ.get("SPLIT") == "1": WAYS = ["full", "still", "moving"]


def one(a):
    b, i, st = a; sp = K.spec("dev", b, "long30", i); dt = D.dt_of(b); M = K.load(b); fp = K.normal(b)["track"]; n = D.body(b).n
    clf = pickle.load(open(os.path.join(K.OUT, f"clf_{b}.pkl"), "rb"))["track"]
    o, _ = K.simulate(sp, st); q, _ = Q.errors(o, sp["seed"], "harsh", dt); E = K.error_path(sp["seed"], "harsh", n, dt, len(q["q"])); dr = E - E[0]; h = int(HOLD / dt)
    paths = dict(full=dr, none=0 * dr, hold=np.concatenate([dr[:h], np.repeat(dr[h:h + 1], len(dr) - h, 0)])); cal = None; R = {}
    if "still" in WAYS: paths = dict(full=dr, still=dr * M["still"], moving=dr * ~M["still"])
    for w, d in paths.items():
        s = Signals({k: (v - dr + d if k == "q" else v.copy()) for k, v in q.items()}, sp["seed"], "grounded", dt)
        if cal is None: cal = K.startup(s, M)
        R[w] = fp.prepare(Q.corrected(s, *cal), M["est"], M["sm"], int(Q.WARM / dt))
    e = R["full"]["e"]
    if "output" in WAYS: R["output"] = dict(R["none"], r=R["none"]["r"].copy()); R["output"]["r"][:, :n] += dr[e]; R["input"] = dict(R["full"], r=R["full"]["r"].copy()); R["input"]["r"][:, :n] -= dr[e]
    k = int(Q.WARM / dt) - e[0]; xs = np.asarray(M["sm"]["n"]["xs"])[7 * n:8 * n]; out = dict(body=b, i=i, seed=sp["seed"], dr=dr[-1] / 30, xs=xs, still=M["still"], cut=clf["cut"])
    for w in WAYS:
        r = R[w]["r"] - R[w]["r"][:k].mean(0); T = dict(R[w], r=r.copy()); f = K.follow(T, dt); T["r"][:, :n] -= f; X, end, sd, mu = [], [], [], []
        for x in K.starts(T, fp.W, dt):
            F = Q.features(T, x, fp); X.append(list(F.values())); end.append((x + e[0] + fp.W) * dt); z = T["r"][x:x + fp.W, :n]; sd.append(z.std(0)); mu.append(z.mean(0))
        X = np.array(X, np.float32); out[w] = dict(X=X, end=np.array(end), score=P.score(clf, X.astype(float)), sd=np.array(sd, np.float32), mu=np.array(mu, np.float32), follow=f[::int(60 / dt)]); out["names"] = list(F)
    if i == 10:                                            # the shortcut above must be the real method
        q0, _ = K.readings(o, sp, "harsh"); F, *_ = K.method(b, M, {"track": K.normal(b)["track"]}, q0, sp["seed"]); out["same"] = bool(np.array_equal(np.array(F["track"][0], np.float32), out["full"]["X"]))
    return out


if __name__ == "__main__":
    import run24
    from multiprocessing import get_context
    N = int(sys.argv[1]); B = sys.argv[2:]; t0 = time.time(); J = [(b, i, run24.strength(b)) for b in B for i in range(10, 10 + N)]
    with get_context("spawn").Pool(int(os.environ.get("WORKERS", "4"))) as p:
        rows = []
        for r in p.imap_unordered(one, J):
            rows.append(r); a = {w: (lambda k: None if k is None else round(float(r[w]["end"][k])))(P.ask(r[w]["score"] > r["cut"])) for w in WAYS}
            print(r["body"], r["i"], a, "same as the method:" + str(r["same"]) if "same" in r else "", f"{time.time() - t0:.0f} s", flush=True)
    pickle.dump(rows, open(os.path.join(K.OUT, f"cause30{'_split' if 'still' in WAYS else ''}_{'_'.join(B)}_{N}.pkl"), "wb"))
