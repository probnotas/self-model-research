"""Shared set-up, checked before use. SIMULATION ONLY.  python zero_check.py BODY
1. With zero error the shared set-up gives bit-identical runs.  2. With real error the servo ends up off by that error."""
import json, os, sys, time
import numpy as np
import core26 as K, run25
from core26 import D, Q
b = sys.argv[1]; dt = D.dt_of(b); st = run25.strength(b); same, n, off, t0 = True, 0, [], time.time()
for c in D.conds(b):
    sp = K.spec("fit", b, c, 480, onset=(6, 8), after=6); T, J = sp["T"], D.body(b).n
    o, g = K.simulate(sp, st); z, h = K.simulate(sp, st, np.zeros((T, J)))
    same &= all(np.array_equal(np.asarray(o[k], np.float32), np.asarray(z[k], np.float32), equal_nan=True) for k in o) and all(np.array_equal(g[k], h[k], equal_nan=True) for k in g); n += 1
sp = K.spec("fit", b, "healthy", 481, onset=(20, 21), after=10); E = np.full((sp["T"], J), 0.02) * np.where(np.arange(J) % 2, 1, -1)
o, _ = K.simulate(sp, st); s, _ = K.simulate(sp, st, E); m = lambda x: np.nanmean((x["q"] - x["u"])[int(2 / dt):], 0)
r = float(np.median((m(s) - m(o)) / -E[0]))
out = dict(body=b, runs=n, identical_at_zero=bool(same), share_of_error_taken_by_servo=round(r, 3)); json.dump(out, open(os.path.join(K.RES, f"zero_{b}.json"), "w"), indent=1); print(out, f"{time.time() - t0:.0f} s", flush=True); assert same
