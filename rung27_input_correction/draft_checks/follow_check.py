"""The one-second loop without feeding back must be Rung 26's following; with it, changing later readings must not change earlier corrections. Training seeds. SIMULATION ONLY."""
import os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, ".."))
import numpy as np
import core27 as V
from core27 import D, K, P, Q, Signals
import run24
for b in sys.argv[1:]:
    dt = D.dt_of(b); M = K.load(b); sp = K.spec("dev", b, "healthy", 499, onset=(60, 61), after=30); o, _ = K.simulate(sp, run24.strength(b)); q, _ = K.readings(o, sp, "sep_harsh".split("_")[1]); s = Signals(q, sp["seed"], "grounded", dt); z = Q.corrected(s, *K.startup(s, M))
    w0 = int(Q.WARM / dt); R = P.residuals(z, M["est"], M["sm"]); e0 = R["e"][0]; R["r"] = R["r"] - R["r"][:w0 - e0].mean(0); f = K.follow(R, dt); a = V.follow_input(z, M, feed=False)
    t = time.time(); c = V.follow_input(z, M); t = time.time() - t; h = int(60 / dt); z2 = Q.corrected(s, np.zeros(z["q"].shape[1]), 0, 0); z2._d = {k: np.array(v) for k, v in z._d.items()}; z2._d["q"][h:] += .05; c2 = V.follow_input(z2, M)
    print(b, f"against Rung 26's following, biggest gap {1e3 * np.abs(a[e0:] - f).max():.3f} mrad (limit allows 0.025 per s)", "| past only:", bool(np.array_equal(c[:h], c2[:h])) and not np.array_equal(c[h:], c2[h:]), f"| {len(c) * dt:.0f} s of data in {t:.1f} s", flush=True)
