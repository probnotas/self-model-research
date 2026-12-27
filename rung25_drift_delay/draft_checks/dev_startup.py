"""Development, training seeds: how well does the start-up check recover offset and delay?"""
import sys, time, numpy as np, core25 as Q, run24
from core25 import C, D, P, Signals
b, n = sys.argv[1], int(sys.argv[2]); M = C.load(b); dt = D.dt_of(b); st = run24.strength(b); t = time.time()
for i in range(480, 480 + n):
    sp = Q.spec("fit", b, "healthy", i, onset=(20, 21), after=1); o, _ = Q.simulate(sp, st)
    for L in Q.LEVELS:
        q, tr = Q.errors(o, sp["seed"], L, dt); s = Signals(q, sp["seed"], "grounded", dt); t1 = time.time(); off, d, di = Q.startup(s, M); e = off - tr["off"]
        print(f"{b:8s}{L:9s} delay {1e3*tr['delay']:5.1f} -> {1e3*d:5.1f} ms  imu {1e3*tr['imu']:5.1f} -> {1e3*di:5.1f}  offset rms {1e3*np.sqrt((tr['off']**2).mean()):5.1f} left {1e3*np.sqrt((e**2).mean()):5.1f} worst {1e3*np.abs(e).max():5.1f} mrad  {time.time()-t1:.1f}s", flush=True)
