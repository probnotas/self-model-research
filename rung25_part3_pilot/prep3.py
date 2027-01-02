"""Stored healthy data for replay, from training seeds: 40 healthy runs of 120 s, half without added errors and half moderate. SIMULATION ONLY.  python prep3.py BODY"""
import pickle, sys, os
import numpy as np
import core3 as K
b = sys.argv[1]; r = np.random.default_rng(0); A = None
for i in range(40):
    ep = K.episode("replay", b, "healthy", i); q = K.readings(ep, ["grounded", "moderate"][i % 2])[2]; s = K.Stream(b, q, ep["seed"]); w = np.sort(r.choice(np.flatnonzero(s.t >= 20), 1000, False)); d = s.data(w); A = A or [([], []) for _ in d]
    for (X, Y), (x, y) in zip(A, d): X.append(x.astype(np.float32)); Y.append(y.astype(np.float32))
    if i == 0:                                            # the cached streams must reproduce the frozen pipeline exactly
        m = K.clf_of(b); X0, end, *_ = K.Q.method(b, K.C.load(b), K.Q.normal(b), q, ep["seed"]); sc, e, R = K.checks(s, K.frozen(b), K.Q.WARM, m); print(b, "same scores as the frozen pipeline:", np.array_equal(sc, K.P.score(m, np.array(X0, np.float32).astype(float))), np.array_equal(e, end), len(e))
pickle.dump([(np.concatenate(X), np.concatenate(Y)) for X, Y in A], open(os.path.join(K.OUT, f"replay_{b}.pkl"), "wb")); print(b, [np.concatenate(X).shape for X, _ in A])
