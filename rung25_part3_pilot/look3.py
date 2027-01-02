"""Prints training results. TRAINING SEEDS ONLY."""
import pickle, sys, os
import numpy as np
import score3 as Z, run3
for f in sys.argv[1:]:
    rows = run3.load(os.path.join("out", f"train_{f}.pkl")); print("==", f); Z.show(Z.summary(rows))
