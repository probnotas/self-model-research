"""Rung 12 Phase 2a: detector models and the fallback policy (training seeds only; no calibration or test data).

    python rung12/phase2_train.py          # SCALE=smoke for a tiny CPU check

Per body:
  1. Nominal walking episodes (Rung 11 walking policy, 20 s, action noise 0.05, seeds 3100000+): fit Rung 10's
     gain-inverse MLP (D0) and forward MLP (B2's tracking error) on upright transitions (rung10/signals.fit_mlp).
  2. Walking-state bank (seeds 3150000+, all five conditions, walking policy only): upright states, 50 per episode.
  3. Fallback policy: PPO "stand and hold balance" with domain randomization (fallback12.py).
Writes <OUT>/<body>/{model_gain,model_fwd,fallback_params}.pkl, bank.npz, phase2_train.json. SIMULATION ONLY.
"""
import json
import os
import pickle
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common12 as C  # noqa: E402
import fallback12 as FB  # noqa: E402

import jax  # noqa: E402
import numpy as np  # noqa: E402

TRAIN_S = 20.0 if C.FULL else 4.0
BANK_PER_EP = 50 if C.FULL else 10


def models(body, env, walk):
    pg, pf = os.path.join(C.out_dir(body), "model_gain.pkl"), os.path.join(C.out_dir(body), "model_fwd.pkl")
    if os.path.exists(pg) and os.path.exists(pf):
        return pickle.load(open(pg, "rb")), pickle.load(open(pf, "rb")), {}
    roll = C.C11.make_sched_rollout(env, walk, body)
    T = C.steps(body, TRAIN_S)
    seeds = [C.seed_of(body, "train", i) for i in range(C.N["train"])]
    sch = C.C11.stack([C.C11.blank_schedule(env, T)] * len(seeds))
    outs = []
    for b in range(0, len(seeds), 128):
        r = roll(jax.numpy.stack([jax.random.PRNGKey(s) for s in seeds[b:b + 128]]), {k: v[b:b + 128] for k, v in sch.items()})
        outs.append([np.asarray(x) for x in r])
    S, Bm, A, Z, UP, F = [np.concatenate([o[i] for o in outs]) for i in range(6)]
    ff = C.first_true(F)
    keep = [np.arange(0, (f if f >= 0 else S.shape[1]) - 1) for f in ff]
    pick = lambda X, off: np.concatenate([X[i, k + off] for i, k in enumerate(keep)])
    s, bm, a, s2 = pick(S, 0), pick(Bm, 0), pick(A, 0), pick(S, 1)
    gain = C.SIG.fit_mlp(np.concatenate([s, bm, s2], 1), a - bm, 0, "gain-inverse")
    fwd = C.SIG.fit_mlp(np.concatenate([s, a], 1), s2 - s, 0, "forward")
    fwd["state_std"] = s.std(0) + 1e-6
    pickle.dump(gain, open(pg, "wb")); pickle.dump(fwd, open(pf, "wb"))
    return gain, fwd, dict(train_episodes=len(seeds), train_fell=int((ff >= 0).sum()), transitions=int(len(s)))


def bank(body, env, walk, gain, fwd):
    path = os.path.join(C.out_dir(body), "bank.npz")
    if os.path.exists(path):
        d = np.load(path)
        return d["q"], d["qd"], {}
    sp = C.specs(body, "bank", env)
    roll = C.make_rollout(body, env, walk, walk, gain, fwd, "B0", record_state=True)
    res = C.simulate(roll, [jax.random.PRNGKey(e["seed"]) for e in sp], C.event_arrays(body, env, sp),
                     C.DEFAULT_DET(C.group_matrix(body).shape[0]), batch=64)
    ff = C.first_true(res["fell"])
    rng = np.random.default_rng(C.SEEDS["bank"])
    Q, QD = [], []
    for i in range(len(sp)):
        end = ff[i] if ff[i] >= 0 else res["q"].shape[1]
        ok = np.arange(0, max(end - 1, 0))
        ok = ok[np.isfinite(res["q"][i, ok]).all(-1) & np.isfinite(res["qd"][i, ok]).all(-1)]
        if len(ok) == 0:
            continue
        idx = rng.choice(ok, min(BANK_PER_EP, len(ok)), replace=False)
        Q.append(res["q"][i, idx]); QD.append(res["qd"][i, idx])
    q, qd = np.concatenate(Q).astype(np.float32), np.concatenate(QD).astype(np.float32)
    np.savez_compressed(path, q=q, qd=qd)
    return q, qd, dict(bank_episodes=len(sp), bank_fell=int((ff >= 0).sum()), bank_states=int(len(q)))


def main():
    t_all = time.time()
    log = dict(scale=C.SCALE, device=str(jax.devices()[0]), bodies={})
    for body in C.BODIES:
        t0 = time.time()
        env = C.make_env(body)
        walk = C.load_policy(env, C.walk_policy_path(body))
        gain, fwd, lm = models(body, env, walk)
        print(f"  {body}: detector models ready {lm}", flush=True)
        q, qd, lb = bank(body, env, walk, gain, fwd)
        print(f"  {body}: walking-state bank {len(q)} states {lb}", flush=True)
        rep = FB.train(body, q, qd)
        log["bodies"][body] = dict(models=lm, bank=lb, fallback=dict(final=rep["curve"][-1] if rep.get("curve") else None,
                                                                     train_seconds=rep.get("train_seconds")),
                                   seconds=time.time() - t0)
    log["total_seconds"] = time.time() - t_all
    prev = C.load_json(os.path.join(C.OUT, "phase2_train.json"), {})
    prev.update(log)
    json.dump(prev, open(os.path.join(C.OUT, "phase2_train.json"), "w"), indent=1)
    print("PHASE 2a done")


if __name__ == "__main__":
    main()
