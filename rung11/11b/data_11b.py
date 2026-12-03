"""Rung 11b Phase 1b: simulate pretraining data, dev and test lifetimes, probe sets, and the two gates.

    python rung11/11b/data_11b.py          # SCALE=smoke for a tiny CPU check

Per body writes <OUT>/<body>/:
  pretrain.npz              Rung 11's nominal pretraining episodes (same seeds), regenerated because the
                            replay strategy samples from them (the Rung 11 JEPA weights are reused as is)
  life_{dev,test}.npz/.json lifetimes with the calibrated sizes (reset on fall, body state persists)
  probe_{dev,test}.npz      per lifetime and body state: held-out event-free episodes (as Rung 11)
  gates_{dev,test}.npz      ungated = every valid transition; oracle = also drops [onset, onset + dur + 1 s]
                            of every push and delay (Rung 11's oracle rule). No learned gate in 11b.
  <OUT>/phase1b_log.json
SIMULATION ONLY.
"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common11b as B  # noqa: E402
C = B.C
sys.path.insert(0, B.R11)
import phase1_data as P1  # noqa: E402

import jax  # noqa: E402
import numpy as np  # noqa: E402

ORACLE_PAD_S = 1.0 if B.FULL else 0.3      # rung11/phase2_gates.py


def pad_sched(schs, T):
    out = []
    for s in schs:
        n = T - len(s["delay"])
        out.append({k: np.concatenate([v, (np.ones if k in ("gear", "mass", "damp", "stiff") else np.zeros)((n,) + v.shape[1:], v.dtype)])
                    for k, v in s.items()})
    return out


def main():
    t_all = time.time()
    sz = B.sizes()
    log = dict(scale=B.SCALE, device=str(jax.devices()[0]), sizes=sz, push_max=C.PUSH_MAX, delay_steps=C.DELAY_STEPS,
               delay_s=C.DELAY_S, seg_s=C.SEG_S, event_rate=C.EVENT_RATE, n=B.N, seeds=B.SEEDS, bodies={})
    for body in B.BODIES:
        t0 = time.time()
        env = B.make_env(body)
        pol = B.policy_fn(env, body)
        d = B.out_dir(body)
        roll = B.make_sched_rollout(env, pol, body)
        roll_r = B.make_sched_rollout(env, pol, body, reset_on_fall=True)
        bl = dict()
        T = B.steps(body, C.C10.T_SECONDS)
        seeds = [B.SEEDS["pretrain"] + i for i in range(C.N["pretrain"])]
        res = P1.simulate(roll, [jax.random.PRNGKey(s) for s in seeds], B.stack([B.blank_schedule(env, T)] * len(seeds)))
        P1.save(os.path.join(d, "pretrain.npz"), res)
        bl["pretrain_fell"] = int(res["fell"].any(1).sum())
        print(f"  {body} pretrain: {len(seeds)} episodes, {bl['pretrain_fell']} fell", flush=True)
        for split in ("dev", "test"):
            specs = [B.lifetime_spec(body, env, B.SEEDS[split] + i) for i in range(B.N[split])]
            Tm = max(s["T"] for s in specs)
            schs = pad_sched([B.lifetime_schedule(body, env, s, sz[body]) for s in specs], Tm)
            res = P1.simulate(roll_r, [jax.random.PRNGKey(s["seed"]) for s in specs], B.stack(schs), batch=32)
            lab = [C.labels(body, s) for s in specs]
            padl = lambda k: np.stack([np.concatenate([l[k], np.full(Tm - len(l[k]), -1, np.int32)]) for l in lab])
            P1.save(os.path.join(d, f"life_{split}.npz"), res, seg=padl("seg"), state=padl("state"), world=padl("world"),
                    T=np.array([s["T"] for s in specs]))
            json.dump(specs, open(os.path.join(d, f"life_{split}.json"), "w"))
            falls = [int(res["fell"][i, :s["T"]].sum()) for i, s in enumerate(specs)]
            seg_falls = [[int(res["fell"][i, s["bounds"][k]:s["bounds"][k + 1]].sum()) for k in range(5)] for i, s in enumerate(specs)]
            mins = [s["T"] * B.BODY[body]["dt"] / 60 for s in specs]
            bl[f"life_{split}"] = dict(n=len(specs), minutes=float(sum(mins)), falls=int(sum(falls)),
                                       falls_per_min=float(sum(falls) / sum(mins)), falls_per_segment=seg_falls,
                                       pairs={f"{a}>{b}": sum(1 for s in specs if (s["X"], s["Y"]) == (a, b))
                                              for a in B.TYPES for b in B.TYPES if a != b},
                                       events=dict(push=sum(e["kind"] == "push" for s in specs for e in s["events"]),
                                                   delay=sum(e["kind"] == "delay" for s in specs for e in s["events"])))
            print(f"  {body} life_{split}: n {len(specs)}, {sum(falls)} falls, {bl[f'life_{split}']['falls_per_min']:.2f}/min, "
                  f"segment falls {seg_falls}", flush=True)
            # gates
            ok = C.valid_transitions(body, res["fell"].astype(bool))
            for i, s in enumerate(specs):
                ok[i, s["T"]:] = False
            masks = dict(ungated=ok.copy(), oracle=ok.copy())
            for i, s in enumerate(specs):
                for e in s["events"]:
                    masks["oracle"][i, e["t"]:e["t"] + e["dur"] + B.steps(body, ORACLE_PAD_S)] = False
            np.savez_compressed(os.path.join(d, f"gates_{split}.npz"), **masks)
            # probes (Rung 11 procedure, new seed block)
            T = B.steps(body, C.PROBE_S)
            keys, schs, meta = [], [], []
            for i, s in enumerate(specs):
                for st in range(4):
                    for e in range(C.PROBE_EP):
                        sc = B.blank_schedule(env, T)
                        B.apply_state(sc, slice(0, T), env, body, s, st, sz[body])
                        schs.append(sc); meta.append((i, st))
                        keys.append(jax.random.PRNGKey(B.SEEDS["probe"] + 1000 * (s["seed"] % 100000) + 10 * st + e))
            res = P1.simulate(roll, keys, B.stack(schs))
            okp = C.valid_transitions(body, res["fell"])
            S = np.zeros((len(specs), 4, C.PROBE_N, res["s"].shape[-1]), np.float32)
            A = np.zeros((len(specs), 4, C.PROBE_N, res["a"].shape[-1]), np.float32)
            S2 = np.zeros_like(S); nval = np.zeros((len(specs), 4), int)
            rng = np.random.default_rng(0)
            for i in range(len(specs)):
                for st in range(4):
                    rows = [j for j, mm in enumerate(meta) if mm == (i, st)]
                    idx = np.concatenate([np.stack([np.full(okp[j].sum(), j), np.where(okp[j])[0]], 1) for j in rows])
                    nval[i, st] = len(idx)
                    if len(idx) == 0:
                        raise RuntimeError(f"{body} {split} lifetime {i} state {st}: no valid probe transition")
                    pick = idx[rng.choice(len(idx), C.PROBE_N, replace=len(idx) < C.PROBE_N)]
                    S[i, st] = res["s"][pick[:, 0], pick[:, 1]]; S2[i, st] = res["s"][pick[:, 0], pick[:, 1] + 1]
                    A[i, st] = res["a"][pick[:, 0], pick[:, 1]]
            np.savez_compressed(os.path.join(d, f"probe_{split}.npz"), s=S, a=A, s2=S2, n_valid=nval)
            bl[f"probe_{split}_min_valid"] = int(nval.min())
            bl[f"probe_{split}_n_valid"] = nval.tolist()
        bl["seconds"] = time.time() - t0
        log["bodies"][body] = bl
    log["total_seconds"] = time.time() - t_all
    json.dump(log, open(os.path.join(B.OUT, "phase1b_log.json"), "w"), indent=1)
    print("PHASE 1b done")


if __name__ == "__main__":
    main()
