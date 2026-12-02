"""Rung 11 Phase 1: simulate every dataset with the frozen Phase 0 policies.

    python rung11/phase1_data.py            # SCALE=smoke for a tiny CPU check

Per body writes <OUT>/<body>/:
  pretrain.npz   nominal 20 s episodes (no events): JEPA and detector training
  streams.npz    nominal 120 s streams (no events, no body change, reset on fall): D0 threshold, z scales
  life_{clf,dev,test}.npz + life_*.json   lifetimes (reset on fall, body state persists)
  probe_{dev,test}.npz   per lifetime and body state, held-out event-free episodes for imagination error
  phase1_log.json   configs, seeds, falls, wall time, device
SIMULATION ONLY.
"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common11 as C  # noqa: E402

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

KEEP = ("s", "base", "a")


def simulate(roll, keys, sch, batch=64):
    outs = {k: [] for k in ("s", "base", "a", "z", "up", "fell")}
    for b in range(0, len(keys), batch):
        res = roll(jnp.stack(keys[b:b + batch]), {k: v[b:b + batch] for k, v in sch.items()})
        for k, v in zip(outs, res):
            outs[k].append(np.asarray(v))
    return {k: np.concatenate(v) for k, v in outs.items()}


def pad_sched(schs, T):
    """Pad every schedule to T steps with the nominal body and no events (padding is never analysed)."""
    out = []
    for s in schs:
        n = T - len(s["delay"])
        out.append({k: np.concatenate([v, (np.ones if k in ("gear", "mass", "damp") else np.zeros)((n,) + v.shape[1:], v.dtype)])
                    for k, v in s.items()})
    return out


def save(path, d, **extra):
    np.savez_compressed(path, **{k: d[k].astype(np.float32) for k in KEEP}, fell=d["fell"], **extra)


def main():
    t_all = time.time()
    log = dict(scale=C.SCALE, device=str(jax.devices()[0]), push_max=C.PUSH_MAX, delay_steps=C.DELAY_STEPS,
               delay_s=C.DELAY_S, payload=C.PAYLOAD, weak=C.WEAK, seg_s=C.SEG_S, event_rate=C.EVENT_RATE,
               n=C.N, seeds=C.SEEDS11, bodies={})
    for body in C.BODIES:
        t0 = time.time()
        env = C.make_env(body)
        pol = C.policy_fn(env, body)
        d = C.out_dir(body)
        roll = C.make_sched_rollout(env, pol, body)
        roll_r = C.make_sched_rollout(env, pol, body, reset_on_fall=True)
        bl = dict()
        # pretraining episodes (no reset: kept until the first fall, as Rung 10)
        T = C.steps(body, C.C10.T_SECONDS)
        seeds = [C.SEEDS11["pretrain"] + i for i in range(C.N["pretrain"])]
        res = simulate(roll, [jax.random.PRNGKey(s) for s in seeds], C.stack([C.blank_schedule(env, T)] * len(seeds)))
        save(os.path.join(d, "pretrain.npz"), res)
        bl["pretrain_fell"] = int(res["fell"].any(1).sum())
        print(f"  {body} pretrain: {len(seeds)} episodes, {bl['pretrain_fell']} fell", flush=True)
        # nominal streams
        T = C.steps(body, C.STREAM_S)
        seeds = [C.SEEDS11["streams"] + i for i in range(C.N["streams"])]
        res = simulate(roll_r, [jax.random.PRNGKey(s) for s in seeds], C.stack([C.blank_schedule(env, T)] * len(seeds)))
        save(os.path.join(d, "streams.npz"), res)
        bl["streams_falls"] = int(res["fell"].sum())
        print(f"  {body} streams: {len(seeds)} x {C.STREAM_S:.0f} s, {bl['streams_falls']} falls", flush=True)
        # lifetimes
        for split in ("clf", "dev", "test"):
            specs = [C.lifetime_spec(body, env, C.SEEDS11[split] + i) for i in range(C.N[split])]
            Tm = max(s["T"] for s in specs)
            schs = pad_sched([C.lifetime_schedule(body, env, s) for s in specs], Tm)
            res = simulate(roll_r, [jax.random.PRNGKey(s["seed"]) for s in specs], C.stack(schs), batch=32)
            lab = [C.labels(body, s) for s in specs]
            padl = lambda k: np.stack([np.concatenate([l[k], np.full(Tm - len(l[k]), -1, np.int32)]) for l in lab])
            save(os.path.join(d, f"life_{split}.npz"), res, seg=padl("seg"), state=padl("state"), world=padl("world"),
                 T=np.array([s["T"] for s in specs]))
            json.dump(specs, open(os.path.join(d, f"life_{split}.json"), "w"))
            falls = [int(res["fell"][i, :s["T"]].sum()) for i, s in enumerate(specs)]
            mins = [s["T"] * C.BODY[body]["dt"] / 60 for s in specs]
            bl[f"life_{split}"] = dict(n=len(specs), minutes=float(sum(mins)), falls=int(sum(falls)),
                                       falls_per_min=float(sum(falls) / sum(mins)),
                                       events=dict(push=sum(e["kind"] == "push" for s in specs for e in s["events"]),
                                                   delay=sum(e["kind"] == "delay" for s in specs for e in s["events"])))
            print(f"  {body} life_{split}: {bl[f'life_{split}']}", flush=True)
            if split == "clf":
                continue
            # probes: per lifetime and body state, PROBE_EP event-free episodes; PROBE_N transitions kept
            T = C.steps(body, C.PROBE_S)
            keys, schs, meta = [], [], []
            for i, s in enumerate(specs):
                for st in range(4):
                    for e in range(C.PROBE_EP):
                        sc = C.blank_schedule(env, T)
                        C.apply_state(sc, slice(0, T), env, body, s, st)
                        schs.append(sc); meta.append((i, st))
                        keys.append(jax.random.PRNGKey(C.SEEDS11["probe"] + 1000 * (s["seed"] % 100000) + 10 * st + e))
            res = simulate(roll, keys, C.stack(schs))
            ok = C.valid_transitions(body, res["fell"])
            S = np.zeros((len(specs), 4, C.PROBE_N, res["s"].shape[-1]), np.float32)
            A = np.zeros((len(specs), 4, C.PROBE_N, res["a"].shape[-1]), np.float32)
            S2 = np.zeros_like(S); nval = np.zeros((len(specs), 4), int)
            rng = np.random.default_rng(0)
            for i in range(len(specs)):
                for st in range(4):
                    rows = [j for j, m in enumerate(meta) if m == (i, st)]
                    idx = np.concatenate([np.stack([np.full(ok[j].sum(), j), np.where(ok[j])[0]], 1) for j in rows])
                    nval[i, st] = len(idx)
                    pick = idx[rng.choice(len(idx), C.PROBE_N, replace=len(idx) < C.PROBE_N)]
                    S[i, st] = res["s"][pick[:, 0], pick[:, 1]]; S2[i, st] = res["s"][pick[:, 0], pick[:, 1] + 1]
                    A[i, st] = res["a"][pick[:, 0], pick[:, 1]]
            np.savez_compressed(os.path.join(d, f"probe_{split}.npz"), s=S, a=A, s2=S2, n_valid=nval)
            bl[f"probe_{split}_min_valid"] = int(nval.min())
        bl["seconds"] = time.time() - t0
        log["bodies"][body] = bl
    log["total_seconds"] = time.time() - t_all
    json.dump(log, open(os.path.join(C.OUT, "phase1_log.json"), "w"), indent=1)
    print("PHASE 1 done")


if __name__ == "__main__":
    main()
