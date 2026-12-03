"""Rung 11b Phase 3b: online updating, with a working-baseline check before any test run.

    python rung11/11b/lifelong_11b.py          # SCALE=smoke for a tiny CPU check

Same updater as Rung 11 (rung11/phase3_lifelong.py: tick 1 s, lag 6 s, buffer 10 s, K = 4 steps of batch
256, same optimizers, no gradient clipping). Changes (PREREG_11b.md):
  * full and replay learning-rate grid extended down: {1e-6, 3e-6, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3};
    chosen on DEV only by Rung 11's rule (lowest mean NIE on the current body state over S1-S4, oracle
    gate, model seed 0).
  * code and code + LoRA keep their Rung 11 rates per body (no retuning); their dev scores are logged.
  * Gates: ungated and oracle only.
  * BASELINE VALIDITY CHECK (dev): on each body, full fine-tune at its chosen rate must have a LOWER dev
    score than the frozen model. If it fails on any body, this script writes phase3b.json with
    baseline_valid = false, prints BASELINE INVALID and exits with code 3 WITHOUT touching the test split.
Writes <OUT>/<body>/p3_test_*.npz and <OUT>/phase3b.json. SIMULATION ONLY.
"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common11b as B  # noqa: E402
sys.path.insert(0, B.R11)
import models11 as M  # noqa: E402
import phase3_lifelong as P3  # noqa: E402

import jax  # noqa: E402
import numpy as np  # noqa: E402

P3.GATES = ("ungated", "oracle")
GRID_FULL = (1e-6, 3e-6, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3)
R11_P3 = os.path.join(B.R11, "results", "phase3.json")


def targeted_lr():
    """Rung 11's selected rates for code and code + LoRA, per body (fixed, not retuned)."""
    p = json.load(open(R11_P3))
    return {b: {s: float(p["bodies"][b]["lr"][s]) for s in ("code", "code_lora")} for b in B.BODIES}


def main():
    t_all = time.time()
    tl = targeted_lr()
    res = dict(scale=B.SCALE, device=str(jax.devices()[0]), tick_s=P3.TICK_S, lag_s=P3.LAG_S, buf_s=P3.BUF_S, k=P3.K,
               batch=P3.BATCH, grid_full_replay=GRID_FULL, targeted_lr_from_rung11=tl, gradient_clipping=None, bodies={})
    # ---------------- dev: learning-rate choice and the baseline validity check (every body before any test)
    sc_dev = {}
    for body in B.BODIES:
        t0 = time.time(); br = dict(dev={}, lr={})
        sc = setup = P3.setup(body, "dev", 0)
        sc_dev[body] = setup
        score = lambda r: P3.dev_score(body, r, sc[4], sc[5], sc[3])
        br["dev"]["frozen"] = score(P3.run(body, "dev", "frozen", "oracle", 0, None, sc))
        print(f"  {body} dev frozen: {br['dev']['frozen']:.4f}", flush=True)
        for s in ("full", "replay"):
            for lr in GRID_FULL:
                br["dev"][f"{s}_lr{lr}"] = score(P3.run(body, "dev", s, "oracle", 0, lr, sc))
                print(f"  {body} dev {s} lr {lr}: {br['dev'][f'{s}_lr{lr}']:.4f}", flush=True)
            br["lr"][s] = min(GRID_FULL, key=lambda lr: br["dev"][f"{s}_lr{lr}"])
        for s in ("code", "code_lora"):
            br["lr"][s] = tl[body][s]
            br["dev"][f"{s}_lr{tl[body][s]}"] = score(P3.run(body, "dev", s, "oracle", 0, tl[body][s], sc))
            print(f"  {body} dev {s} lr {tl[body][s]} (Rung 11 rate): {br['dev'][f'{s}_lr{tl[body][s]}']:.4f}", flush=True)
        full_best = br["dev"][f"full_lr{br['lr']['full']}"]
        br["baseline_check"] = dict(full_lr=br["lr"]["full"], full_dev=full_best, frozen_dev=br["dev"]["frozen"],
                                    full_minus_frozen=full_best - br["dev"]["frozen"], passes=bool(full_best < br["dev"]["frozen"]))
        print(f"  {body} BASELINE CHECK: full {full_best:.5f} vs frozen {br['dev']['frozen']:.5f} -> "
              f"{'PASS' if br['baseline_check']['passes'] else 'FAIL'}", flush=True)
        br["dev_seconds"] = time.time() - t0
        res["bodies"][body] = br
    res["baseline_valid"] = all(res["bodies"][b]["baseline_check"]["passes"] for b in B.BODIES)
    if not res["baseline_valid"]:
        res["total_seconds"] = time.time() - t_all
        json.dump(res, open(os.path.join(B.OUT, "phase3b.json"), "w"), indent=1)
        print("BASELINE INVALID: full fine-tuning does not beat frozen on dev for "
              f"{[b for b in B.BODIES if not res['bodies'][b]['baseline_check']['passes']]}. "
              "Stopping before the test split (PREREG_11b.md).")
        sys.exit(3)
    # ---------------- test
    for body in B.BODIES:
        t0 = time.time(); br = res["bodies"][body]; br["timing"] = {}
        for ms in P3.MSEEDS:
            sc = P3.setup(body, "test", ms)
            runs = [("frozen", "oracle")] + [(s, g) for s in P3.STRATS for g in (P3.GATES if ms == 0 else ("oracle",))]
            for s, g in runs:
                r = P3.run(body, "test", s, g, ms, br["lr"].get(s), sc)
                P3.save(body, f"test_{s}_{g}_s{ms}", r)
                if ms == 0 and g == "oracle" and s != "frozen":
                    ts = r["tick_seconds"][5:]
                    br["timing"][s] = dict(median_update_tick_seconds=float(np.median(ts)), total_update_seconds=float(r["tick_seconds"].sum()),
                                           encode_seconds=float(r["encode_seconds"]), lifetimes_in_parallel=int(r["nie"].shape[0]),
                                           grad_steps_per_tick=P3.K)
                print(f"  {body} test seed {ms} {s:>9} {g:>8}: done", flush=True)
        ds, nu = sc[1]["S"].shape[-1], sc[1]["A"].shape[-1]
        n_params = lambda tree: int(sum(np.prod(x.shape) for x in jax.tree_util.tree_leaves(tree)))
        m = sc[0]
        br["params"] = dict(full=n_params(dict(e=m["e"], p=m["p"])) + M.CODE_DIM, replay=n_params(dict(e=m["e"], p=m["p"])) + M.CODE_DIM,
                            code=M.CODE_DIM, code_lora=M.CODE_DIM + M.LORA_R * (nu + 256))
        br["flops"] = {s: M.update_flops(s, ds, nu, P3.BATCH) for s in P3.STRATS}
        br["test_seconds"] = time.time() - t0
    res["total_seconds"] = time.time() - t_all
    json.dump(res, open(os.path.join(B.OUT, "phase3b.json"), "w"), indent=1)
    print("PHASE 3b done")


if __name__ == "__main__":
    main()
