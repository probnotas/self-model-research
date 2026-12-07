"""Phase 5: action-flip test. Does RoboJEPA (22M 150k, frozen V-JEPA 2.1 ViT-G encoder) use its action input on
real DROID, or is its prediction driven by the video context?

PREREGISTRATION (written 2026-12-07 before any perturbed rollout was run; not to be changed after results)
=====================================================================================================
Data and windows: exactly the Phase 1 windows. 97 held-out DROID episodes (REAL lab, "setup room"), every 14-step
window at stride 1 (2418 windows), C = 6 real context frames, horizons k = 1..8 (0.8 s per step), embodiment
`franka`, action_source `state_delta`. Loader, crop, encoder, layer norm, teacher-forced k = 1 and KV-cache
rollout for k = 2..8 are the Phase 1 code (imported from phase1_imagination.py), unchanged.

Action format (from the code at robo_jepa f93106f; details in PHASE5.md):
  per step j: a_j = [dx, dy, dz (m), drx, dry, drz (rad, euler xyz of R_{j+1} R_j^T), dg (gripper closedness delta,
  closedness 0 = open, 1 = closed)], zero-padded to 64. a_j takes frame j to frame j+1. No normalization exists
  for this embodiment: the 64-vector goes straight into a learned per-embodiment linear layer. So every
  perturbation is applied to these raw values and then goes through the same (identity) preprocessing.
  The model also gets the measured pose (state) as a separate token; states are left TRUE in every condition.

Which actions are perturbed: only the actions that drive predicted frames, a_t .. a_{t+7} with t = s + 5 the last
context step (window index 5..12). Context frames, context actions a_s..a_{t-1} and all states are identical
across conditions.

Conditions:
  A  true actions (baseline). Must reproduce Phase 1 (sanity check below) before anything else is read.
  B  gripper flip, on event windows only. Events as in Phase 2, unchanged: grasp = step-level gripper crosses 0.5
     upward between tau0-1 and tau0; release = crosses 0.5 downward. A window is an event window if the event
     action a_{tau0-1} is one of its predicted-step actions (t <= tau0-1 <= t+7). The event's run = the maximal run
     of consecutive steps containing tau0-1 whose gripper delta has the event's sign (> 0 grasp, < 0 release).
     B sets the gripper delta to 0 on every step of that run that lies in t..t+7 ("stay open" for grasp, "stay
     closed" for release). Arm dims unchanged. Measured at the horizon right after closing, k* = tau0 - t (the
     prediction of frame tau0, the first frame past the crossing).
  C  arm shuffled: arm dims 0..5 of a_t..a_{t+7} replaced by arm dims 0..5 of a_{t'}..a_{t'+7} of a random window
     (start s', t' = s'+5) of a different episode. 3 draws per window, rng seed 5 (numpy default_rng). Gripper dim
     unchanged.
  D  null arm: arm dims 0..5 of a_t..a_{t+7} set to 0 (zero motion; this model has no normalization, and zero is
     the "no motion" value in raw delta units; the holdout mean of the arm deltas is reported next to it).
     Gripper unchanged.
  E  time-shifted: a_j <- a_{j+4} for j = t..t+7 (all 7 dims), indices past the episode's last valid action
     (index tb-2) padded with that last valid action.

Measures, per window, horizon k and camera (wrist primary; external "left" reported, not used for decisions):
  1. err_X = per-token L1 between condition X's prediction and the real future frame (Phase 1 definition).
  2. dist_X = per-token L1 between condition X's prediction and condition A's prediction.
     Sensitivity_X = mean dist_X / mean err_A.
  3. Action benefit = mean(err_C - err_A) / mean(copy - err_A), copy = L1(last context frame, target).
     err_C is the mean over its 3 draws.
Statistics: mean per episode first, then across episodes (ratios are ratios of these across-episode means).
Paired bootstrap over episodes, 10,000 resamples, seed 0, 95% percentile CIs. Also the fraction of windows where
err_A < err_C. Computed in phase5_analysis.py (local).

Decision rule (fixed):
  * "Model uses arm actions" if action benefit under C at k = 1 (0.8 s), wrist camera, is >= 0.25 and its CI
    excludes 0.
  * "Model uses the gripper action" if on grasp windows err_B - err_A at k* (wrist) is > 0 with CI excluding 0.
  * Otherwise "weak or no action use".

Sanity check (must pass before perturbations are read): condition A's per-window wrist errors match the saved
Phase 1 results (results/phase1_22m_150k.npz) on the same (episode, window start) rows: identical row set, and
mean wrist L1 per horizon equal to Phase 1 to within 0.001. Phase 1 ran on an A40; a different GPU may change
bf16 rounding, so the per-window max difference is reported too. If it fails: stop and report.

Two passes, to draw C donors from all episodes: pass 1 encodes every episode (features saved to disk, actions kept
in memory) and runs A, B, D, E; pass 2 reloads the features and runs A again plus C. A from both passes must be
identical (determinism check, reported).

Run on the pod: see run_phase5.sh.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import phase1_imagination as P1  # noqa: E402  (imports robo_jepa; same loader/encoder/constants as Phase 1)

E, DTYPE, CTX, HMAX, WIN = P1.E, P1.DTYPE, P1.CTX, P1.HMAX, P1.WIN
T_LAST = CTX - 1          # index of the last context step inside a window
ARM, GRIP = slice(0, 6), 6
SHIFT, N_DRAWS, SEED_C = 4, 3, 5


@torch.no_grad()
def rollout_preds(wm, vf, act, st, dt, views, eid, device):
    """Phase 1's rollout_windows, but returning the predictions: [N, HMAX, V, h, w, C] (bf16, on device)."""
    to = lambda x: x.to(device, dtype=DTYPE)  # noqa: E731
    vf, act, st, dt = to(vf), to(act), to(st), to(dt)
    n = vf.shape[0]
    view_list = views.to(device).unsqueeze(0).expand(n, -1)
    eids = torch.full((n,), eid, device=device, dtype=torch.long)
    t = T_LAST
    preds = []
    with torch.amp.autocast("cuda", dtype=DTYPE):
        predicted, _, predicted_states, _ = wm.forward(vf, act, st, None, view_map=view_list, dt=dt,
                                                       embodiment_ids=eids)
        preds.append(predicted[:, t])
        hist = wm.select_history(vf, act, predicted, states=st, predicted_states=predicted_states,
                                 camera_extrinsics=None, dt=dt, prefix_len=t + 1, suffix_len=1)
        actions_suffix, states_suffix, dt_suffix = act[:, t + 1:], st[:, t + 2:], dt[:, t + 2:]
        cache, position, pred = None, 0, None
        for h in range(HMAX - 1):
            if h == 0:
                inp = (hist.features, torch.cat([hist.actions, actions_suffix[:, :1]], dim=1), hist.states, hist.dt)
                cache_size = 0
            else:
                inp = (pred, actions_suffix[:, h:h + 1], states_suffix[:, h - 1:h], dt_suffix[:, h - 1:h])
                cache_size = min(cache.pointer[0], cache.cache_len)
            out, _, _, cache = wm.forward(inp[0], inp[1], states=inp[2], camera_extrinsics=None, view_map=view_list,
                                          embodiment_ids=eids, dt=inp[3], use_cache=True, cache=cache,
                                          cache_size=cache_size, input_position=position)
            position += inp[0].shape[1]
            pred = out[:, -1:]
            preds.append(pred[:, 0])
    return torch.stack(preds, 1)


def l1(a, b):
    """[N, H, V, h, w, C] x2 -> [N, H, V] per-token L1 (same as P1.per_view_l1)."""
    return (a.float() - b.float()).abs().mean(-1).mean((-1, -2))


def targets(vf_w):
    """vf_w [N, WIN, V, ...] -> real future frames for k = 1..HMAX, and the copy reference."""
    tgt = vf_w[:, T_LAST + 1:T_LAST + 1 + HMAX]
    copy = l1(vf_w[:, T_LAST:T_LAST + 1].expand_as(tgt), tgt)
    return tgt, copy


def grip_events(state):
    """Phase 2 definitions on the step-level gripper state: list of (kind, tau0)."""
    g = np.asarray(state)[:, 6]
    ev = []
    for tau in range(1, len(g)):
        if g[tau - 1] < 0.5 <= g[tau]:
            ev.append(("grasp", tau))
        elif g[tau - 1] >= 0.5 > g[tau]:
            ev.append(("release", tau))
    return ev


def event_run(dg, j0, sign):
    """Maximal run of consecutive action indices containing j0 with sign(dg) == sign."""
    ok = lambda j: 0 <= j < len(dg) and np.sign(dg[j]) == sign  # noqa: E731
    if not ok(j0):
        return [j0]
    lo, hi = j0, j0
    while ok(lo - 1):
        lo -= 1
    while ok(hi + 1):
        hi += 1
    return list(range(lo, hi + 1))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models-dir", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--encoder", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--phase1-npz", required=True)
    p.add_argument("--seed", type=int, default=2026)   # Phase 1 default (only used by the loader's seeding)
    p.add_argument("--batch", type=int, default=32)   # Phase 1 batch size (keeps A bit-comparable)
    a = p.parse_args()
    device = "cuda"
    torch.cuda.set_device(0)
    fdir = os.path.join(a.out_dir, "feats5")
    os.makedirs(fdir, exist_ok=True)
    t_start = time.time()

    E.ensure_metadata(a.data)
    from app.robo_jepa.datasets.robot_video_dataset import RobotVideoDataset
    from app.robo_jepa.transforms import make_transforms
    from app.robo_jepa.world_model import WorldModel
    ds = RobotVideoDataset(
        dataset_name="DROID_objectstore", data_path=None, cameras=E.CAMERAS, view_map=E.VIEW_MAP,
        embodiment_name=E.EMBODIMENT, raw_fps=E.RAW_FPS, fps=E.FPS, pose_dim=E.POSE_DIM,
        gripper_dim=E.GRIPPER_DIM, joints_dim=E.JOINTS_DIM, intermediate_frames_fps=E.INTERMEDIATE_FRAMES_FPS,
        s3_profile=None, s3_prefix=a.data.rstrip("/") + "/", pad_size=E.PAD_SIZE, frames_per_clip=P1.FULL,
        min_length_to_drop=E.MIN_LENGTH_TO_DROP, min_size=None, transform=make_transforms(**E.EVAL_AUGS),
        read_intermediate_frames=False, action_source="state_delta",
        filter_samples_func=E.FILTER_SAMPLES_FUNC, filter_samples_func_kwargs=E.FILTER_SAMPLES_FUNC_KWARGS)
    n_eps = len(ds.samples)
    ckpt = os.path.join(a.models_dir, "wm-22m", "cooldown_22m_150k.pth.tar")
    tmp = E.load_dir(a.models_dir, "22m", ckpt, a.encoder)
    try:
        import shutil
        wm = WorldModel.load_pretrained(tmp, load_decoder=False, device=device)
    finally:
        shutil.rmtree(tmp)
    wm.eval()
    wm.predictor_window_steps = 1
    wm.rollout_stop_gradient = True
    eid = E.embodiment_id(wm, E.EMBODIMENT)
    print(f"episodes {n_eps}; model loaded; embodiment id {eid}", flush=True)

    # ---------------- pass 1: encode, A, B, D, E
    eps = {}            # i -> dict(action [tb, 64] cpu, state, dt, view_ids, tb, path)
    R = {k: [] for k in ("row", "copy", "errA", "errD", "errE", "distD", "distE")}
    B_rows = []         # (i, s, kind, tau0, kstar, errA[V], errB[V], distB[V], copy[V])
    t_roll = 0.0
    for i in range(n_eps):
        path = ds.samples.iloc[ds.indices[i]].path
        try:
            (video, _, action, state, _, padding_mask, view_ids, dt, start, _, _) = P1.load_episode(ds, i, a.seed + i)
        except Exception as e:  # same failures as Phase 1 expected (5 too-short videos)
            print(f"  episode {i} {path}: load failed ({e!r})", flush=True)
            continue
        tb = int(padding_mask.sum().item()) + 1
        tb = min(tb, action.shape[0], video.shape[2])
        if tb < WIN:
            print(f"  episode {i}: too short", flush=True)
            continue
        feats = P1.encode(wm.encoder, video[:, :, :tb], device)
        torch.save(feats, os.path.join(fdir, f"ep{i:03d}.pt"))
        eps[i] = dict(action=action[:tb].clone(), state=state[:tb].clone(), dt=dt[:tb].clone(), view_ids=view_ids,
                      tb=tb, path=path, views=[k for v in view_ids.tolist() for k, idx in E.VIEW_MAP.items()
                                                if idx == v])
        vf = feats.to(device)
        if wm.encoder_layernorm:
            vf = F.layer_norm(vf.float(), (vf.size(-1),)).to(DTYPE)
        act = action[:tb]
        last_valid = tb - 2
        events = grip_events(state[:tb, :7].numpy())
        dg = act[:, GRIP].numpy()
        starts = np.arange(0, tb - WIN + 1)
        t0 = time.time()
        for b in range(0, len(starts), a.batch):
            ss = starts[b:b + a.batch]
            sl = lambda x: torch.stack([x[s:s + WIN] for s in ss])  # noqa: E731
            vw, aw, sw, dw = sl(vf), sl(act), sl(state[:tb]), sl(dt[:tb])
            tgt, copy = targets(vw)
            pA = rollout_preds(wm, vw, aw, sw, dw, view_ids, eid, device)
            # D: null arm
            aD = aw.clone()
            aD[:, T_LAST:T_LAST + HMAX, ARM] = 0
            pD = rollout_preds(wm, vw, aD, sw, dw, view_ids, eid, device)
            # E: shifted +4
            aE = aw.clone()
            for n, s in enumerate(ss):
                for w in range(T_LAST, T_LAST + HMAX):
                    j = min(s + w + SHIFT, last_valid)
                    aE[n, w] = act[j]
            pE = rollout_preds(wm, vw, aE, sw, dw, view_ids, eid, device)
            R["row"] += [(i, int(s)) for s in ss]
            R["copy"].append(copy.cpu().numpy())
            eA = l1(pA, tgt)
            R["errA"].append(eA.cpu().numpy())
            R["errD"].append(l1(pD, tgt).cpu().numpy())
            R["errE"].append(l1(pE, tgt).cpu().numpy())
            R["distD"].append(l1(pD, pA).cpu().numpy())
            R["distE"].append(l1(pE, pA).cpu().numpy())
            # B: one rollout per (window, event) pair
            for n, s in enumerate(ss):
                t = s + T_LAST
                for kind, tau0 in events:
                    j0 = tau0 - 1
                    if not (t <= j0 <= t + HMAX - 1):
                        continue
                    run = [j for j in event_run(dg, j0, 1 if kind == "grasp" else -1) if t <= j <= t + HMAX - 1]
                    aB = aw[n:n + 1].clone()
                    for j in run:
                        aB[0, j - s, GRIP] = 0
                    pB = rollout_preds(wm, vw[n:n + 1], aB, sw[n:n + 1], dw[n:n + 1], view_ids, eid, device)
                    ks = tau0 - t                       # horizon whose target is frame tau0
                    eB = l1(pB, tgt[n:n + 1])[0, ks - 1].cpu().numpy()
                    B_rows.append(dict(i=i, s=int(s), kind=kind, tau0=int(tau0), kstar=int(ks), run=run,
                                       errA=eA[n, ks - 1].cpu().numpy().tolist(), errB=eB.tolist(),
                                       distB=l1(pB, pA[n:n + 1])[0, ks - 1].cpu().numpy().tolist(),
                                       copy=copy[n, ks - 1].cpu().numpy().tolist(),
                                       errA_all=eA[n].cpu().numpy().tolist(),
                                       errB_all=l1(pB, tgt[n:n + 1])[0].cpu().numpy().tolist()))
        torch.cuda.synchronize()
        t_roll += time.time() - t0
        print(f"  pass1 episode {i}: {tb} steps, {len(starts)} windows, {len(events)} gripper events "
              f"(roll {t_roll:.0f}s, total {time.time() - t_start:.0f}s)", flush=True)

    rows = np.array(R["row"])
    out = {k: np.concatenate(v) for k, v in R.items() if k != "row"}

    # ---------------- sanity check vs Phase 1
    p1 = np.load(a.phase1_npz)
    key1 = {(int(e), int(s)): n for n, (e, s) in enumerate(zip(p1["episode"], p1["window_start"]))}
    key5 = [(int(e), int(s)) for e, s in rows]
    v_w = eps[rows[0][0]]["views"].index("wrist")
    same_rows = set(key1) == set(key5)
    idx = np.array([key1[k] for k in key5 if k in key1])
    sel = np.array([k in key1 for k in key5])
    m1 = p1["err"][idx][:, :, v_w].mean(0)
    m5 = out["errA"][sel][:, :, v_w].mean(0)
    sanity = {"same_row_set": bool(same_rows), "n_rows_phase5": len(key5), "n_rows_phase1": len(key1),
              "wrist_mean_by_h_phase1": m1.round(5).tolist(), "wrist_mean_by_h_phase5": m5.round(5).tolist(),
              "max_abs_diff_of_means": float(np.abs(m1 - m5).max()),
              "max_abs_diff_per_window": float(np.abs(p1["err"][idx][:, :, v_w] - out["errA"][sel][:, :, v_w]).max()),
              "gpu": torch.cuda.get_device_name(0)}
    sanity["pass"] = bool(same_rows and sanity["max_abs_diff_of_means"] <= 0.001)
    print("SANITY", json.dumps(sanity), flush=True)
    json.dump(sanity, open(os.path.join(a.out_dir, "phase5_sanity.json"), "w"), indent=1)
    if not sanity["pass"]:
        print("SANITY FAILED: stopping before pass 2 (no perturbation results should be read)", flush=True)
        np.savez_compressed(os.path.join(a.out_dir, "phase5_pass1.npz"), episode=rows[:, 0], window_start=rows[:, 1],
                            **out)
        sys.exit(3)

    # ---------------- pass 2: A again + C (3 draws)
    rng = np.random.default_rng(SEED_C)
    ep_ids = sorted(eps)
    donors = {i: [(j, s) for j in ep_ids if j != i for s in range(0, eps[j]["tb"] - WIN + 1)] for i in ep_ids}
    errA2, errC, distC = [], [], []
    donor_log = []
    for i in ep_ids:
        e = eps[i]
        vf = torch.load(os.path.join(fdir, f"ep{i:03d}.pt")).to(device)
        if wm.encoder_layernorm:
            vf = F.layer_norm(vf.float(), (vf.size(-1),)).to(DTYPE)
        act, st, dt, tb = e["action"], e["state"], e["dt"], e["tb"]
        starts = np.arange(0, tb - WIN + 1)
        draws = [[donors[i][rng.integers(len(donors[i]))] for _ in range(N_DRAWS)] for _ in starts]
        t0 = time.time()
        for b in range(0, len(starts), a.batch):
            ss = starts[b:b + a.batch]
            sl = lambda x: torch.stack([x[s:s + WIN] for s in ss])  # noqa: E731
            vw, aw, sw, dw = sl(vf), sl(act), sl(st), sl(dt)
            tgt, _ = targets(vw)
            pA = rollout_preds(wm, vw, aw, sw, dw, e["view_ids"], eid, device)
            errA2.append(l1(pA, tgt).cpu().numpy())
            eC, dC = [], []
            for d in range(N_DRAWS):
                aC = aw.clone()
                for n, s in enumerate(ss):
                    j, s2 = draws[s][d]
                    t2 = s2 + T_LAST
                    aC[n, T_LAST:T_LAST + HMAX, ARM] = eps[j]["action"][t2:t2 + HMAX, ARM]
                pC = rollout_preds(wm, vw, aC, sw, dw, e["view_ids"], eid, device)
                eC.append(l1(pC, tgt).cpu().numpy())
                dC.append(l1(pC, pA).cpu().numpy())
            errC.append(np.stack(eC, 1))      # [n, draws, H, V]
            distC.append(np.stack(dC, 1))
        donor_log += [(i, int(s), [list(map(int, x)) for x in draws[s]]) for s in starts]
        torch.cuda.synchronize()
        t_roll += time.time() - t0
        print(f"  pass2 episode {i}: {len(starts)} windows (roll {t_roll:.0f}s, total {time.time() - t_start:.0f}s)",
              flush=True)
    errA2 = np.concatenate(errA2)
    out["errC"] = np.concatenate(errC)
    out["distC"] = np.concatenate(distC)
    det = float(np.abs(errA2 - out["errA"]).max())
    print(f"A pass1 vs pass2 max abs diff: {det}", flush=True)

    arm_all = torch.cat([eps[i]["action"][:eps[i]["tb"] - 1, :7] for i in ep_ids]).numpy()
    np.savez_compressed(os.path.join(a.out_dir, "phase5_22m_150k.npz"), episode=rows[:, 0], window_start=rows[:, 1],
                        **out)
    json.dump(B_rows, open(os.path.join(a.out_dir, "phase5_gripper_windows.json"), "w"))
    json.dump(donor_log, open(os.path.join(a.out_dir, "phase5_c_donors.json"), "w"))
    summary = {
        "views": eps[ep_ids[0]]["views"], "episodes_ok": len(ep_ids), "windows": int(len(rows)),
        "gripper_event_windows": {k: sum(r["kind"] == k for r in B_rows) for k in ("grasp", "release")},
        "a_pass1_vs_pass2_max_abs_diff": det,
        "holdout_action_mean": arm_all.mean(0).round(6).tolist(),
        "holdout_action_abs_mean": np.abs(arm_all).mean(0).round(6).tolist(),
        "rollout_seconds": round(t_roll, 1), "total_seconds": round(time.time() - t_start, 1),
        "gpu_peak_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2), "gpu": torch.cuda.get_device_name(0),
        "sanity": sanity,
    }
    json.dump(summary, open(os.path.join(a.out_dir, "phase5_summary.json"), "w"), indent=1)
    print(json.dumps(summary, indent=1))
    print("PHASE5 done", flush=True)


if __name__ == "__main__":
    main()
