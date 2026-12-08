"""Phase 6: infer the body's gain through a frozen RoboJEPA, to separate body faults from world events.
SIMULATION ONLY (MuJoCo Franka + Robotiq, the Phase 4 scene and plans). RoboJEPA 22M 150k, frozen V-JEPA 2.1 ViT-G.

PREREGISTRATION (written 2026-12-08 before any Phase 6 model run; not to be changed after results)
=================================================================================================
Hypothesis: a body fault makes the hand do a scaled-down version of the command (multiplicative, persistent); a
world event adds motion unrelated to the command (additive, brief). Test: can the frozen model's error, minimised
over an action gain alpha or an added motion d, recover that difference?

One pipeline: the PHASE5 action spec. Embodiment `franka`, action_source `state_delta`, 0.8 s steps (12 frames),
the measured pose fed as the state token exactly as in Phase 5 / the Phase 4 measured run. Loader, crop, encoder,
layer norm: phase1_imagination.py, unchanged. Only the action stream varies across conditions.
  Action per step j (frame j -> j+1): [dx, dy, dz, euler xyz of R_{j+1} R_j^T, d closedness], padded to 64.
  M (reference) = the loader's measured-state deltas (the Phase 4 measured run).
  C = position dims 0..2 replaced, at every step (context and predicted), by the deltas of the commanded target
      pose `trajectory/action/cartesian_position` sampled at the same step frames as the measured pose
      (frames 0, 12, 24, ...). Rotation dims 3..5 and the gripper dim 6 stay MEASURED in C and in every gain /
      extra-motion condition. Why: the gain is a position gain; healthy rotation tracking in this sim is loose
      (14.5 deg mean gap commanded vs measured, PHASE4_AUDIT.md), so commanded rotation would add a large
      mismatch unrelated to any event; the gripper command (0/1) never matches the measured closedness around a
      held cube (gap about 0.3 everywhere, same audit).
  Check: the same delta code on the measured pose must reproduce the loader's M dims 0..5 (max abs diff reported;
  must be < 1e-4), which confirms the step-frame indexing used for C.

Which prediction is scored: horizon 1 only (the teacher-forced prediction of the frame right after the last
context frame), wrist camera. Horizon 1 is the step where the measured pose of the predicted frame is not fed
(PHASE5.md), so the action is the only thing telling the model how the hand moved. Window = 7 frames s..s+6, C = 6
context frames, last context step t = s+5, target frame t+1. The prediction at t is causal, so a 7-frame window
gives the same prediction as Phase 4's 14-frame window (checked: M errors vs Phase 4 measured run, below).
Steps scored: onset step u = ceil(onset_frame / 12) (Phase 4); target steps tau = u + o for o = -2..+4; the scored
action is a_{tau-1} (it contains the onset when o = 0). "Post-onset" = o = 0..4 (Phase 4's 4 s window).

Per window (and only a_t changed; context actions are C):
  1. Gain search: a_t[0:3] = alpha * c_t[0:3], alpha = 0.00, 0.05, ..., 1.50 (31 values, one batch). alpha_hat =
     the alpha with the lowest wrist L1 (first on ties). Also err at alpha = 1 (= stream C) and err of stream M.
  2. Extra motion: alpha = 1, a_t[0:3] = c_t[0:3] + d; d (3 values, metres) fit by Adam (lr 0.01, 15 steps, from
     d = 0) on the wrist L1 with the model frozen; d_hat = the iterate with the lowest loss (d = 0 included), so
     each axis can move about 15 cm (about 26 cm in norm). Recorded: ||d_hat|| and the cosine between d_hat and c_t[0:3].
     (Changed before any event episode was run, for the 1 GPU-hour budget: a smoke test on 2 healthy twins showed
     40 steps at lr 0.005 cost 13 s per episode, about 55 min in all. That smoke test's twin outputs were seen;
     nothing else was changed after it.)
Episode features (post-onset steps; computed in phase6_analysis.py):
  median alpha_hat; fraction of steps with alpha_hat < 0.8; peak ||d_hat||; duration = number of steps with
  ||d_hat|| above the 95th percentile of ||d_hat|| over all healthy-twin post-onset steps of the same set; alignment
  = mean cosine(d_hat, c_t) over steps with ||c_t|| > 1 mm and ||d_hat|| > 0.1 mm. Same features on every healthy
  twin (noise floor).
Predictions: body events: median alpha_hat < 0.85, sustained (high fraction < 0.8), small ||d_hat||. World events:
alpha_hat near 1, large brief ||d_hat||.
Score (primary): body-vs-world AUROC of median alpha_hat alone (lower alpha = body), matched set, 60 body vs 60
world episodes, 95% CI by episode-level bootstrap (stratified by class, 10,000 resamples, seed 0).
Secondary: logistic regression on (median alpha_hat, peak ||d_hat||), standardised inside each fold, sklearn
defaults, leave-one-episode-out; AUROC of the held-out probabilities (same bootstrap). Unmatched Phase 4 episodes:
same numbers, second test set. Pass: matched AUROC >= 0.75 and CI lower bound > 0.5. Compare: Phase 4 AUC 0.42 to
0.58. Also reported: C vs M wrist error difference per event type (post-onset mean per episode).
Sanity check (before anything is read): stream M horizon-1 wrist errors on the unmatched set must match the Phase 4
measured run (results/sim_events_state_delta/phase1_22m_150k.npz) on the same (episode, window start): mean diff
<= 0.001 (max per-window diff reported). Fail -> stop (exit 3).
Budget: 1 GPU-hour; --max-seconds stops cleanly (matched set first, then unmatched) and is recorded.
"""
import argparse
import json
import math
import os
import shutil
import sys
import time

import h5py
import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial.transform import Rotation

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import phase1_imagination as P1  # noqa: E402

E, DTYPE, CTX = P1.E, P1.DTYPE, P1.CTX
T_LAST = CTX - 1
W7 = CTX + 1
STEP = 12
OFFS = list(range(-2, 5))
ALPHAS = np.round(np.arange(0, 1.5001, 0.05), 2)
GD_LR, GD_STEPS = 0.01, 15
GD_BATCH = 35  # windows per d-fit batch (about 5 episodes); speed only


def deltas(p):
    """[T, 6] absolute poses (xyz, euler xyz) -> [T-1, 6] the loader's state_delta (R_{j+1} R_j^T as euler xyz)."""
    R = Rotation.from_euler("xyz", p[:, 3:6])
    rel = (R[1:] * R[:-1].inv()).as_euler("xyz")
    return np.concatenate([p[1:, :3] - p[:-1, :3], rel], 1)


def l1v(pred, tgt):
    return (pred.float() - tgt.float()).abs().mean(-1).mean((-1, -2))  # [N, V]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models-dir", required=True)
    p.add_argument("--encoder", required=True)
    p.add_argument("--sets", nargs="+", required=True, help="name=dir pairs, matched set first")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--phase4-npz", required=True)
    p.add_argument("--phase4-episodes", required=True)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--max-seconds", type=float, default=3300)
    p.add_argument("--only", default=None, help="debug smoke test only: comma-separated episode paths")
    a = p.parse_args()
    device = "cuda"
    torch.cuda.set_device(0)
    os.makedirs(a.out_dir, exist_ok=True)
    t_start = time.time()
    from app.robo_jepa.datasets.robot_video_dataset import RobotVideoDataset
    from app.robo_jepa.transforms import make_transforms
    from app.robo_jepa.world_model import WorldModel
    ckpt = os.path.join(a.models_dir, "wm-22m", "cooldown_22m_150k.pth.tar")
    tmp = E.load_dir(a.models_dir, "22m", ckpt, a.encoder)
    try:
        wm = WorldModel.load_pretrained(tmp, load_decoder=False, device=device)
    finally:
        shutil.rmtree(tmp)
    wm.eval()
    wm.predictor_window_steps = 1
    wm.rollout_stop_gradient = True
    for mod in [v for v in vars(wm).values() if isinstance(v, torch.nn.Module)]:
        mod.eval()
        for q in mod.parameters():
            q.requires_grad_(False)
    eid = E.embodiment_id(wm, E.EMBODIMENT)
    print(f"model loaded {time.time() - t_start:.0f}s; embodiment id {eid}", flush=True)

    def fwd(vw, aw, sw, dw, views):
        n = vw.shape[0]
        with torch.amp.autocast("cuda", dtype=DTYPE):
            pr, _, _, _ = wm.forward(vw, aw.to(DTYPE), sw, None, view_map=views.to(device).unsqueeze(0).expand(n, -1),
                                     dt=dw, embodiment_ids=torch.full((n,), eid, device=device, dtype=torch.long))
        return pr[:, T_LAST]

    def fit_d(pending):
        """Extra motion d for every window in `pending` (several episodes in one batch). Adam's update of each
        window's d depends only on that window's own loss term, so batching across episodes does not change the fit."""
        t0 = time.time()
        vw = torch.cat([x[1] for x in pending])
        aw = torch.cat([x[2] for x in pending])
        sw = torch.cat([x[3] for x in pending])
        dw = torch.cat([x[4] for x in pending])
        tgt = torch.cat([x[5] for x in pending])
        c_t = torch.cat([x[6] for x in pending])
        views = pending[0][7]
        vw_i = pending[0][8]
        assert all(torch.equal(x[7], views) for x in pending)
        n = vw.shape[0]
        d = torch.zeros(n, 3, device=device, requires_grad=True)
        opt = torch.optim.Adam([d], lr=GD_LR)
        best = torch.full((n,), float("inf"), device=device)
        best_d = torch.zeros(n, 3, device=device)
        with torch.enable_grad():
            for it in range(GD_STEPS + 1):
                x = aw.clone()
                x[:, T_LAST, 0:3] = c_t + d
                loss_w = l1v(fwd(vw, x, sw, dw, views), tgt)[:, vw_i]
                with torch.no_grad():
                    better = loss_w < best
                    best = torch.where(better, loss_w, best)
                    best_d[better] = d.detach()[better]
                if it == GD_STEPS:
                    break
                opt.zero_grad()
                loss_w.sum().backward()
                opt.step()
        bd, bl = best_d.cpu().numpy(), best.cpu().numpy()
        k = 0
        for x in pending:
            m = x[1].shape[0]
            x[0]["d_hat"] = bd[k:k + m].tolist()
            x[0]["err_d"] = bl[k:k + m].tolist()
            k += m
        print(f"  d fit: {n} windows from {len(pending)} episodes in {time.time() - t0:.1f}s", flush=True)

    stopped = None
    sanity_rows = []   # (set, path, s, errM_wrist)
    for spec in a.sets:
        sname, sdir = spec.split("=")
        man = json.load(open(os.path.join(sdir, "manifest.json")))
        meta = {e["path"]: e for e in man["episodes"]}
        ds = RobotVideoDataset(
            dataset_name="DROID_objectstore", data_path=None, cameras=E.CAMERAS, view_map=E.VIEW_MAP,
            embodiment_name=E.EMBODIMENT, raw_fps=E.RAW_FPS, fps=E.FPS, pose_dim=E.POSE_DIM,
            gripper_dim=E.GRIPPER_DIM, joints_dim=E.JOINTS_DIM, intermediate_frames_fps=E.INTERMEDIATE_FRAMES_FPS,
            s3_profile=None, s3_prefix=sdir.rstrip("/") + "/", pad_size=E.PAD_SIZE, frames_per_clip=P1.FULL,
            min_length_to_drop=E.MIN_LENGTH_TO_DROP, min_size=None, transform=make_transforms(**E.EVAL_AUGS),
            read_intermediate_frames=False, action_source="state_delta")
        rec, pending = [], []
        for i in range(len(ds.samples)):
            if time.time() - t_start > a.max_seconds:
                stopped = f"stopped at set {sname} episode {i} after {time.time() - t_start:.0f}s"
                print(stopped, flush=True)
                break
            path = ds.samples.iloc[ds.indices[i]].path
            if a.only and path not in a.only.split(","):
                continue
            (video, _, action, state, _, pm, view_ids, dt, _, _, _) = P1.load_episode(ds, i, a.seed + i)
            tb = min(int(pm.sum().item()) + 1, action.shape[0], video.shape[2])
            views = [k for v in view_ids.tolist() for k, idx in E.VIEW_MAP.items() if idx == v]
            vw_i = views.index("wrist")
            with h5py.File(os.path.join(sdir, path, "data.h5"), "r") as f:
                meas = f["trajectory/observation/robot_state/cartesian_position"][:]
                cmd = f["trajectory/action/cartesian_position"][:]
            fr = np.arange(tb) * STEP
            m_d, c_d = deltas(meas[fr]), deltas(cmd[fr])
            idx_err = float(np.abs(m_d - action[:tb - 1, :6].numpy()).max())
            assert idx_err < 1e-4, f"{path}: step-frame indexing mismatch {idx_err}"
            actM = action[:tb].clone().float()
            actC = actM.clone()
            actC[:tb - 1, 0:3] = torch.from_numpy(c_d[:, :3]).float()
            tt = [time.time()]
            feats = P1.encode(wm.encoder, video[:, :, :tb], device)
            torch.cuda.synchronize(); tt.append(time.time())
            vf = feats.to(device)
            if wm.encoder_layernorm:
                vf = F.layer_norm(vf.float(), (vf.size(-1),)).to(DTYPE)
            st, dtt = state[:tb].to(device, DTYPE), dt[:tb].to(device, DTYPE)
            actM, actC = actM.to(device), actC.to(device)
            sl = lambda x, ss: torch.stack([x[s:s + W7] for s in ss])  # noqa: E731
            # stream M on every window (sanity check vs Phase 4 and the C vs M comparison)
            all_s = np.arange(0, tb - W7 + 1)
            errM_all = []
            with torch.no_grad():
                for b in range(0, len(all_s), 64):
                    ss = all_s[b:b + 64]
                    pr = fwd(sl(vf, ss), sl(actM, ss), sl(st, ss), sl(dtt, ss), view_ids)
                    errM_all.append(l1v(pr, sl(vf, ss)[:, T_LAST + 1]).cpu().numpy())
            errM_all = np.concatenate(errM_all)
            sanity_rows += [(sname, path, int(s), float(errM_all[n, vw_i])) for n, s in enumerate(all_s)]
            torch.cuda.synchronize(); tt.append(time.time())
            # scored windows
            u = math.ceil(meta[path]["onset_frame"] / STEP)
            offs = [o for o in OFFS if 0 <= u + o - 6 and u + o <= tb - 1]
            ss = np.array([u + o - 6 for o in offs])
            n = len(ss)
            vw, sw, dw = sl(vf, ss), sl(st, ss), sl(dtt, ss)
            tgt = vw[:, T_LAST + 1]
            aw = sl(actC, ss)
            c_t = aw[:, T_LAST, 0:3].clone()
            m_t = sl(actM, ss)[:, T_LAST, 0:3].clone()
            with torch.no_grad():
                errs = []
                for al in ALPHAS:
                    x = aw.clone()
                    x[:, T_LAST, 0:3] = float(al) * c_t
                    errs.append(x)
                X = torch.cat(errs)  # [31 n, ...]
                rep = lambda y: y.repeat(len(ALPHAS), *([1] * (y.dim() - 1)))  # noqa: E731
                eA = []
                for b in range(0, X.shape[0], 64):
                    sel = slice(b, b + 64)
                    pr = fwd(rep(vw)[sel], X[sel], rep(sw)[sel], rep(dw)[sel], view_ids)
                    eA.append(l1v(pr, rep(tgt)[sel]))
                eA = torch.cat(eA).view(len(ALPHAS), n, -1).permute(1, 0, 2).cpu().numpy()  # [n, 31, V]
                copy = l1v(vw[:, T_LAST], tgt).cpu().numpy()
                errM = l1v(fwd(vw, sl(actM, ss), sw, dw, view_ids), tgt).cpu().numpy()
            torch.cuda.synchronize(); tt.append(time.time())
            rec.append(dict(path=path, condition=meta[path]["condition"], base=meta[path]["base"],
                            group=meta[path]["group"], onset_step=u, offsets=offs, err_alpha=eA.tolist(),
                            err_M=errM.tolist(), copy=copy.tolist(), c_t=c_t.cpu().numpy().tolist(),
                            m_t=m_t.cpu().numpy().tolist(), views=views, idx_check_max_abs=idx_err,
                            timing_s=np.diff(tt).round(1).tolist()))
            pending.append((rec[-1], vw, aw, sw, dw, tgt, c_t, view_ids, vw_i))
            if sum(x[1].shape[0] for x in pending) >= GD_BATCH:
                fit_d(pending)
                pending = []
            print(f"  {sname} {i} {path}: tb {tb}, {n} scored windows (enc/M/alpha s {rec[-1]['timing_s']}; "
                  f"total {time.time() - t_start:.0f}s)", flush=True)
        if pending:
            fit_d(pending)
            pending = []
        json.dump({"alphas": ALPHAS.tolist(), "episodes": rec}, open(os.path.join(a.out_dir, f"phase6_{sname}.json"), "w"))
        if sname == "unmatched" and not a.only:
            # sanity check vs the Phase 4 measured run
            p4 = np.load(a.phase4_npz)
            p4e = {e["i"]: e for e in json.load(open(a.phase4_episodes))}
            v4 = p4e[int(p4["episode"][0])]["views"].index("wrist")
            ref = {(p4e[int(e)]["path"], int(s)): float(p4["err"][n, 0, v4])
                   for n, (e, s) in enumerate(zip(p4["episode"], p4["window_start"]))}
            pairs = [(ref[(pp, s)], e) for (sn, pp, s, e) in sanity_rows if sn == sname and (pp, s) in ref]
            r4, r6 = np.array(pairs).T
            san = {"n_windows_compared": len(pairs), "n_phase4_windows": len(ref),
                   "mean_phase4": float(r4.mean()), "mean_phase6": float(r6.mean()),
                   "abs_diff_of_means": float(abs(r4.mean() - r6.mean())),
                   "max_abs_diff_per_window": float(np.abs(r4 - r6).max()), "gpu": torch.cuda.get_device_name(0)}
            san["pass"] = bool(san["abs_diff_of_means"] <= 0.001 and len(pairs) > 0)
            print("SANITY", json.dumps(san), flush=True)
            json.dump(san, open(os.path.join(a.out_dir, "phase6_sanity.json"), "w"), indent=1)
            if not san["pass"]:
                print("SANITY FAILED", flush=True)
                sys.exit(3)
        if stopped:
            break
    summ = {"stopped_early": stopped, "total_seconds": round(time.time() - t_start, 1),
            "gpu_peak_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2), "gpu": torch.cuda.get_device_name(0)}
    json.dump(summ, open(os.path.join(a.out_dir, "phase6_summary.json"), "w"), indent=1)
    print(json.dumps(summ), flush=True)
    print("PHASE6 done", flush=True)


if __name__ == "__main__":
    main()
