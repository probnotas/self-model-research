"""Phase 1 (exploratory): RoboJEPA imagination error over whole held-out DROID episodes.

Reuses the official eval's pieces (scripts/evals/eval_droid_holdout.py at the pinned commit): the same dataset
settings, cameras, crop, 0.8 s step, bf16, layer-normed encoder targets, select_history and the KV-cache rollout.
What differs from the official eval, and why:
  * Every episode is read whole (one long clip from frame 0), encoded once, then cut into 14-frame windows at
    every start s (stride 1), so error can be plotted over time. The official eval samples 1024 random 16-frame clips.
  * Context is fixed at C = 6 real frames (4.8 s). Horizon k = steps past the last real frame:
    k = 1 is the teacher-forced prediction of frame s+6, k = 2..8 are autoregressive steps (true actions and true
    proprioception are fed, as in the official eval). Target of horizon k is frame s+5+k.
  * L1 is computed per window and per view (mean |pred - target| over channels, then over the 15x20 tokens),
    the same per-token L1 as compute_loss, without averaging across windows.
  * Reference ("persistence"): L1 between the last real context frame and the target frame, i.e. predicting
    "nothing changes". Not a tuned baseline; it only gives the error a scale.
  * Camera choice: the external view is the first of left/right present (normally "left"), not random.
No hypotheses, no tuning. Run on the pod:
    PYTHONPATH=/workspace/robo_jepa python phase1_imagination.py --size 22m --step 150 ...
"""
import argparse
import json
import os
import shutil
import sys
import time
from unittest import mock

import einops
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.environ.get("ROBO_JEPA", "/workspace/robo_jepa"))
from scripts.evals import eval_droid_holdout as E  # noqa: E402
from app.robo_jepa.datasets.robot_video_dataset import RobotVideoDataset  # noqa: E402
from app.robo_jepa.transforms import make_transforms  # noqa: E402
from app.robo_jepa.world_model import WorldModel  # noqa: E402

DTYPE = E.DTYPE
FULL = 224          # frames per "clip" = whole episode (longest holdout episode is 2533 raw frames = 211 steps)
CTX = 6             # real context frames
HMAX = 8            # horizons 1..8
WIN = CTX + HMAX    # frames per window
_real_randint, _real_choice = np.random.randint, np.random.choice


def _caller():
    return sys._getframe(2).f_code.co_name


def _randint(*a, **k):
    # start_frame = np.random.randint(...) inside load_element: always start at frame 0 (whole episode)
    return 0 if _caller() == "load_element" else _real_randint(*a, **k)


def _choice(a, *args, **k):
    # camera choice inside load_element: deterministic, first match in sorted order (left before right)
    if _caller() == "load_element" and not args and not k:
        return np.array(sorted(a))[0]
    return _real_choice(a, *args, **k)


def load_episode(ds, i, seed):
    E.seed_all(seed)
    with mock.patch.object(np.random, "randint", _randint), mock.patch.object(np.random, "choice", _choice):
        out = ds.load_element(ds.samples.iloc[ds.indices[i]], i)
    return out


@torch.no_grad()
def encode(encoder, video, device, chunk=32):
    """video [3, V, T, H, W] -> features [T, V, h, w, C] (bf16, CPU); each frame and view encoded separately."""
    _, v, t = video.shape[:3]
    h_, w_ = (s // encoder.vit.patch_size for s in video.shape[-2:])
    flat = einops.rearrange(video, "c v t h w -> (t v) c h w")
    feats = []
    for j in range(0, flat.shape[0], chunk):
        x = flat[j:j + chunk].to(device, dtype=DTYPE).unsqueeze(2)  # (n, c, 1, h, w)
        with torch.amp.autocast("cuda", dtype=DTYPE):
            feats.append(encoder(x.float()).to(DTYPE).cpu())
    feats = torch.cat(feats)
    return einops.rearrange(feats, "(t v) (h w) c -> t v h w c", t=t, v=v, h=h_, w=w_)


def per_view_l1(pred, target):
    """pred, target [B, V, h, w, C] -> [B, V] mean per-token L1."""
    return (pred.float() - target.float()).abs().mean(-1).mean((-1, -2))


@torch.no_grad()
def rollout_windows(wm, vf, act, st, dt, views, eid, device):
    """vf [N, WIN, V, h, w, C] (layer-normed), act/st [N, WIN, 64], dt [N, WIN] -> err, ref [N, HMAX, V]."""
    to = lambda x: x.to(device, dtype=DTYPE)  # noqa: E731
    vf, act, st, dt = to(vf), to(act), to(st), to(dt)
    n = vf.shape[0]
    view_list = views.to(device).unsqueeze(0).expand(n, -1)
    eids = torch.full((n,), eid, device=device, dtype=torch.long)
    t = CTX - 1
    err = torch.zeros(n, HMAX, vf.shape[2])
    ref = torch.zeros(n, HMAX, vf.shape[2])
    with torch.amp.autocast("cuda", dtype=DTYPE):
        predicted, _, predicted_states, _ = wm.forward(vf, act, st, None, view_map=view_list, dt=dt,
                                                       embodiment_ids=eids)
        err[:, 0] = per_view_l1(predicted[:, t], vf[:, t + 1]).cpu()
        hist = wm.select_history(vf, act, predicted, states=st, predicted_states=predicted_states,
                                 camera_extrinsics=None, dt=dt, prefix_len=t + 1, suffix_len=1)
        # same stepping as eval_droid_holdout.cached_rollout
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
            err[:, h + 1] = per_view_l1(pred[:, 0], vf[:, t + 2 + h]).cpu()
    for k in range(1, HMAX + 1):
        ref[:, k - 1] = per_view_l1(vf[:, t], vf[:, t + k]).cpu()
    return err, ref


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--size", default="22m")
    p.add_argument("--step", default="150")
    p.add_argument("--models-dir", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--encoder", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--no-holdout-filter", action="store_true",
                   help="read every episode in dataset_index.csv (Phase 3b sim episodes); default is the official "
                        "REAL / setup room holdout filter")
    p.add_argument("--input", choices=["state_delta", "command"], default="state_delta",
                   help="state_delta: embodiment franka, actions = measured state differences, 0.8 s steps (the "
                        "official eval). command: embodiment franka_cart_action_key, actions = 8 recorded commanded "
                        "target poses + gripper commands per step, state zeroed, 0.533 s steps (8 frames at 15 fps), "
                        "as in the Droid_cart_action_key training entry with DROID's real 15 fps (Phase 4)")
    a = p.parse_args()
    device = "cuda"
    torch.cuda.set_device(0)
    os.makedirs(os.path.join(a.out_dir, "feats"), exist_ok=True)
    t_start = time.time()

    if not a.no_holdout_filter:
        E.ensure_metadata(a.data)
    if a.input == "command":
        emb_name, fps, extra = "franka_cart_action_key", 15 / 8, dict(action_source="action_key",
                                                                      action_key_layout="droid_cart")
    else:
        emb_name, fps, extra = E.EMBODIMENT, E.FPS, dict(action_source="state_delta")
    filt = None if a.no_holdout_filter else E.FILTER_SAMPLES_FUNC
    filt_kw = None if a.no_holdout_filter else E.FILTER_SAMPLES_FUNC_KWARGS
    ds = RobotVideoDataset(
        dataset_name="DROID_objectstore", data_path=None, cameras=E.CAMERAS, view_map=E.VIEW_MAP,
        embodiment_name=emb_name, raw_fps=E.RAW_FPS, fps=fps, pose_dim=E.POSE_DIM,
        gripper_dim=E.GRIPPER_DIM, joints_dim=E.JOINTS_DIM, intermediate_frames_fps=E.INTERMEDIATE_FRAMES_FPS,
        s3_profile=None, s3_prefix=a.data.rstrip("/") + "/", pad_size=E.PAD_SIZE, frames_per_clip=FULL,
        min_length_to_drop=E.MIN_LENGTH_TO_DROP, min_size=None, transform=make_transforms(**E.EVAL_AUGS),
        read_intermediate_frames=False, **extra,
        filter_samples_func=filt, filter_samples_func_kwargs=filt_kw)
    n_eps = len(ds.samples)
    print(f"episodes after filter ({'none' if a.no_holdout_filter else 'official holdout'}): {n_eps}", flush=True)

    ckpt = os.path.join(a.models_dir, f"wm-{a.size}", f"cooldown_{a.size}_{a.step}k.pth.tar")
    tmp = E.load_dir(a.models_dir, a.size, ckpt, a.encoder)
    try:
        wm = WorldModel.load_pretrained(tmp, load_decoder=False, device=device)
    finally:
        shutil.rmtree(tmp)
    wm.eval()
    wm.predictor_window_steps = 1
    wm.rollout_stop_gradient = True
    eid = E.embodiment_id(wm, emb_name)
    t_load = time.time() - t_start
    print(f"model loaded in {t_load:.0f}s; embodiment id {eid}; encoder_layernorm {wm.encoder_layernorm}", flush=True)

    rows, episodes = [], []
    err_all, ref_all, motion_all = [], [], []
    t_enc = t_roll = 0.0
    n_frames_encoded = 0
    for i in range(n_eps):
        path = ds.samples.iloc[ds.indices[i]].path
        meta_files = [f for f in os.listdir(os.path.join(a.data, path)) if f.startswith("metadata_")]
        meta = json.load(open(os.path.join(a.data, path, meta_files[0]))) if meta_files else {}
        try:
            (video, _, action, state, _, padding_mask, view_ids, dt, start, traj, emb) = load_episode(ds, i, a.seed + i)
        except Exception as e:  # report, do not hide
            print(f"  episode {i} {path}: load failed ({e!r})", flush=True)
            episodes.append({"i": i, "path": path, "status": f"load_failed: {e!r}"})
            continue
        tb = int(padding_mask.sum().item()) + 1
        tb = min(tb, action.shape[0], video.shape[2])
        view_names = [k for v in view_ids.tolist() for k, idx in E.VIEW_MAP.items() if idx == v]
        ep = {"i": i, "path": path, "uuid": meta.get("uuid"), "success": meta.get("success"),
              "task": meta.get("current_task"), "frames": tb, "views": view_names, "start_frame": int(start)}
        if tb < WIN:
            ep["status"] = f"too_short ({tb} < {WIN} steps)"
            episodes.append(ep)
            print(f"  episode {i}: {ep['status']}", flush=True)
            continue
        t0 = time.time()
        feats = encode(wm.encoder, video[:, :, :tb], device)            # [tb, V, h, w, C]
        torch.cuda.synchronize()
        t_enc += time.time() - t0
        n_frames_encoded += tb * feats.shape[1]
        torch.save(feats, os.path.join(a.out_dir, "feats", f"ep{i:03d}.pt"))
        vf = feats.to(device)
        if wm.encoder_layernorm:
            vf = F.layer_norm(vf.float(), (vf.size(-1),)).to(DTYPE)
        # per-frame feature change (a motion proxy for Phase 2): L1 between consecutive real frames, per view
        motion = per_view_l1(vf[1:], vf[:-1]).cpu().numpy()             # [tb-1, V]
        t0 = time.time()
        starts = np.arange(0, tb - WIN + 1)
        for b in range(0, len(starts), a.batch):
            ss = starts[b:b + a.batch]
            sl = lambda x: torch.stack([x[s:s + WIN] for s in ss])  # noqa: E731
            err, ref = rollout_windows(wm, sl(vf), sl(action[:tb]), sl(state[:tb]), sl(dt[:tb]), view_ids, eid,
                                       device)
            err_all.append(err.numpy())
            ref_all.append(ref.numpy())
            rows += [(i, int(s)) for s in ss]
        torch.cuda.synchronize()
        t_roll += time.time() - t0
        motion_all.append(motion)
        ep.update(status="ok", windows=len(starts), state=state[:tb, :7].numpy().round(5).tolist())
        episodes.append(ep)
        print(f"  episode {i}: {tb} steps, {len(starts)} windows, success={ep['success']} "
              f"(enc {t_enc:.0f}s, roll {t_roll:.0f}s total)", flush=True)

    ok_eps = [e for e in episodes if e.get("status") == "ok"]
    err = np.concatenate(err_all)
    ref = np.concatenate(ref_all)
    rows = np.array(rows)
    np.savez_compressed(os.path.join(a.out_dir, f"phase1_{a.size}_{a.step}k.npz"), episode=rows[:, 0],
                        window_start=rows[:, 1], err=err, ref=ref, ctx=CTX,
                        motion=np.concatenate(motion_all), motion_episode=np.concatenate(
                            [np.full(len(m), e["i"]) for m, e in zip(motion_all, ok_eps)]))
    ok = [e for e in episodes if e.get("status") == "ok"]
    summary = {
        "size": a.size, "checkpoint_step_k": int(a.step), "context_frames": CTX, "horizons": list(range(1, HMAX + 1)),
        "seconds_per_step": round(1 / fps, 4), "input": a.input, "embodiment": emb_name,
        "episodes_total": n_eps, "episodes_ok": len(ok),
        "episodes_skipped": [{k: e[k] for k in ("i", "path", "status")} for e in episodes if e.get("status") != "ok"],
        "windows": int(len(rows)),
        "mean_l1_by_horizon_all_windows": err.mean((0, 2)).round(5).tolist(),
        "mean_ref_by_horizon_all_windows": ref.mean((0, 2)).round(5).tolist(),
        "timing_s": {"load": round(t_load, 1), "encode": round(t_enc, 1), "rollout": round(t_roll, 1),
                     "total": round(time.time() - t_start, 1)},
        "frames_encoded": n_frames_encoded,
        "gpu_peak_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
        "gpu": torch.cuda.get_device_name(0),
    }
    json.dump(episodes, open(os.path.join(a.out_dir, f"phase1_{a.size}_{a.step}k_episodes.json"), "w"))
    json.dump(summary, open(os.path.join(a.out_dir, f"phase1_{a.size}_{a.step}k_summary.json"), "w"), indent=2)
    print(json.dumps({k: v for k, v in summary.items() if k != "episodes_skipped"}, indent=2), flush=True)
    print("PHASE1 done", flush=True)


if __name__ == "__main__":
    main()
