"""Phase 7: encode a dataset once with the frozen V-JEPA 2.1 ViT-G/384 encoder and cache everything the predictor
needs, so no condition ever re-runs the encoder (it is frozen in every condition).

Episodes are read exactly as in Phase 1 (phase1_imagination.load_episode: the official RobotVideoDataset with the
eval crop, whole episode from frame 0, deterministic camera, seed 2026 + i) and encoded with Phase 1's encode().
The PHASE5 action spec: embodiment `franka`, action_source state_delta, one step = 0.8 s.

Writes <out>/<name>/:
  feats.u16   raw encoder features (bf16 bits, C order), [F, V, 15, 20, 1664], episodes back to back
  meta.npz    ep_start, ep_len, shape, action [F, 64], state [F, 64], dt [F], views [V] (semantic ids), paths
  episodes.json  per-episode status
Layer norm (the model's encoder_layernorm) is applied at use time, as in Phase 1.

    python p7_cache.py --name hydra --data /workspace/hydra --raw-fps 1.25 --no-holdout-filter ...
"""
import argparse, json, os, shutil, sys, time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.environ.get("ROBO_JEPA", "/workspace/robo_jepa"))
import phase1_imagination as P1  # noqa: E402
from scripts.evals import eval_droid_holdout as E  # noqa: E402
from app.robo_jepa.datasets.robot_video_dataset import RobotVideoDataset  # noqa: E402
from app.robo_jepa.transforms import make_transforms  # noqa: E402
from app.robo_jepa.world_model import WorldModel  # noqa: E402


def make_dataset(data, raw_fps, holdout_filter):
    if holdout_filter:
        E.ensure_metadata(data)
    ifps = E.INTERMEDIATE_FRAMES_FPS if raw_fps == E.RAW_FPS else raw_fps
    return RobotVideoDataset(
        dataset_name="DROID_objectstore", data_path=None, cameras=E.CAMERAS, view_map=E.VIEW_MAP,
        embodiment_name=E.EMBODIMENT, raw_fps=raw_fps, fps=E.FPS, pose_dim=E.POSE_DIM,
        gripper_dim=E.GRIPPER_DIM, joints_dim=E.JOINTS_DIM, intermediate_frames_fps=ifps,
        s3_profile=None, s3_prefix=data.rstrip("/") + "/", pad_size=E.PAD_SIZE, frames_per_clip=P1.FULL,
        min_length_to_drop=E.MIN_LENGTH_TO_DROP, min_size=None, transform=make_transforms(**E.EVAL_AUGS),
        read_intermediate_frames=False, action_source="state_delta",
        filter_samples_func=E.FILTER_SAMPLES_FUNC if holdout_filter else None,
        filter_samples_func_kwargs=E.FILTER_SAMPLES_FUNC_KWARGS if holdout_filter else None)


def load_encoder(models_dir, encoder_path, device):
    ckpt = os.path.join(models_dir, "wm-22m", "cooldown_22m_150k.pth.tar")
    tmp = E.load_dir(models_dir, "22m", ckpt, encoder_path)
    try:
        wm = WorldModel.load_pretrained(tmp, load_decoder=False, device=device)
    finally:
        shutil.rmtree(tmp)
    wm.eval()
    return wm


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--raw-fps", type=float, default=E.RAW_FPS)
    p.add_argument("--no-holdout-filter", action="store_true")
    p.add_argument("--models-dir", required=True)
    p.add_argument("--encoder", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--max-episodes", type=int, default=0, help="debug only")
    p.add_argument("--check-video", action="store_true",
                   help="HYDRA: check the loader's frames equal the normalized source frames (crop is a no-op)")
    a = p.parse_args()
    device = "cuda"
    out = os.path.join(a.out, a.name)
    if os.path.exists(os.path.join(out, "meta.npz")):
        print(f"{out} exists, skipping", flush=True)
        return
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    ds = make_dataset(a.data, a.raw_fps, not a.no_holdout_filter)
    n_eps = len(ds.samples) if not a.max_episodes else min(a.max_episodes, len(ds.samples))
    wm = load_encoder(a.models_dir, a.encoder, device)
    # one pass: load, encode, append raw bf16 bits to feats.u16 (videos are never all held in memory)
    loaded, episodes = [], []
    fh = open(os.path.join(out, "feats.u16"), "wb")
    t_enc, views = 0.0, None
    for i in range(n_eps):
        path = ds.samples.iloc[ds.indices[i]].path
        try:
            (video, _, action, state, _, pm, view_ids, dt, start, _, _) = P1.load_episode(ds, i, a.seed + i)
        except Exception as e:  # report, do not hide
            print(f"  episode {i} {path}: load failed ({e!r})", flush=True)
            episodes.append({"i": i, "path": path, "status": f"load_failed: {e!r}"})
            continue
        tb = min(int(pm.sum().item()) + 1, action.shape[0], video.shape[2])
        if tb < P1.CTX + 1:
            episodes.append({"i": i, "path": path, "status": f"too_short ({tb})"})
            continue
        dtv = dt[:tb].float()
        assert torch.allclose(dtv, torch.full_like(dtv, 0.8), atol=1e-4), (path, dtv[:5])
        if views is None:
            views = view_ids.clone()
        assert torch.equal(view_ids, views), f"view order differs in {path}"
        if a.check_video and len(loaded) < 3:
            check_video(a.data, path, video[:, :, :tb])
        t1 = time.time()
        f = P1.encode(wm.encoder, video[:, :, :tb], device)  # [tb, V, h, w, C] bf16 CPU
        assert tuple(f.shape[2:]) == (15, 20, 1664), f.shape
        fh.write(f.contiguous().view(torch.int16).numpy().tobytes())
        t_enc += time.time() - t1
        episodes.append({"i": i, "path": path, "status": "ok", "steps": tb,
                         "views": view_ids.tolist(), "start_frame": int(start)})
        loaded.append((i, path, tb, action[:tb].float().numpy(), state[:tb].float().numpy(),
                       dt[:tb].float().numpy()))
        if len(loaded) % 25 == 0:
            print(f"  {len(loaded)} episodes ({t_enc:.0f}s encode, {time.time() - t0:.0f}s total)", flush=True)
    fh.close()
    lens = np.array([x[2] for x in loaded])
    starts = np.concatenate([[0], np.cumsum(lens)[:-1]])
    F_, V = int(lens.sum()), int(views.numel())
    assert os.path.getsize(os.path.join(out, "feats.u16")) == F_ * V * 15 * 20 * 1664 * 2
    np.savez(os.path.join(out, "meta.npz"), ep_start=starts, ep_len=lens,
             action=np.concatenate([x[3] for x in loaded]).astype(np.float32),
             state=np.concatenate([x[4] for x in loaded]).astype(np.float32),
             dt=np.concatenate([x[5] for x in loaded]).astype(np.float32), views=views.numpy(),
             shape=np.array([F_, V, 15, 20, 1664]),
             paths=np.array([x[1] for x in loaded]), ep_i=np.array([x[0] for x in loaded]))
    json.dump(episodes, open(os.path.join(out, "episodes.json"), "w"))
    print(f"{a.name}: {len(loaded)}/{n_eps} episodes ok, {F_} frames x {V} views, encode {t_enc:.0f}s, "
          f"total {time.time() - t0:.0f}s", flush=True)


def check_video(data, path, video):
    """For HYDRA: the loader's frames vs the source frames normalized by hand (the eval crop must be a no-op)."""
    import subprocess
    mean = torch.tensor((0.485, 0.456, 0.406)).view(3, 1, 1, 1) * 255
    std = torch.tensor((0.229, 0.224, 0.225)).view(3, 1, 1, 1) * 255
    for vi, cam in enumerate(["left", "wrist"]):
        raw = subprocess.run(["ffmpeg", "-loglevel", "error", "-i",
                              os.path.join(data, path, "recordings", "MP4", f"{cam}.mp4"),
                              "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True).stdout
        fr = torch.from_numpy(np.frombuffer(raw, np.uint8).reshape(-1, 240, 320, 3).copy()).float()
        fr = (fr.permute(3, 0, 1, 2) - mean) / std
        n = min(fr.shape[1], video.shape[2])
        d = (fr[:, :n] - video[:, vi, :n].float()).abs().max().item()
        print(f"  check_video {path} {cam}: loader frames {video.shape[2]}, file frames {fr.shape[1]}, "
              f"max abs diff (normalized units) {d:.4f}", flush=True)
        # the loader keeps T - 1 frames when video and state both have T (T - 1 actions); DROID's mp4s are 1 short
        assert fr.shape[1] - video.shape[2] in (0, 1) and d < 0.05, "HYDRA loader frames differ from the source"


if __name__ == "__main__":
    main()
