"""Phase 7: convert Stanford HYDRA (Open X-Embodiment, LeRobot v3 copy `lerobot/stanford_hydra_dataset`, MIT) into
the RoboJEPA episode format, at the PHASE5 action spec (embodiment `franka`, state_delta, 0.8 s steps).

Source facts (checked on the data, see PHASE7.md "Converter"):
  * 570 episodes, 10 fps, two 240x320 cameras: `image` (external, third person) and `wrist_image`. AV1 video, several
    episodes per mp4 file; `meta/episodes` gives each episode's file and [from, to) timestamps.
  * observation.state (8): [x, y, z, rx, ry, rz, 0, gripper width in m]. The euler angles are scipy extrinsic "xyz",
    the same convention as DROID's cartesian_position: the space-frame relative rotation R_{t+1} R_t^T of these
    angles matches the recorded rotation action at correlation 0.93 / 0.89 / 0.91 (other conventions: < 0.4).
    Positions are in meters (dpos vs action correlation 0.86 / 0.95 / 0.89).
  * Gripper width runs 0 to 0.081 m (Franka hand, 0.08 m = fully open); the open command raises it.

What the converter writes, per episode (one directory, read by the official RobotVideoDataset unchanged):
  * Only the 0.8 s step frames: source frames 0, 8, 16, ... (10 fps / 1.25 fps = 8). Video and state are both kept
    at exactly these frames, so the loader is run with raw_fps = fps = 1.25 (frame step 1, dt = 0.8 s).
  * recordings/MP4/left.mp4 (the external `image` camera, given DROID's "left" view slot) and wrist.mp4: the AV1
    source decoded by ffmpeg to RGB and re-encoded LOSSLESSLY (libx264rgb, qp 0) at a declared 5/4 fps. Unlike
    DROID, video and state have the same number of frames and frame k shows state k (LeRobot's alignment).
  * data.h5: cameras/{left,wrist}; trajectory/observation/robot_state/cartesian_position [T, 6] = state[0:6];
    gripper_position [T] = closedness = clip(1 - width / 0.08, 0, 1) (DROID: 0 open, 1 closed);
    joint_positions [T, 7] = zeros (HYDRA's LeRobot copy has no joints; state_delta does not read them);
    trajectory/action/cartesian_position = the measured pose again (placeholder; state_delta does not read it).
  * metadata_hydra.json (episode index, task, source frame count) and dataset_index.csv (column `path`).
Then the loader computes actions exactly as for DROID: xyz differences, euler xyz of R_{j+1} R_j^T, closedness delta.

    python p7_convert_hydra.py --src /workspace/hydra_src --dst /workspace/hydra
"""
import argparse, csv, json, os, subprocess

import h5py
import numpy as np
import pandas as pd

SRC_FPS, STEP = 10, 8
H, W = 240, 320
CAMS = {"observation.images.image": "left", "observation.images.wrist_image": "wrist"}
GRIP_OPEN_M = 0.08


def frames_of(path):
    """Yield RGB frames of a video, in order, decoded by ffmpeg."""
    p = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-i", path, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                         stdout=subprocess.PIPE)
    n = H * W * 3
    while True:
        b = p.stdout.read(n)
        if len(b) < n:
            break
        yield np.frombuffer(b, np.uint8).reshape(H, W, 3)
    p.wait()
    assert p.returncode == 0, path


def write_video(frames, out):
    p = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                        "-framerate", "5/4", "-i", "-", "-c:v", "libx264rgb", "-qp", "0", "-preset", "veryfast",
                        "-pix_fmt", "rgb24", out], input=np.stack(frames).tobytes())
    assert p.returncode == 0, out
    pr = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets", "-show_entries",
                         "stream=avg_frame_rate,nb_read_packets", "-of", "csv=p=0", out],
                        capture_output=True, text=True).stdout.strip().split(",")
    assert pr[0] == "5/4" and int(pr[1]) == len(frames), (out, pr, len(frames))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    a = ap.parse_args()
    eps = pd.read_parquet(os.path.join(a.src, "meta/episodes/chunk-000/file-000.parquet"))
    data = pd.concat([pd.read_parquet(os.path.join(a.src, "data", c, f))
                      for c in sorted(os.listdir(os.path.join(a.src, "data")))
                      for f in sorted(os.listdir(os.path.join(a.src, "data", c)))])
    data = data.sort_values("index").reset_index(drop=True)
    os.makedirs(a.dst, exist_ok=True)
    info = {}
    for _, e in eps.iterrows():
        i, L = int(e["episode_index"]), int(e["length"])
        rows = data.iloc[int(e["dataset_from_index"]):int(e["dataset_to_index"])]
        assert len(rows) == L and (rows["episode_index"].values == i).all() and \
            (rows["frame_index"].values == np.arange(L)).all(), i
        keep = np.arange(0, L, STEP)
        S = np.stack(rows["observation.state"].values)[keep].astype(np.float64)
        info[i] = dict(path=f"ep_{i:04d}", L=L, keep=keep, S=S, task=str(e["tasks"][0]), frames={})
        assert np.all(S[:, 6] == 0), i
        for key in CAMS:
            f0 = int(round(float(e[f"videos/{key}/from_timestamp"]) * SRC_FPS))
            f1 = int(round(float(e[f"videos/{key}/to_timestamp"]) * SRC_FPS))
            assert f1 - f0 == L, (i, key, f0, f1, L)
            info[i][key] = (int(e[f"videos/{key}/chunk_index"]), int(e[f"videos/{key}/file_index"]), f0)

    def write_cam(i, key):
        r = info[i]
        fr = r["frames"].pop(key)
        assert len(fr) == len(r["keep"]), (i, key, len(fr), len(r["keep"]))
        d = os.path.join(a.dst, r["path"], "recordings", "MP4")
        os.makedirs(d, exist_ok=True)
        write_video(fr, os.path.join(d, f"{CAMS[key]}.mp4"))
        r.setdefault("cams_done", []).append(key)

    def write_h5(i):
        r = info[i]
        d = os.path.join(a.dst, r["path"])
        S = r["S"]
        grip = np.clip(1.0 - S[:, 7] / GRIP_OPEN_M, 0.0, 1.0)
        with h5py.File(os.path.join(d, "data.h5"), "w") as f:
            for cam in CAMS.values():
                f.create_dataset(f"cameras/{cam}", data=f"recordings/MP4/{cam}".encode())
            rs = "trajectory/observation/robot_state/"
            f.create_dataset(rs + "cartesian_position", data=S[:, :6])
            f.create_dataset(rs + "gripper_position", data=grip)
            f.create_dataset(rs + "joint_positions", data=np.zeros((len(S), 7)))
            f.create_dataset("trajectory/action/cartesian_position", data=S[:, :6])
            f.create_dataset("trajectory/action/gripper_position", data=grip)
        json.dump({"episode_index": i, "task": r["task"], "source_frames": r["L"], "steps": len(S),
                   "source": "lerobot/stanford_hydra_dataset"}, open(os.path.join(d, "metadata_hydra.json"), "w"))
        r["done"] = True

    # Layout: each camera's mp4 files, read in order, are all episodes back to back in episode order (frame totals
    # match the dataset exactly). The per-episode file/timestamp metadata is NOT used for placement: in this copy the
    # last episode listed for each file actually starts the next file (found on the pod, Phase 7 fix 2). The
    # metadata placement is compared with the cumulative one and the mismatches reported; every episode boundary
    # must also be a scene cut (large frame difference), which checks the layout from the pixels themselves.
    order = sorted(info)
    starts = np.concatenate([[0], np.cumsum([info[i]["L"] for i in order])[:-1]])
    gstart = dict(zip(order, starts.tolist()))
    for key in CAMS:
        files = sorted({v[key][:2] for v in info.values()})
        paths = [os.path.join(a.src, "videos", key, f"chunk-{c:03d}", f"file-{fi:03d}.mp4") for c, fi in files]
        # metadata placement vs cumulative placement
        offs, mism = {}, []
        for (c, fi), pth in zip(files, paths):
            offs[(c, fi)] = None
        n_file = []
        diffs, g, k_ep = [], 0, 0
        prev_small = None
        cur = order[0]
        info[cur]["frames"][key] = []
        for pth in paths:
            n0 = g
            for fr in frames_of(pth):
                while g >= gstart[cur] + info[cur]["L"]:
                    write_cam(cur, key)
                    k_ep += 1
                    cur = order[k_ep]
                    info[cur]["frames"][key] = []
                if (g - gstart[cur]) % STEP == 0:
                    info[cur]["frames"][key].append(fr.copy())
                small = fr[::8, ::8].astype(np.int16)
                if prev_small is not None:
                    diffs.append(float(np.abs(small - prev_small).mean()))
                prev_small = small
                g += 1
            n_file.append(g - n0)
            print(f"{key} {pth}: {g - n0} frames", flush=True)
        write_cam(cur, key)
        assert k_ep == len(order) - 1 and g == sum(info[i]["L"] for i in order), (key, k_ep, g)
        # metadata check: global start implied by (file, from_timestamp) vs cumulative
        file_off = dict(zip(files, np.concatenate([[0], np.cumsum(n_file)[:-1]]).tolist()))
        for i in order:
            c, fi, f0 = info[i][key]
            if file_off[(c, fi)] + f0 != gstart[i]:
                mism.append(i)
        diffs = np.array(diffs)  # diffs[j] = frame j+1 vs frame j
        bnd = np.array([gstart[i] - 1 for i in order[1:]])
        inner = np.delete(diffs, bnd)
        ratio = diffs[bnd] / max(np.median(inner), 1e-6)
        print(f"{key}: metadata placement differs from cumulative for {len(mism)} episodes {mism}; "
              f"boundary frame diff / median in-episode diff: min {ratio.min():.1f}, median {np.median(ratio):.1f}; "
              f"boundaries below 3x: {int((ratio < 3).sum())} of {len(ratio)}; in-episode diffs above the median "
              f"boundary diff: {float((inner > np.median(diffs[bnd])).mean()):.4f}", flush=True)
        # wrist views at an episode's end and the next one's start can look alike, so the test is: nearly every
        # boundary is a clear jump, and almost no in-episode step is as large as a typical boundary
        assert (ratio > 3).mean() >= 0.99 and (inner > np.median(diffs[bnd])).mean() < 0.01, \
            "episode boundaries are not scene cuts: layout is wrong"
    for i in info:
        assert sorted(info[i].get("cams_done", [])) == sorted(CAMS), i
        write_h5(i)
    done = sorted(i for i, r in info.items() if r.get("done"))
    assert len(done) == len(info), (len(done), len(info))
    with open(os.path.join(a.dst, "dataset_index.csv"), "w", newline="") as fh:
        csv.writer(fh).writerows([["path"]] + [[info[i]["path"]] for i in done])
    steps = [len(info[i]["keep"]) for i in done]
    print(f"converted {len(done)} episodes; steps per episode min {min(steps)} median {int(np.median(steps))} "
          f"max {max(steps)}; total steps {sum(steps)}", flush=True)


if __name__ == "__main__":
    main()
