"""Rung 17 demo clip: body vs world on the simulated Unitree G1 (MuJoCo Playground G1, MJX). SIMULATION ONLY.

Re-simulates the WHOLE held-out batch with qpos recorded (same specs and batch padding as the held-out run),
recomputes each episode's logit with the frozen logistic, and only uses episodes whose re-simulated logit agrees
with the stored held-out logit (same sign, |diff| < 0.05) and whose stored decision is correct. Picks the first
such episode (lowest seed index) of the body and world conditions in RUNS. Renders on the pod (MUJOCO_GL=egl).

    MUJOCO_GL=egl python clip17.py            # -> results/clip17.mp4, results/clip17_info.json, results/poster17.jpg
"""
import json, os, subprocess, sys
import numpy as np

os.environ.setdefault("MUJOCO_GL", "egl")
import g1_17 as G       # noqa: E402
import mujoco           # noqa: E402
from PIL import Image, ImageDraw, ImageFont    # noqa: E402

W, H, FPS = 1280, 720, 30
PRE_S, POST_S = 2.0, 1.5
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_B = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
RED, BLUE, GREY = (190, 40, 40), (30, 90, 170), (70, 70, 70)
RUNS = [("weak", "Run 1: one leg's motors weakened", "Leg motors weakened (stiffness x{s})", RED),
        ("fric_local", "Run 2: walks onto a slippery patch", "Slippery patch (friction x{s})", BLUE)]


def font(size, bold=False):
    return ImageFont.truetype(FONT_B if bold else FONT, size)


def label(img, lines):
    im = Image.fromarray(img)
    dr = ImageDraw.Draw(im, "RGBA")
    for text, (x, y), size, rgb, boxed in lines:
        f = font(size, boxed)
        if boxed:
            bb = dr.textbbox((x, y), text, font=f)
            dr.rounded_rectangle((bb[0] - 12, bb[1] - 8, bb[2] + 12, bb[3] + 8), 8, fill=(255, 255, 255, 225),
                                 outline=rgb + (255,), width=3)
        dr.text((x, y), text, font=f, fill=rgb + (255,))
    return np.asarray(im)


def write_mp4(path, frames):
    h, w = frames[0].shape[:2]
    p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
                          "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
                          "-movflags", "+faststart", path], stdin=subprocess.PIPE)
    for f in frames:
        p.stdin.write(np.ascontiguousarray(f).tobytes())
    p.stdin.close()
    assert p.wait() == 0


class G1Renderer:
    def __init__(self, mj_model, leg_bodies):
        m = mj_model
        m.vis.global_.offwidth, m.vis.global_.offheight = W, H
        m.vis.map.zfar = 200.0
        self.m, self.d = m, mujoco.MjData(m)
        self.r = mujoco.Renderer(m, H, W)
        self.r.scene.flags[mujoco.mjtRndFlag.mjRND_SKYBOX] = 0
        self.cam = mujoco.MjvCamera()
        self.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        self.cam.trackbodyid = 1
        self.cam.distance, self.cam.azimuth, self.cam.elevation = 3.6, 135.0, -18.0
        self.rgba0 = m.geom_rgba.copy()
        self.leg_geoms = [np.flatnonzero(np.isin(m.geom_bodyid, b)) for b in leg_bodies]

    def frame(self, q, red_leg=None, patch=None):
        m = self.m
        m.geom_rgba[:] = self.rgba0
        if red_leg is not None:
            m.geom_rgba[self.leg_geoms[red_leg]] = [0.85, 0.15, 0.15, 1.0]
        self.d.qpos[:] = q
        mujoco.mj_forward(m, self.d)
        self.r.update_scene(self.d, self.cam)
        if patch is not None:                       # slippery corridor drawn as a thin translucent blue slab
            pc, u = patch
            L = 40.0
            c = np.r_[pc + u * (L / 2 - G.PATCH_R), 0.002]
            ang = np.arctan2(u[1], u[0])
            R = np.array([[np.cos(ang), -np.sin(ang), 0], [np.sin(ang), np.cos(ang), 0], [0, 0, 1]])
            sc = self.r.scene
            g = sc.geoms[sc.ngeom]
            mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_BOX, np.array([L / 2, G.PATCH_R, 0.002]), c,
                                R.reshape(-1), np.array([0.25, 0.5, 0.95, 0.35], np.float32))
            sc.ngeom += 1
        return self.r.render()


def main():
    E = G.setup()
    RES = G.RES
    strength = json.load(open(os.path.join(RES, "strengths.json")))["chosen"]
    lg = json.load(open(os.path.join(RES, "logistic.json")))
    ref = json.load(open(os.path.join(RES, "healthy_ref.json")))
    stored = {r["seed"]: r for r in json.load(open(os.path.join(RES, "heldout_rows.json")))}
    an = json.load(open(os.path.join(RES, "analysis.json")))
    specs = [G.spec("heldout", c, i) for c in G.CONDS for i in range(G.N)]
    rec = G.simulate(specs, True, strength, record_q=True)
    wins = G.episode_windows(rec, specs, G.models())
    agree, chosen = 0, {}
    for n, (sp, w) in enumerate(zip(specs, wins)):
        f = G.features(w, ref)
        s = stored[sp["seed"]]
        if f is None or s.get("logit") is None:
            continue
        logit = float(G.apply_logistic(lg, np.array([[f[k] for k in G.FEATURES]]))[0])
        ok = abs(logit - s["logit"]) < 0.05 and (logit > 0) == (s["logit"] > 0)
        agree += ok
        correct = (s["logit"] > 0) == (sp["cond"] in G.BODYC)
        if ok and correct and sp["cond"] not in chosen:
            chosen[sp["cond"]] = (n, logit, w)
    print(f"  re-simulated logits agreeing with stored held-out: {agree}", flush=True)
    for c, *_ in RUNS:
        assert c in chosen, f"no correct, reproducible held-out episode for {c}"

    names = [mujoco.mj_id2name(E["env"].mj_model, mujoco.mjtObj.mjOBJ_BODY, b) for b in range(E["env"].mj_model.nbody)]
    leg_bodies = [[b for b, nm in enumerate(names) if nm and nm.startswith(f"{s}_") and
                   any(k in nm for k in ("hip", "knee", "ankle"))] for s in ("left", "right")]
    ren = G1Renderer(E["env"].mj_model, leg_bodies)
    info, panels_meta = [], []
    for c, title, marker, col in RUNS:
        n, logit, w = chosen[c]
        sp = specs[n]
        tc, ts = sp["tc"], sp["tc"] + G.B1
        t_dec = ts + int(round(w["t_move"] / G.DT)) + G.WIN if w["after"] is not None else ts
        xy = rec["xy"][n]
        d = xy[tc] - xy[tc - G.PRE]
        patch = (xy[tc], d / max(np.linalg.norm(d), 1e-6)) if c == "fric_local" else None
        it = dict(cond=c, seed=sp["seed"], leg=sp["leg"], strength=strength[c], tc_s=tc * G.DT, step_s=ts * G.DT,
                  decision_s=t_dec * G.DT, logit=logit, p_body=float(1 / (1 + np.exp(-logit))),
                  decision="BODY" if logit > 0 else "WORLD", fell=bool(rec["fell"][n].any()))
        info.append(it)
        panels_meta.append((n, title, marker.format(s=strength[c]), col, patch))
        print(" ", it, flush=True)
    len_s = max(it["decision_s"] - it["tc_s"] for it in info) + PRE_S + POST_S + 1.5
    acc_txt = (f"Simulation: Unitree G1 model (MuJoCo Playground). Held-out accuracy "
               f"{100 * an['accuracy']:.1f}% ({sum(v['correct'] for k, v in an['per_condition'].items() if k != 'healthy')}"
               f"/{an['n_body'] + an['n_world']}), AUROC {an['auroc']:.3f}.")
    frames = []
    for j in range(int(len_s * FPS)):
        tv = j / FPS
        row = []
        for (n, title, marker, col, patch), it in zip(panels_meta, info):
            t = it["tc_s"] - PRE_S + tv
            k = min(max(int(round(t / G.DT)), 0), G.T - 1)
            on = t >= it["tc_s"]
            img = ren.frame(rec["q"][n, k], red_leg=it["leg"] if (it["cond"] == "weak" and on) else None,
                            patch=patch if on else None)
            L = [(title, (30, 24), 34, (25, 25, 25), True), (f"t = {t:5.1f} s", (1100, 30), 24, GREY, False),
                 (acc_txt, (30, 686), 17, GREY, False)]
            if it["tc_s"] <= t < it["tc_s"] + 3.0:
                L.append((marker, (30, 94), 26, col, True))
            if not on:
                L.append(("Self-model: watching", (30, 612), 28, (90, 90, 90), False))
            elif t < it["decision_s"]:
                msg = "Self-model: gathering evidence"
                if t >= it["step_s"]:
                    msg += " (turn: does it follow the robot?)"
                L.append((msg, (30, 612), 28, (90, 90, 90), False))
            else:
                txt = "BODY: flag for repair" if it["decision"] == "BODY" else "WORLD: don't change the robot"
                L.append((txt, (30, 596), 38, RED if it["decision"] == "BODY" else BLUE, True))
            row.append(label(img, L))
        frames.append(np.concatenate(row, 1))
    out = os.path.join(RES, "clip17.mp4")
    write_mp4(out, frames)
    Image.fromarray(frames[int((PRE_S + 1.0) * FPS)]).resize((1280, 360)).save(os.path.join(RES, "poster17.jpg"),
                                                                               quality=85)
    json.dump(dict(runs=info, agree=agree, clip=dict(pre_s=PRE_S, len_s=len_s, fps=FPS, panel=[W, H])),
              open(os.path.join(RES, "clip17_info.json"), "w"), indent=1)
    print("wrote", out, flush=True)


if __name__ == "__main__":
    main()
