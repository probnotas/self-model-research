"""Shared rendering helpers for the demo clips (simulation only). MuJoCo offscreen rendering of Brax MJX Ant
qpos trajectories, labels drawn with Pillow (this ffmpeg build has no drawtext), MP4 via ffmpeg (H.264, 30 fps)."""
import subprocess
import numpy as np
import mujoco
from PIL import Image, ImageDraw, ImageFont

W, H, FPS = 1280, 720, 30
FONT = "/System/Library/Fonts/Helvetica.ttc"


def font(size, bold=False):
    return ImageFont.truetype(FONT, size, index=1 if bold else 0)


class AntRenderer:
    def __init__(self, mj_model):
        m = mj_model
        m.vis.global_.offwidth, m.vis.global_.offheight = W, H
        # floor: light-grey checker (so motion is visible with a tracking camera), larger visual plane
        t = int(m.mat_texid[m.geom_matid[0]][1])
        w, h, adr = int(m.tex_width[t]), int(m.tex_height[t]), int(m.tex_adr[t])
        nc = int(m.tex_nchannel[t])
        yy, xx = np.mgrid[0:h, 0:w]
        val = np.where(((yy // (h // 2)) + (xx // (w // 2))) % 2 == 0, 205, 178).astype(np.uint8)
        m.tex_data[adr:adr + w * h * nc] = np.repeat(val.reshape(-1), nc)
        m.geom_size[0, :2] = 200.0
        m.mat_texrepeat[m.geom_matid[0]] = [200.0, 200.0]        # 1 m squares
        m.mat_reflectance[:] = 0.0
        m.mat_specular[:] = 0.1
        m.light_diffuse[:] = 0.55
        m.light_specular[:] = 0.1
        m.vis.headlight.diffuse[:] = 0.35
        m.vis.headlight.ambient[:] = 0.25
        m.vis.map.zfar = 200.0
        self.m, self.d = m, mujoco.MjData(m)
        self.r = mujoco.Renderer(m, H, W)
        self.cam = mujoco.MjvCamera()
        self.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING     # fixed offset, follows the torso, never rotates
        self.cam.trackbodyid = 1
        self.cam.distance, self.cam.azimuth, self.cam.elevation = 5.5, 135.0, -25.0
        self.r.scene.flags[mujoco.mjtRndFlag.mjRND_SKYBOX] = 0

    def frame(self, q):
        self.d.qpos[:] = q
        mujoco.mj_forward(self.m, self.d)
        self.r.update_scene(self.d, self.cam)
        return self.r.render()


def label(img, lines):
    """lines: list of (text, (x, y), size, rgb, boxed)."""
    im = Image.fromarray(img)
    dr = ImageDraw.Draw(im, "RGBA")
    for text, (x, y), size, rgb, boxed in lines:
        f = font(size, bold=boxed)
        if boxed:
            bb = dr.textbbox((x, y), text, font=f)
            dr.rounded_rectangle((bb[0] - 12, bb[1] - 8, bb[2] + 12, bb[3] + 8), 8, fill=(255, 255, 255, 225),
                                 outline=rgb + (255,), width=3)
        dr.text((x, y), text, font=f, fill=rgb + (255,))
    return np.asarray(im)


def write_mp4(path, frames):
    h, w = frames[0].shape[:2]
    p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                          "-s", f"{w}x{h}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                          "-crf", "18", path], stdin=subprocess.PIPE)
    for f in frames:
        p.stdin.write(np.ascontiguousarray(f).tobytes())
    p.stdin.close()
    assert p.wait() == 0


def substep_index(t_s, dt_sub, n):
    return min(int(round(t_s / dt_sub)), n - 1)
