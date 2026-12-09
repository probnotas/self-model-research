"""Rung 14: arm attribution with motor current, in simulation (MuJoCo, CPU). Simulation only, never hardware.

One episode = a torque-controlled Franka Panda doing pick-and-place with a computed-torque controller that
uses the NOMINAL (healthy) model. A condition (body fault or world event) starts at onset. A generalized-
momentum observer on the nominal model gives the unexplained joint torque r(t). See RUNG14.md for the spec.

Usage:
  python arm14.py smoke          # debug seeds only (149000+), prints a few numbers
  python arm14.py tune           # tuning seeds only: strength matching -> results/strengths.json
  python arm14.py heldout        # held-out seeds, frozen strengths -> results/heldout.json
"""
import json, os, sys, time
import numpy as np
import mujoco

HERE = os.path.dirname(os.path.abspath(__file__))
XML = os.path.join(HERE, "model", "panda_arm.xml")
RES = os.path.join(HERE, "results")

# ---------------- fixed constants (RUNG14.md "Setup") ----------------
DT = 0.001
T_END = 7.0
PEAK = np.array([87, 87, 87, 87, 12, 12, 12], float)      # Nm, Panda rated peak torques
I_PEAK = 10.0                                              # A, nominal full-scale current (all joints)
KT_NOM = PEAK / I_PEAK                                     # Nm/A, nominal torque constants
CUR_NOISE = 0.02                                           # 2% of full-scale current, Gaussian, per sample
FC = 0.04 * PEAK                                           # Coulomb friction (unmodeled), Nm
FV = 0.01 * PEAK                                           # viscous friction (unmodeled), Nm per rad/s
V_EPS = 0.02                                               # rad/s, tanh smoothing of Coulomb friction
KP, KD = 400.0, 40.0                                       # computed-torque gains (wn 20 rad/s, zeta 1)
K_OBS = 50.0                                               # momentum-observer gain, 1/s
BOX_MASS = 0.5                                             # kg
BOX_SIDE = 0.05                                            # m (inertia of the box)
WEAK_KT = 0.7
FRIC_MULT = 5.0
LINK_MASS = 1.0                                            # kg added at the link's centre of mass
T_GRASP, T_RELEASE = 1.75, 6.25
ONSET_LO, ONSET_HI = 2.5, 3.6                              # mid-move onset window
WIN = (0.2, 2.0)                                           # scoring window after onset, s
MATCH_WIN = 1.0                                            # matching window after onset, s
BUMP_DUR = 0.2

BODY = ["weak_motor", "joint_friction", "link_mass"]
WORLD = ["bump", "pull", "heavy_object", "slip"]
CONDS = ["healthy"] + BODY + WORLD
SEED_BASE = dict(tune=160000, heldout=170000, debug=149000)  # disjoint: debug 149000-156002 (used by smoke), tune 160000-167029, held-out 170000-177029

# phase schedule: (t0, t1, from_waypoint, to_waypoint)
SCHED = [(0.0, 1.0, "home", "pre"), (1.0, 1.6, "pre", "grasp"), (1.6, 1.9, "grasp", "grasp"),
         (1.9, 2.5, "grasp", "pre"), (2.5, 5.7, "pre", "place_above"), (5.7, 6.2, "place_above", "place"),
         (6.2, 6.3, "place", "place"), (6.3, 7.0, "place", "place_above")]
Q_HOME = np.array([0, 0, 0, -1.57079, 0, 1.57079, -0.7853])
Q_LO = np.array([-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973]) + 0.05
Q_HI = np.array([2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973]) - 0.05


def seed_of(split, cond, i):
    return SEED_BASE[split] + 1000 * CONDS.index(cond) + i


# ---------------- model helpers ----------------
def load():
    m = mujoco.MjModel.from_xml_path(XML)
    return m, mujoco.MjData(m)


def set_payload(m, mass):
    b = m.body("payload").id
    mass = max(mass, 1e-6)
    m.body_mass[b] = mass
    m.body_inertia[b] = mass * (2 * BOX_SIDE ** 2) / 12.0


def ik(m, d, pos, q0, iters=200):
    """Damped least squares IK for the tcp site: position pos, hand pointing straight down."""
    sid = m.site("tcp").id
    q = q0.copy()
    Rt = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]], float)  # z down
    jp, jr = np.zeros((3, 7)), np.zeros((3, 7))
    for _ in range(iters):
        d.qpos[:] = q
        mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d)
        ep = pos - d.site_xpos[sid]
        R = d.site_xmat[sid].reshape(3, 3)
        eo = 0.5 * (np.cross(R[:, 0], Rt[:, 0]) + np.cross(R[:, 1], Rt[:, 1]) + np.cross(R[:, 2], Rt[:, 2]))
        e = np.r_[ep, eo]
        if np.linalg.norm(e) < 1e-5:
            break
        mujoco.mj_jacSite(m, d, jp, jr, sid)
        J = np.r_[jp, jr]
        dq = J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), e)
        dq += 0.05 * (np.eye(7) - np.linalg.pinv(J) @ J) @ (Q_HOME - q)  # null space toward home
        q = np.clip(q + dq, Q_LO, Q_HI)
    return q, float(np.linalg.norm(e))


def waypoints(m, d, rng):
    bx, by = rng.uniform(0.40, 0.60), rng.uniform(-0.35, -0.10)
    px, py = rng.uniform(0.40, 0.60), rng.uniform(0.10, 0.35)
    z_tab, z_up = 0.10, 0.30
    wp = {"home": Q_HOME.copy()}
    wp["pre"], e1 = ik(m, d, np.array([bx, by, z_up]), Q_HOME)
    wp["grasp"], e2 = ik(m, d, np.array([bx, by, z_tab]), wp["pre"])
    wp["place_above"], e3 = ik(m, d, np.array([px, py, z_up]), wp["pre"])
    wp["place"], e4 = ik(m, d, np.array([px, py, z_tab]), wp["place_above"])
    return wp, max(e1, e2, e3, e4)


def desired(t, wp):
    for t0, t1, a, b in SCHED:
        if t0 <= t < t1 or (t1 == SCHED[-1][1] and t >= t1):
            T = t1 - t0
            s = min(max((t - t0) / T, 0.0), 1.0)
            h = 10 * s**3 - 15 * s**4 + 6 * s**5
            hd = (30 * s**2 - 60 * s**3 + 30 * s**4) / T
            hdd = (60 * s - 180 * s**2 + 120 * s**3) / T**2
            D = wp[b] - wp[a]
            return wp[a] + h * D, hd * D, hdd * D
    raise ValueError(t)


# ---------------- one episode ----------------
def episode(seed, cond, strength=None, apply=True, keep_r=False):
    """apply=False: identical random draws (trajectory, onset, joint, direction, noise), no condition."""
    rng = np.random.default_rng(seed)
    noise_rng = np.random.default_rng(seed + 7_000_000)
    m, d = load()          # true plant
    mn, dn = load()        # nominal model (observer + controller)
    wp, ik_err = waypoints(mn, dn, rng)
    joint = int(rng.integers(0, 6))                         # faulted joint index 0..5 (= joints 1..6)
    onset = float(rng.uniform(ONSET_LO, ONSET_HI))
    fdir = rng.normal(size=3); fdir /= np.linalg.norm(fdir)
    if cond == "heavy_object":
        onset = T_GRASP
    hand = m.body("hand").id
    payload = m.body("payload").id
    sid = mn.site("tcp").id

    kt_ratio = np.ones(7)          # true Kt / nominal Kt
    fc, fv = FC.copy(), FV.copy()
    d.qpos[:] = wp["home"]; d.qvel[:] = 0
    set_payload(m, 0); set_payload(mn, 0)
    n = int(round(T_END / DT))
    S = np.zeros((2, 7)); r = np.zeros((2, 7)); p0 = None; Mprev = None
    i_on = int(round(onset / DT))
    w0, w1 = i_on + int(WIN[0] / DT), i_on + int(WIN[1] / DT)
    m0, m1 = i_on, i_on + int(MATCH_WIN / DT)
    b0 = i_on - 500
    R_all = np.zeros((n, 2, 7)) if keep_r else None
    Rw = np.zeros((w1 - w0, 2, 7)); Jw = np.zeros((w1 - w0, 6, 7))
    Rm = np.zeros((m1 - m0, 7)); Rb = np.zeros((500, 2, 7))
    M = np.zeros((7, 7)); jp, jr = np.zeros((3, 7)), np.zeros((3, 7))
    track = 0.0
    held_true = held_nom = False
    tau_prev = np.zeros((2, 7))
    for k in range(n):
        t = k * DT
        # ---- scheduled payload changes (grasp / release) ----
        if not held_nom and T_GRASP <= t < T_RELEASE:
            held_nom = held_true = True
            set_payload(mn, BOX_MASS)
            set_payload(m, BOX_MASS * (strength if (cond == "heavy_object" and apply) else 1.0))
        if held_nom and t >= T_RELEASE:
            held_nom = held_true = False
            set_payload(mn, 0); set_payload(m, 0)
        # ---- condition onset ----
        if k == i_on and apply:
            if cond == "weak_motor":
                kt_ratio[joint] = WEAK_KT
            elif cond == "joint_friction":
                fc[joint] *= FRIC_MULT; fv[joint] *= FRIC_MULT
            elif cond == "link_mass":
                m.body_mass[m.body(f"link{joint + 1}").id] += LINK_MASS
            elif cond == "slip":
                set_payload(m, 0)
        # ---- measurement: joint position and velocity (exact), nominal model terms ----
        q, qd = d.qpos.copy(), d.qvel.copy()
        dn.qpos[:] = q; dn.qvel[:] = qd
        mujoco.mj_forward(mn, dn)
        mujoco.mj_fullM(mn, dn, M)
        nb = dn.qfrc_bias.copy()
        # ---- momentum observer (two copies: torque from current, torque from command) ----
        p = M @ qd
        if p0 is None:
            p0 = p.copy(); Mprev = M.copy()
        Mdqd = (M - Mprev) / DT @ qd if k > 0 else np.zeros(7)
        Mprev = M.copy()
        for c in range(2):
            S[c] += (tau_prev[c] + Mdqd - nb + r[c]) * DT if k > 0 else 0.0
            r[c] = K_OBS * (p - p0 - S[c])
        # ---- controller (nominal model) ----
        qdes, qddes, qdddes = desired(t, wp)
        e, ed = qdes - q, qddes - qd
        track = max(track, float(np.abs(e).max())) if t < 6.2 else track
        tau_cmd = np.clip(M @ (qdddes + KP * e + KD * ed) + nb, -PEAK, PEAK)
        i_meas = tau_cmd / KT_NOM + noise_rng.normal(scale=CUR_NOISE * I_PEAK, size=7)
        tau_prev[0] = KT_NOM * i_meas         # with current
        tau_prev[1] = tau_cmd                 # without current (commanded torque only)
        # ---- record ----
        if keep_r:
            R_all[k] = r
        if b0 <= k < i_on:
            Rb[k - b0] = r
        if m0 <= k < m1:
            Rm[k - m0] = r[0]
        if w0 <= k < w1:
            Rw[k - w0] = r
            mujoco.mj_jacSite(mn, dn, jp, jr, sid)
            Jw[k - w0] = np.r_[jp, jr]
        # ---- plant ----
        fric = fc * np.tanh(qd / V_EPS) + fv * qd
        d.qfrc_applied[:] = kt_ratio * tau_cmd - fric
        d.xfrc_applied[:] = 0
        if apply and cond == "bump" and i_on <= k < i_on + int(BUMP_DUR / DT):
            s = np.sin(np.pi * (k - i_on) * DT / BUMP_DUR)
            d.xfrc_applied[hand, :3] = strength * s * fdir
        if apply and cond == "pull" and k >= i_on:
            d.xfrc_applied[hand, :3] = strength * fdir
        mujoco.mj_step(m, d)
        if not np.all(np.isfinite(d.qpos)):
            raise RuntimeError(f"nonfinite {cond} {seed}")
    return dict(cond=cond, seed=seed, joint=joint + 1, onset=onset, ik_err=ik_err, track_max=track,
                Rw=Rw, Jw=Jw, Rm=Rm, Rb=Rb, R_all=R_all)


# ---------------- scoring ----------------
def r2_fit(R, J):
    """Per step: fit r = J^T F by least squares; return R2 = 1 - |res|^2/|r|^2."""
    out = np.empty(len(R))
    for k in range(len(R)):
        A = J[k].T
        F, *_ = np.linalg.lstsq(A, R[k], rcond=None)
        res = R[k] - A @ F
        out[k] = 1 - (res @ res) / max(R[k] @ R[k], 1e-18)
    return out


def features(ep):
    f = {}
    for c, tag in ((0, "cur"), (1, "cmd")):
        R = ep["Rw"][:, c]
        f[f"score_{tag}"] = 1 - float(np.median(r2_fit(R, ep["Jw"])))
    R = ep["Rw"][:, 0]
    # secondary (pre-declared): largest-joint share, persistence
    a = np.abs(R)
    f["maxshare"] = float(np.median(a.max(1) / np.maximum(a.sum(1), 1e-12)))
    nr = np.linalg.norm(R, axis=1)
    k1 = int((1.0 - WIN[0]) / DT)
    f["persist"] = float(nr[k1:].mean() / max(nr[:k1].mean(), 1e-12))
    # exploratory (pre-declared, not used for the decision)
    f["score_force3"] = 1 - float(np.median(r2_fit(R, ep["Jw"][:, :3, :])))
    Rd = R - ep["Rb"][:, 0].mean(0)
    f["score_basesub"] = 1 - float(np.median(r2_fit(Rd, ep["Jw"])))
    f["rnorm_win"] = float(nr.mean())
    return f


def matched_size(ep, ep_h):
    """RMS over the 1 s after onset of |r_cond - r_healthy| (same seed index => same trajectory and noise)."""
    D = ep["Rm"] - ep_h["Rm"]
    return float(np.sqrt((np.linalg.norm(D, axis=1) ** 2).mean()))


# ---------------- drivers ----------------
def run_one(args):
    split, cond, i, strength = args
    seed = seed_of(split, cond, i)
    ep = episode(seed, cond, strength, apply=True)
    eph = episode(seed, cond, strength, apply=False)   # paired: same draws, no condition
    out = dict(cond=cond, i=i, seed=seed, joint=ep["joint"], onset=ep["onset"], ik_err=ep["ik_err"],
               track_max=ep["track_max"], size=matched_size(ep, eph))
    out.update(features(ep))
    return out


def run_many(jobs, procs=8):
    from multiprocessing import Pool
    with Pool(procs) as pool:
        return pool.map(run_one, jobs, chunksize=1)


def tune():
    """Tuning seeds only. Target = median matched size over all body-fault tuning episodes (pooled)."""
    N = 30
    body = run_many([("tune", c, i, None) for c in BODY for i in range(N)])
    target = float(np.median([o["size"] for o in body]))
    per_body = {c: float(np.median([o["size"] for o in body if o["cond"] == c])) for c in BODY}
    log = dict(target=target, body_median=per_body, events={})
    init = dict(bump=200.0, pull=20.0, heavy_object=2.0)
    for ev, s0 in init.items():
        s, hist = s0, []
        for it in range(8):
            res = run_many([("tune", ev, i, s) for i in range(N)])
            med = float(np.median([o["size"] for o in res]))
            hist.append(dict(strength=s, median_size=med, ratio=med / target))
            print(f"tune {ev} it{it} strength {s:.4g} median {med:.4g} ratio {med/target:.3f}", flush=True)
            if abs(med / target - 1) <= 0.25 and it >= 1 or abs(med / target - 1) <= 0.10:
                break
            if ev == "heavy_object":   # size scales with (multiplier - 1)
                s = 1 + (s - 1) * target / med
            else:
                s = s * target / med
        log["events"][ev] = dict(strength=hist[-1]["strength"], ratio=hist[-1]["ratio"], history=hist,
                                 within_25pct=abs(hist[-1]["ratio"] - 1) <= 0.25)
    res = run_many([("tune", "slip", i, None) for i in range(N)])
    med = float(np.median([o["size"] for o in res]))
    log["events"]["slip"] = dict(strength=None, ratio=med / target, median_size=med,
                                 within_25pct=abs(med / target - 1) <= 0.25,
                                 note="not tunable: fixed by the 0.5 kg box")
    json.dump(log, open(os.path.join(RES, "strengths.json"), "w"), indent=1)
    print(json.dumps({k: (v["strength"], round(v["ratio"], 3)) for k, v in log["events"].items()}))


def heldout():
    st = json.load(open(os.path.join(RES, "strengths.json")))
    N = 30
    jobs = [("heldout", c, i, (st["events"][c]["strength"] if c in st["events"] else None))
            for c in CONDS for i in range(N)]
    t0 = time.time()
    res = run_many(jobs)
    json.dump(dict(strengths=st, episodes=res), open(os.path.join(RES, "heldout.json"), "w"), indent=0)
    print(f"held-out done: {len(res)} episodes, {time.time()-t0:.0f}s")


if __name__ == "__main__":
    mode = sys.argv[1]
    os.makedirs(RES, exist_ok=True)
    if mode == "tune":
        tune()
    elif mode == "heldout":
        heldout()
    elif mode == "smoke":
        S0 = dict(bump=200.0, pull=20.0, heavy_object=2.0)
        jobs = [("debug", c, i, S0.get(c)) for c in CONDS for i in range(3)]
        t0 = time.time()
        res = run_many(jobs)
        for o in res:
            print(f"{o['cond']:15s} j{o['joint']} size {o['size']:7.3f} score {o['score_cur']:.3f}/{o['score_cmd']:.3f} "
                  f"f3 {o['score_force3']:.3f} bs {o['score_basesub']:.3f} share {o['maxshare']:.2f} "
                  f"ik {o['ik_err']:.1e} trk {o['track_max']:.3f} |r| {o['rnorm_win']:.2f}")
        print(f"{time.time()-t0:.1f}s")
