"""Rung 18: robustness of the Rung 17 (run 2) G1 body-vs-world classifier to sensor noise and rough terrain.
SIMULATION ONLY, never hardware. See PREREG.md. Nothing from Rung 17 is refit: the run-2 policy, self-models
(/workspace/g1_out), healthy reference and logistic (rung17_g1/results_run2) are used as they are.

    python g18.py sanity      # step 1: 128 normal walks per terrain level, no change, no noise -> fall rates
    python g18.py flat        # step 2: flat ground, new seeds; noise 0 / low / realistic / high applied to sensors
    python g18.py terrain L   # step 3: L in {mild, moderate}, no noise
    python g18.py combined    # step 4: realistic noise on the mild-terrain rollouts
    python g18.py refit       # follow-up only if realistic-noise accuracy < 75%: refit logistic on noisy TUNE episodes
    python g18.py report      # collect every condition into results/summary.json
"""
import json, os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("RES_NAME", "results_run2")                    # Rung 17 run-2 frozen files
sys.path.insert(0, os.path.join(HERE, "..", "rung17_g1"))
import g1_17 as G  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

RES = os.path.join(HERE, "results" if G.FULL else "results_smoke")
os.makedirs(RES, exist_ok=True)
G.SEED_BASE.update(r18=1800000, r18sanity=1850000)                  # new seeds, not Rung 17's
if not G.FULL:                                                       # smoke runs never touch test seeds
    G.SEED_BASE.update(r18=1890000, r18sanity=1895000)
CHANGES = ["weak", "damp", "fric_local", "fric_global", "force_local"]
N_SANITY = 128 if G.FULL else 8
STRENGTH = json.load(open(os.path.join(G.RES, "strengths.json")))["chosen"]
LOGISTIC = json.load(open(os.path.join(G.RES, "logistic.json")))
REF = json.load(open(os.path.join(G.RES, "healthy_ref.json")))

# ------------------------------------------------------------------ sensor noise (self-model + classifier only)
# 1x: joint pos 0.01 rad, joint vel 0.1 rad/s, IMU orientation 0.02 rad, IMU angular vel 0.05 rad/s,
# base linear vel 0.05 m/s. proprio() = [qpos(29), qvel(29), gravity in pelvis frame(3), gyro(3), body lin vel(3)].
# Orientation noise is applied as 0.02 per component of the unit gravity vector (small-angle equivalent).
NOISE_1X = np.r_[np.full(29, 0.01), np.full(29, 0.1), np.full(3, 0.02), np.full(3, 0.05), np.full(3, 0.05)]
NOISE_LEVELS = dict(none=0.0, low=0.5, realistic=1.0, high=2.0)


def add_noise(rec, specs, scale):
    """Gaussian sensor noise on the recorded proprio stream. s2[t] is the next step's s[t+1], so both come from one
    noisy stream (the same reading is never seen with two different noise draws). Seeded per episode and level."""
    if scale == 0:
        return rec
    out = dict(rec)
    s, s2 = rec["s"], rec["s2"]
    n_ep, T, D = s.shape
    assert D == len(NOISE_1X), D
    ns, ns2 = np.empty_like(s), np.empty_like(s2)
    for i, sp in enumerate(specs):
        r = np.random.default_rng([sp["seed"], int(round(scale * 100)), 18])
        z = r.standard_normal((T + 1, D)) * NOISE_1X * scale
        ns[i], ns2[i] = s[i] + z[:T], s2[i] + z[1:]
    out["s"], out["s2"] = ns.astype(s.dtype), ns2.astype(s2.dtype)
    return out


# ------------------------------------------------------------------ rough terrain (MuJoCo heightfield)
TERRAIN = dict(mild=0.02, moderate=0.04)          # max bump height (m)
HF_N, HF_HALF, HF_BASE = 640, 25.0, 0.1           # 640 x 640 cells over 50 x 50 m (7.8 cm cells)
SCENE_SRC = "scene_mjx_feetonly_rough_terrain.xml"


def terrain_heights(seed):
    """Random bumps in [0, 1] (scaled by the level's max height): smoothed white noise, about 20 cm across."""
    from scipy.ndimage import gaussian_filter
    r = np.random.default_rng([seed, 1818])
    h = gaussian_filter(r.standard_normal((HF_N, HF_N)), sigma=2.5, mode="wrap")
    h = (h - h.min()) / (h.max() - h.min())
    return h.astype(np.float32).ravel()


def setup_terrain():
    """Same G1 robot, policy and contact pairs as Rung 17, but the floor is a 50 x 50 m heightfield."""
    if "terrain" in G._E:
        return G._E
    from etils import epath
    from mujoco_playground._src.locomotion.g1 import g1_constants as consts
    src = epath.Path(consts.ROOT_PATH) / "xmls" / SCENE_SRC
    xml = src.read_text()
    old = [ln for ln in xml.splitlines() if "<hfield " in ln]
    assert len(old) == 1, old
    xml = xml.replace(old[0].strip(), f'<hfield name="hfield" nrow="{HF_N}" ncol="{HF_N}" '
                                       f'size="{HF_HALF} {HF_HALF} {TERRAIN["mild"]} {HF_BASE}"/>')
    dst = src.parent / "scene_r18_terrain.xml"
    dst.write_text(xml)
    consts.task_to_xml = lambda task: dst                 # joystick.G1Env reads the scene through this
    G.NAME = "G1JoystickRoughTerrain"
    G._E.clear()
    G.setup()
    m = G._E["env"].mj_model
    assert m.nhfield == 1 and m.hfield_nrow[0] == HF_N, (m.nhfield, m.hfield_nrow)
    G._E["terrain"] = True
    return G._E


def make_terrain_rollout(hmax):
    """Rung 17's rollout (g1_17.make_rollout), with a per-episode heightfield and the level's max height."""
    E = setup_terrain()
    env, pol = E["env"], E["pol"]
    hs = np.array(env.mjx_model.hfield_size, copy=True)
    hs[0, 2] = hmax
    m0 = env.mjx_model.replace(hfield_size=hs)
    fp = jnp.array(E["foot_pairs"])
    feet_sites = env._feet_site_id
    contact_adr = jnp.array([int(env.mj_model.sensor_adr[s]) for s in env._feet_floor_found_sensor])
    in_patch = lambda xy, pc, u: ((xy - pc) @ u >= -G.PATCH_R) & (
        jnp.abs((xy - pc)[..., 0] * u[1] - (xy - pc)[..., 1] * u[0]) <= G.PATCH_R)

    def one(key, ev):
        k_reset, k_noise = jax.random.split(key)
        mh = m0.replace(hfield_data=ev["hf"])
        env._mjx_model = mh
        st = env.reset(k_reset)
        env._mjx_model = m0
        yaw0 = G.yaw_of(st.data.qpos[3:7])
        c0 = dict(st=st, k=k_noise, pm=jnp.zeros(2), pc=jnp.zeros(2), u=jnp.array([1.0, 0.0]), hd=yaw0,
                  fallen=jnp.array(False))

        def step(c, t):
            st = c["st"]
            d = st.data
            xy = d.qpos[:2]
            pm = jnp.where(t == ev["tc"] - G.PRE, xy, c["pm"])
            dirv = xy - pm
            u_new = dirv / jnp.maximum(jnp.linalg.norm(dirv), 1e-6)
            pc = jnp.where(t == ev["tc"], xy, c["pc"])
            u = jnp.where(t == ev["tc"], u_new, c["u"])
            hd = jnp.where((t == ev["tc"] + G.B1) & ev["turn"], jnp.arctan2(u[1], u[0]) + G.TURN, c["hd"])
            on = t >= ev["tc"]
            feet = d.site_xpos[feet_sites, :2]
            feet_in = in_patch(feet, pc, u) & on
            torso_in = in_patch(xy, pc, u) & on
            g = jnp.where(on, ev["kp"], 1.0)
            gain = mh.actuator_gainprm.at[:, 0].multiply(g)
            bias = mh.actuator_biasprm.at[:, 1].multiply(g)
            damp = mh.dof_damping * jnp.where(on, ev["damp"], 1.0)
            local, glob = ev["fmode"] == 1, ev["fmode"] == 2
            one_ft = (ev["fmode"] == 3) & (jnp.arange(2) == ev["fleg"])
            fm = jnp.where(glob & on, ev["fric"], jnp.where((local | one_ft) & feet_in, ev["fric"], 1.0))
            pf = mh.pair_friction.at[fp, :2].multiply(fm[:, None])
            m_t = mh.replace(actuator_gainprm=gain, actuator_biasprm=bias, dof_damping=damp, pair_friction=pf)
            fon = on & ev["force_local"] & torso_in
            xf = jnp.zeros_like(d.xfrc_applied).at[E["pelvis"], :3].set(jnp.where(fon, ev["force"], 0.0))
            yaw = G.yaw_of(d.qpos[3:7])
            err = jnp.arctan2(jnp.sin(hd - yaw), jnp.cos(hd - yaw))
            cmd = jnp.array([jnp.where(jnp.abs(err) < 0.35, G.VX, 0.2), 0.0, jnp.clip(2.0 * err, -1.0, 1.0)])
            info = dict(st.info, command=cmd, step=jnp.zeros_like(st.info["step"]))
            st = st.replace(data=d.replace(xfrc_applied=xf), info=info)
            k, kn = jax.random.split(c["k"])
            base = jnp.clip(pol(st.obs), -1.0, 1.0)
            a = jnp.clip(base + G.ACTION_NOISE * jax.random.normal(kn, base.shape), -1.0, 1.0)
            env._mjx_model = m_t
            st2 = env.step(st, a)
            env._mjx_model = m0
            d2 = st2.data
            # fall test: pelvis height above the local ground (terrain adds at most hmax)
            z, up = d2.qpos[2] - hmax, G.quat_rot_inv(d2.qpos[3:7], jnp.array([0.0, 0.0, 1.0]))[2]
            fell = c["fallen"] | (z < 0.45) | (up < 0.3) | ~jnp.all(jnp.isfinite(d2.qpos))
            contact = d.sensordata[contact_adr] > 0
            rec = dict(s=G.proprio(d), s2=G.proprio(d2), a=a, contact=contact,
                       foot_v=(d2.site_xpos[feet_sites, :2] - feet) / G.DT, xy=xy, fell=fell, hd=hd,
                       torso_in=torso_in, feet_in=feet_in)
            return dict(st=st2, k=k, pm=pm, pc=pc, u=u, hd=hd, fallen=fell), rec

        return jax.lax.scan(step, c0, jnp.arange(G.T))[1]

    return jax.jit(jax.vmap(one))


def simulate_terrain(specs, level):
    E = setup_terrain()
    key = f"roll_{level}"
    if key not in E:
        E[key] = make_terrain_rollout(TERRAIN[level])
    batch = G.BATCH
    padded = specs + [specs[-1]] * ((-len(specs)) % batch)
    ev = G.ev_arrays(padded, True, STRENGTH)
    keys = jnp.stack([jax.random.PRNGKey(sp["seed"]) for sp in padded])
    out = []
    for b in range(0, len(padded), batch):
        sl = slice(b, b + batch)
        evb = {k: v[sl] for k, v in ev.items()}
        evb["hf"] = jnp.asarray(np.stack([terrain_heights(sp["seed"]) for sp in padded[sl]]))
        out.append(jax.tree_util.tree_map(np.asarray, E[key](keys[sl], evb)))
    return {k: np.concatenate([o[k] for o in out])[:len(specs)] for k in out[0]}


# ------------------------------------------------------------------ scoring (Rung 17 features, frozen logistic)
def score(rec, specs, noise, lg=LOGISTIC):
    rec = add_noise(rec, specs, NOISE_LEVELS[noise])
    wins = G.episode_windows(rec, specs, G.models())
    rows = []
    for sp, w in zip(specs, wins):
        f = G.features(w, REF)
        r = dict(sp, usable=f is not None, fell_any=w["fell_any"], fell_before_step=w["fell_before_step"],
                 **(f or {}))
        if f is not None and np.all(np.isfinite([f[k] for k in G.FEATURES])):
            r["logit"] = float(G.apply_logistic(lg, np.array([[f[k] for k in G.FEATURES]]))[0])
        rows.append(r)
    return rows


def summarize(rows, name):
    per = {}
    for c in ["healthy"] + CHANGES:
        rs = [r for r in rows if r["cond"] == c]
        u = [r for r in rs if r.get("logit") is not None]
        body = c in G.BODYC
        correct = sum((r["logit"] > 0) == body for r in u) if c != "healthy" else None
        per[c] = dict(n=len(rs), usable=len(u), correct=correct, falls=sum(r["fell_any"] for r in rs),
                      called_body=sum(r["logit"] > 0 for r in u),
                      median_logit=float(np.median([r["logit"] for r in u])) if u else None)
    ch = [per[c] for c in CHANGES]
    usable, correct, total = sum(p["usable"] for p in ch), sum(p["correct"] for p in ch), sum(p["n"] for p in ch)
    use = [r for r in rows if r.get("logit") is not None and r["cond"] in CHANGES]
    pos = [r["logit"] for r in use if r["cond"] in G.BODYC]
    neg = [r["logit"] for r in use if r["cond"] in G.WORLDC]
    h = per["healthy"]
    out = dict(condition=name, accuracy=correct / max(1, usable), correct=correct, usable=usable,
               accuracy_all=correct / max(1, total), total=total,
               auroc=G.auroc(pos, neg) if pos and neg else None,
               false_body_rate_normal=h["called_body"] / max(1, h["usable"]), per_condition=per)
    print(f"  {name}: accuracy {correct}/{usable} = {out['accuracy']:.3f} (all episodes {correct}/{total}), "
          f"AUROC {out['auroc']}, normal walks called body {h['called_body']}/{h['usable']}", flush=True)
    return out


def specs_main():
    return [G.spec("r18", c, i) for c in ["healthy"] + CHANGES for i in range(G.N)]


def save(name, obj):
    json.dump(obj, open(os.path.join(RES, name), "w"), indent=1)


# ------------------------------------------------------------------ steps
def step_sanity():
    out = {}
    specs = [dict(G.spec("r18sanity", "healthy", i)) for i in range(N_SANITY)]
    for level in TERRAIN:
        t0 = time.time()
        rec = simulate_terrain(specs, level)
        falls = int(rec["fell"][:, -1].sum())
        early = int(sum(rec["fell"][i, : sp["tc"] + G.B1].any() for i, sp in enumerate(specs)))
        out[level] = dict(n=len(specs), falls=falls, fall_rate=falls / len(specs), falls_before_step_test=early,
                          seconds=round(time.time() - t0))
        print(f"  sanity {level}: falls {falls}/{len(specs)} ({falls / len(specs):.1%}), {time.time() - t0:.0f} s",
              flush=True)
    save("sanity.json", out)


def step_flat():
    specs = specs_main()
    t0 = time.time()
    rec = G.simulate(specs, True, STRENGTH)
    print(f"  flat rollouts: {len(specs)} episodes, {time.time() - t0:.0f} s", flush=True)
    for nz in NOISE_LEVELS:
        rows = score(rec, specs, nz)
        save(f"rows_flat_{nz}.json", rows)
        save(f"summary_flat_{nz}.json", summarize(rows, f"flat, noise {nz}"))
    np.savez_compressed(os.path.join(G.OUT, "r18_flat_rec.npz"), **rec)


def step_terrain(level):
    specs = specs_main()
    t0 = time.time()
    rec = simulate_terrain(specs, level)
    print(f"  {level} rollouts: {len(specs)} episodes, {time.time() - t0:.0f} s", flush=True)
    rows = score(rec, specs, "none")
    save(f"rows_{level}_none.json", rows)
    save(f"summary_{level}_none.json", summarize(rows, f"{level} terrain, no noise"))
    np.savez_compressed(os.path.join(G.OUT, f"r18_{level}_rec.npz"), **rec)


def step_combined():
    specs = specs_main()
    rec = dict(np.load(os.path.join(G.OUT, "r18_mild_rec.npz")))
    rows = score(rec, specs, "realistic")
    save("rows_mild_realistic.json", rows)
    save("summary_mild_realistic.json", summarize(rows, "mild terrain + realistic noise"))


def step_refit():
    """Follow-up (only if realistic-noise accuracy < 75%): refit the logistic on Rung 17's TUNE seeds with realistic
    noise added (same six features, same healthy reference), then re-run step 2 once on the same test rollouts."""
    tspecs = [G.spec("tune", c, i) for c in ["healthy"] + CHANGES for i in range(G.N)]
    trec = G.simulate(tspecs, True, STRENGTH)
    trows = score(trec, tspecs, "realistic")
    use = [r for r in trows if r.get("logit") is not None and r["cond"] in CHANGES]
    X = np.array([[r[k] for k in G.FEATURES] for r in use]); y = np.array([r["cond"] in G.BODYC for r in use], int)
    lg = G.fit_logistic(X, y)
    save("logistic_noisy_refit.json", lg)
    specs = specs_main()
    rec = dict(np.load(os.path.join(G.OUT, "r18_flat_rec.npz")))
    for nz in NOISE_LEVELS:
        rows = score(rec, specs, nz, lg)
        save(f"rows_flat_{nz}_refit.json", rows)
        save(f"summary_flat_{nz}_refit.json", summarize(rows, f"flat, noise {nz}, REFIT classifier"))


def step_report():
    out = {}
    for f in sorted(os.listdir(RES)):
        if f.startswith("summary_") or f == "sanity.json":
            out[f[:-5]] = json.load(open(os.path.join(RES, f)))
    save("summary.json", out)
    print(json.dumps({k: (v.get("accuracy"), v.get("false_body_rate_normal")) if "accuracy" in v else v
                      for k, v in out.items()}, indent=1))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "terrain":
        step_terrain(sys.argv[2])
    else:
        dict(sanity=step_sanity, flat=step_flat, combined=step_combined, refit=step_refit, report=step_report)[cmd]()
