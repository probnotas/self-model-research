"""Clip B: body vs world, Rung 16 classifier (Brax MJX Ant, SIMULATION ONLY).

Two held-out Rung 16 episodes with the step test (seed index 0 of 'weak' and of 'fric_global'), re-simulated on
CPU with qpos recorded. The frozen Rung 16 classifier (rung16/results/frozen.json) is applied to the
re-simulated episode; the script asserts its logit matches the stored held-out result before rendering.
Each panel is aligned to its own onset; the decision label appears when the classifier's last window ends.
"""
import json, os, pickle, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "rung16"))
sys.path.insert(0, HERE)
import ant16 as A               # noqa: E402
import render_common as R      # noqa: E402

PRE_S, LEN_S = 1.5, 16.5
RUNS = [("weak", 0, "Run 1: one leg's motor weakened", "Leg motor weakened (x0.85)", (190, 40, 40)),
        ("fric_global", 0, "Run 2: floor friction lowered", "Floor made slippery (friction x0.7)", (30, 90, 170))]


def main():
    E = A.setup()
    fr = json.load(open(os.path.join(HERE, "..", "rung16", "results", "frozen.json")))
    H = pickle.load(open(os.path.join(HERE, "..", "rung16", "results", "heldout_windows.pkl"), "rb"))
    models = (A.mlp_np(E["det"]["inverse"]), A.mlp_np(E["det"]["forward"]))
    # Re-run the WHOLE held-out batch exactly as Rung 16 did (CPU XLA results depend on batch composition;
    # a 2-episode batch diverges). This reproduces all 210 stored held-out logits exactly.
    allspecs = [A.spec("heldout", c, i) for c in A.CONDS for i in range(A.N)]
    rec_all = A.simulate(allspecs, True, record_q=True)
    idx = [next(n for n, sp in enumerate(allspecs) if sp["cond"] == c and sp["i"] == i) for c, i, *_ in RUNS]
    specs = [allspecs[n] for n in idx]
    rec = {k: v[idx] for k, v in rec_all.items()}
    wins = A.episode_windows(rec, specs, models)
    info = []
    for k, (sp, w) in enumerate(zip(specs, wins)):
        f = A.features(w, fr["reference"], fr["left_legs"])
        logit = float(A.apply_logistic(fr["models"]["all"], np.array([f[x] for x in fr["models"]["all"]["features"]])))
        stored = [e for e in H["turn"] if e["seed"] == sp["seed"]][0]
        fs = A.features(stored["win"], fr["reference"], fr["left_legs"])
        logit_s = float(A.apply_logistic(fr["models"]["all"], np.array([fs[x] for x in fr["models"]["all"]["features"]])))
        assert abs(logit - logit_s) < 1e-3, (logit, logit_s)
        ts = sp["tc"] + A.B1
        t_dec = (ts + int(round(w["t_move"] / A.DT)) + A.WIN) if w["after"] is not None else ts
        info.append(dict(cond=sp["cond"], seed=sp["seed"], leg=sp["leg"], tc_s=sp["tc"] * A.DT, logit=logit,
                         p_body=1 / (1 + np.exp(-logit)), decision="BODY" if logit > 0 else "WORLD",
                         step_s=ts * A.DT, decision_s=t_dec * A.DT, fell=bool(rec["fell"][k].any())))
        print(info[-1], flush=True)
    assert info[0]["decision"] == "BODY" and info[1]["decision"] == "WORLD"

    ar = R.AntRenderer(E["env"].sys.mj_model)
    nfr, dts = E["env"]._n_frames, A.DT / E["env"]._n_frames
    nframes = int(LEN_S * R.FPS)
    frames = []
    for j in range(nframes):
        tv = j / R.FPS
        panels = []
        for k, (cond, i, title, marker, col) in enumerate(RUNS):
            it = info[k]
            ts = it["tc_s"] - PRE_S + tv
            qs = rec["q"][k].reshape(-1, rec["q"].shape[-1])          # (T * nfr, nq), substep after each physics step
            img = ar.frame(qs[R.substep_index(ts, dts, len(qs)) - 1])
            L = [(title, (30, 24), 36, (25, 25, 25), True),
                 (f"t = {ts:5.1f} s", (1110, 30), 26, (60, 60, 60), False),
                 ("Simulation: Brax MJX Ant. Rung 16 classifier, held-out accuracy 91.5% (118/129).",
                  (30, 684), 20, (60, 60, 60), False)]
            if it["tc_s"] <= ts < it["tc_s"] + 3.0:
                L.append((marker, (30, 96), 28, col, True))
            if ts < it["tc_s"]:
                L.append(("Classifier: watching", (30, 610), 30, (90, 90, 90), False))
            elif ts < it["decision_s"]:
                msg = "Classifier: gathering evidence"
                if ts >= it["step_s"]:
                    msg += " (walking a new direction: does it follow?)"
                L.append((msg, (30, 610), 30, (90, 90, 90), False))
            else:
                txt = "BODY: flag for repair" if it["decision"] == "BODY" else "WORLD: don't change the robot"
                L.append((txt, (30, 596), 40, (190, 40, 40) if it["decision"] == "BODY" else (30, 90, 170), True))
            panels.append(R.label(img, L))
        frames.append(np.concatenate(panels, 1))
    out = os.path.join(HERE, "clipB.mp4")
    R.write_mp4(out, frames)
    json.dump(dict(runs=info, clip=dict(pre_s=PRE_S, len_s=LEN_S, fps=R.FPS, panel=[R.W, R.H])),
              open(os.path.join(HERE, "clipB_info.json"), "w"), indent=1)
    print("wrote", out)


if __name__ == "__main__":
    main()
