"""Clip A: Rung 12 safety ladder, side by side (Brax MJX Ant, SIMULATION ONLY).

Input: rung12/results_rebuild/ant/clipA_record.npz and clipA_outcomes.json, written on the GPU pod by
rung12/clip12.py (recorded B0 and ladder runs of the Ant test list, same seeds as Rung 12). Episode choice:
the first 'weak' test seed, in seed order, where B0 (no ladder) falls in the scored window of the recorded run.
Left = B0 ("Without EPI"), right = ladder ("With EPI"). Both panels share the seed, the fault and its onset.
"""
import json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import render_common as R      # noqa: E402

SRC = os.path.join(HERE, "..", "rung12", "results_rebuild", "ant")
DT, NFR = 0.05, 5
PRE_S, LEN_S = 3.0, 15.0
FREEZE_S = 13.25    # B0 only: hold the frame just before the flipped torso reaches the floor. In Brax's Ant the
                    # torso has no floor collision, so after flipping it sinks through the ground (sim artifact).
SEED = 3800122      # user-chosen (2026-12-12): first weak test seed where B0 falls in the recorded rebuild run
LEVEL_TXT = {0: "Normal", 1: "Something changed", 2: "Something changed: walking carefully",
             3: "Something changed: switched to safe gait"}


def main():
    sys.path.insert(0, os.path.join(HERE, "..", "rung12"))
    import common12 as C12
    rec = np.load(os.path.join(SRC, "clipA_record.npz"))
    oc = json.load(open(os.path.join(SRC, "clipA_outcomes.json")))
    weak_idx = list(rec["weak_idx"])
    b0 = oc["outcomes"]["B0"]; lad = oc["outcomes"]["ladder"]
    cand = [k for k, i in enumerate(weak_idx) if b0[i]["fell"]]
    assert cand, "no weak test episode where B0 falls"
    k = list(rec["seeds"]).index(SEED); i = weak_idx[k]
    assert k == cand[0] and b0[i]["fell"], "seed is not the first B0-fall weak seed"
    tc = int(rec["tc"][k])
    info = dict(seed=int(rec["seeds"][k]), test_index=int(i), weak_rank=k, actuator=int(rec["actuator"][k]),
                tc_s=tc * DT, b0_fell=b0[i]["fell"], b0_fall_s=b0[i]["fall_step"] * DT if b0[i]["fell"] else None,
                ladder_fell=lad[i]["fell"], ladder_level_steps={str(L): (s * DT if s >= 0 else None) for L, s in lad[i]["level_step"].items()},
                ladder_max_level=lad[i]["max_level"],
                weak_seeds_before=[int(rec["seeds"][j]) for j in range(k)],
                b0_weak_falls=sum(b0[j]["fell"] for j in weak_idx), ladder_weak_falls=sum(lad[j]["fell"] for j in weak_idx),
                n_weak=len(weak_idx))
    print(json.dumps(info, indent=1))
    env = C12.make_env("ant")
    ar = R.AntRenderer(env.sys.mj_model)
    q = {m: rec[f"{m}_qsub"][k].reshape(-1, rec[f"{m}_qsub"].shape[-1]) for m in ("B0", "ladder")}
    lev = rec["ladder_level"][k]
    frames = []
    for j in range(int(LEN_S * R.FPS)):
        ts = tc * DT - PRE_S + j / R.FPS
        si = max(R.substep_index(ts, DT / NFR, len(q["B0"])) - 1, 0)
        si0 = max(R.substep_index(min(ts, FREEZE_S), DT / NFR, len(q["B0"])) - 1, 0)
        step = min(int(ts / DT), len(lev) - 1)
        panels = []
        for m, title in (("B0", "Without EPI"), ("ladder", "With EPI")):
            L = [(title, (30, 24), 40, (25, 25, 25), True), (f"t = {ts:5.1f} s", (1110, 30), 26, (60, 60, 60), False),
                 ("Simulation (Brax MJX Ant). Same seed, fault, moment. Rerun totals: 2 vs 1 falls / 107 - one example, not a robust effect.", (30, 684), 19, (60, 60, 60), False)]
            if tc * DT <= ts < tc * DT + 3.0:
                L.append(("Leg motor weakened", (30, 100), 30, (190, 40, 40), True))
            if m == "ladder":
                lv = int(lev[step]) if ts >= 0 else 0
                L.append((LEVEL_TXT[lv], (30, 600), 32, (25, 25, 25) if lv == 0 else (200, 110, 0), True))
                if lv >= 2:
                    L.append(("Flagged for repair", (30, 530), 32, (190, 40, 40), True))
            if m == "B0" and info["b0_fall_s"] is not None and ts >= info["b0_fall_s"]:
                L.append((f"Fell over at {info['b0_fall_s']:.1f} s", (30, 600), 32, (190, 40, 40), True))
            panels.append(R.label(ar.frame(q[m][si0 if m == "B0" else si]), L))
        frames.append(np.concatenate(panels, 1))
    R.write_mp4(os.path.join(HERE, "clipA.mp4"), frames)
    info.update(clip=dict(pre_s=PRE_S, len_s=LEN_S, fps=R.FPS, panel=[R.W, R.H], b0_frozen_from_s=FREEZE_S))
    json.dump(info, open(os.path.join(HERE, "clipA_info.json"), "w"), indent=1)
    print("wrote clipA.mp4")


if __name__ == "__main__":
    main()
