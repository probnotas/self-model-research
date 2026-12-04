"""Rung 12 Phase 2b: calibrate the detectors and response levels, then the fallback adequacy gate.
CALIBRATION SEEDS ONLY (3200000+). Rules fixed in PREREG_12.md, Section 5.

    python rung12/phase2_calibrate.py          # SCALE=smoke for a tiny CPU check

1. Walking policy only (B0) on the calibration episodes (nominal 100, push 100, payload / weak / joint 50 each),
   logging the raw per-step detector terms. Everything below is computed offline from that one run, with code
   that mirrors the online detector exactly (checked in the smoke test).
2. z statistics: per actuator group, mean and SD of log gain over all steps of the nominal episodes (after the
   window fills, before any fall); the same for B2's log tracking error.
3. For each detector (D0; B2) and each (window w, persistence T) on the grid: th = the smallest threshold at
   which at most 10% of the nominal + push episodes alarm anywhere in [0, t_c + 12 s]. Score = share of failing-change
   episodes that FALL under B0 in which the alarm comes before the fall. Choose the (w, T) with the highest score;
   ties -> shorter w + T, then shorter T.
4. Ladder levels (D0): th1 = the alarm threshold; th2, th3 = the 1/3 and 2/3 quantiles of the peak sustained D0
   (before the fall, in the window) over the failing-change episodes that reached th1 (each at least th1).
5. Latency = median (first alarm - t_c) over alarmed failing-change episodes (D0, chosen settings).
6. Adequacy gate: rerun the failing-change calibration episodes switching to the fallback at t_c + latency.
   Among episodes upright at the switch, the share upright for 10 s after it must be >= 0.80 for EACH change
   type. If not, the gate FAILS: write the file and exit with code 4 (no Phase 3 for that body; humanoid fail
   stops the pipeline).
Writes <OUT>/calibration12.json. SIMULATION ONLY.
"""
import json
import os
import pickle
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common12 as C  # noqa: E402
import fallback12 as FB  # noqa: E402

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402


# ------------------------------------------------------------------ offline mirror of the online detector
def trailing_sum(x, w):
    """x (n, T, ...) -> sum over steps t-w+1..t (zeros before the start), same shape."""
    c = np.cumsum(x, axis=1)
    out = c.copy()
    out[:, w:] = c[:, w:] - c[:, :-w]
    return out


def d0_log(res, w):
    num, den = trailing_sum(res["num_t"], w), trailing_sum(res["den_t"], w)
    return np.log(np.clip(num / np.maximum(den, 1e-12), 1e-3, None))           # (n, T, groups)


def c_log(res, w):
    return np.log(np.maximum(trailing_sum(res["cr_t"], w) / w, 1e-9))          # (n, T)


def zstats(L, ff, w, nominal_idx):
    vals = []
    for i in nominal_idx:
        end = ff[i] if ff[i] >= 0 else L.shape[1]
        vals.append(L[i, w + 1:end])
    v = np.concatenate(vals)
    return v.mean(0), v.std(0) + 1e-9


def zseries(L, m, s, w, group_axis):
    z = np.abs((L - m) / s)
    if group_axis:
        z = z.max(-1)
    z = np.nan_to_num(z, nan=0.0, posinf=1e6)
    z[:, :w + 1] = 0.0
    return z


def sustained(z, w, p):
    from numpy.lib.stride_tricks import sliding_window_view
    n, T = z.shape
    out = np.zeros_like(z)
    v = sliding_window_view(z, p, axis=1).min(-1)          # v[:, j] = min z[j .. j+p-1]
    out[:, p - 1:] = v
    out[:, :w + p] = 0.0
    return out


def window_peak(S, sp, ff, E, from_start=False):
    """Peak S over [t_c, min(fall, t_c + E)] per episode; from_start: over [0, min(fall, t_c + E)] (false alarms
    on control episodes count anywhere in the scored episode)."""
    pk = np.zeros(len(sp))
    for i, e in enumerate(sp):
        a = 0 if from_start else e["tc"]
        end = e["tc"] + E
        if ff[i] >= 0:
            end = min(end, ff[i])
        pk[i] = S[i, a:end + 1].max() if end >= a else 0.0
    return pk


def first_alarm(S, th, sp, ff, E):
    out = np.full(len(sp), -1)
    for i, e in enumerate(sp):
        end = e["tc"] + E
        if ff[i] >= e["tc"]:
            end = min(end, ff[i])
        hit = np.where(S[i, e["tc"]:end + 1] >= th)[0]
        if len(hit):
            out[i] = e["tc"] + hit[0]
    return out


def budget_threshold(peaks):
    """Smallest threshold with at most ALARM_BUDGET of these episodes reaching it."""
    k = int(np.floor(C.ALARM_BUDGET * len(peaks)))
    srt = np.sort(peaks)[::-1]
    return float(srt[k] + 1e-6) if k < len(srt) else float(srt[-1] + 1e-6)


def select(body, res, sp, which):
    E = C.steps(body, C.EVAL_S)
    ff = C.first_true(res["fell"])
    pre = np.array([0 <= ff[i] < e["tc"] for i, e in enumerate(sp)])
    ctrl = [i for i, e in enumerate(sp) if e["cond"] in ("nominal", "push") and not pre[i]]
    fail_fell = [i for i, e in enumerate(sp) if e["cond"] in C.FAILING and not pre[i] and ff[i] >= e["tc"] and ff[i] <= e["tc"] + E]
    nominal = [i for i, e in enumerate(sp) if e["cond"] == "nominal" and not pre[i]]
    grid = []
    for w_s in C.WIN_GRID_S:
        w = C.steps(body, w_s)
        L = d0_log(res, w) if which == "D0" else c_log(res, w)
        m, s = zstats(L, ff, w, nominal)
        z = zseries(L, m, s, w, which == "D0")
        for p_s in C.PERSIST_GRID_S:
            p = max(1, C.steps(body, p_s))
            S = sustained(z, w, p)
            th = budget_threshold(window_peak(S, sp, ff, E, True)[ctrl])
            fa = first_alarm(S, th, sp, ff, E)
            before = [i for i in fail_fell if 0 <= fa[i] < ff[i]]
            grid.append(dict(w_s=w_s, p_s=p_s, w=w, p=p, th=th, m=np.asarray(m).tolist(), s=np.asarray(s).tolist(),
                             ctrl_alarm_rate=float(np.mean(window_peak(S, sp, ff, E, True)[ctrl] >= th)),
                             n_fail_fell=len(fail_fell), n_alarm_before_fall=len(before),
                             score=len(before) / max(len(fail_fell), 1)))
    best = sorted(grid, key=lambda g: (-g["score"], g["w_s"] + g["p_s"], g["p_s"]))[0]
    return best, grid, ff, pre


def main():
    t_all = time.time()
    path = os.path.join(C.OUT, "calibration12.json")
    log = C.load_json(path, dict(scale=C.SCALE, bodies={}))
    log["device"] = str(jax.devices()[0])
    gate_fail = []
    for body in C.BODIES:
        t0 = time.time()
        env = C.make_env(body)
        walk = C.load_policy(env, C.walk_policy_path(body))
        fall = C.load_policy(env, FB.fallback_path(body))
        gain = pickle.load(open(os.path.join(C.out_dir(body), "model_gain.pkl"), "rb"))
        fwd = pickle.load(open(os.path.join(C.out_dir(body), "model_fwd.pkl"), "rb"))
        ng = C.group_matrix(body).shape[0]
        sp = C.specs(body, "cal", env)
        keys = [jax.random.PRNGKey(e["seed"]) for e in sp]
        ev = C.event_arrays(body, env, sp)
        res = C.simulate(C.make_rollout(body, env, walk, fall, gain, fwd, "B0"), keys, ev, C.DEFAULT_DET(ng))
        E = C.steps(body, C.EVAL_S)
        d0, grid_d0, ff, pre = select(body, res, sp, "D0")
        b2, grid_b2, _, _ = select(body, res, sp, "C")
        # ---- ladder levels from D0 peaks on failing-change episodes
        w, p = d0["w"], d0["p"]
        z = zseries(d0_log(res, w), np.array(d0["m"]), np.array(d0["s"]), w, True)
        S = sustained(z, w, p)
        fail = [i for i, e in enumerate(sp) if e["cond"] in C.FAILING and not pre[i]]
        pk = window_peak(S, sp, ff, E)[fail]
        alarmed = pk[pk >= d0["th"]]
        th1 = d0["th"]
        th2 = float(max(th1, np.quantile(alarmed, 1 / 3))) if len(alarmed) else th1
        th3 = float(max(th2, np.quantile(alarmed, 2 / 3))) if len(alarmed) else th1
        fa = first_alarm(S, th1, sp, ff, E)
        lat = [fa[i] - sp[i]["tc"] for i in fail if fa[i] >= 0]
        latency = int(np.median(lat)) if lat else C.steps(body, 1.0)
        det = dict(d0_m=d0["m"], d0_s=d0["s"], c_m=float(np.ravel(b2["m"])[0]), c_s=float(np.ravel(b2["s"])[0]),
                   th1=th1, th2=th2, th3=th3, thc=b2["th"], p_d0=p, p_c=b2["p"], w_d0=w, w_c=b2["w"])
        # ---- online/offline consistency: rerun B0 with the chosen det and compare S
        chk = C.simulate(C.make_rollout(body, env, walk, fall, gain, fwd, "B0"), keys[:8],
                         {k: v[:8] for k, v in ev.items()}, to_jnp(det))
        zc8 = zseries(d0_log(chk, w), np.array(d0["m"]), np.array(d0["s"]), w, True)
        mismatch = float(np.nanmax(np.abs(chk["S"] - sustained(zc8, w, p))))     # same run: online vs offline
        # ---- fallback adequacy gate
        fsp = [e for e in sp if e["cond"] in C.FAILING]
        fidx = [i for i, e in enumerate(sp) if e["cond"] in C.FAILING]
        sw = [e["tc"] + latency for e in fsp]
        gres = C.simulate(C.make_rollout(body, env, walk, fall, gain, fwd, "switch"), [keys[i] for i in fidx],
                          C.event_arrays(body, env, fsp, sw), to_jnp(det))
        gff = C.first_true(gres["fell"])
        U = C.steps(body, C.GATE_UPRIGHT_S)
        gate = {}
        for c in C.FAILING:
            ii = [j for j, e in enumerate(fsp) if e["cond"] == c]
            up_at = [j for j in ii if not (0 <= gff[j] < sw[j])]
            held = [j for j in up_at if not (0 <= gff[j] < sw[j] + U)]
            # B0 comparison on the same episodes: upright 10 s after the same switch time without the fallback
            b0_held = [j for j in up_at if not (0 <= ff[fidx[j]] < sw[j] + U)]
            gate[c] = dict(n_upright_at_switch=len(up_at), n_held=len(held), rate=len(held) / max(len(up_at), 1),
                           wilson95=C.C11.wilson(len(held), len(up_at)), walking_only_same_window=len(b0_held) / max(len(up_at), 1),
                           passes=bool(len(up_at) > 0 and len(held) / len(up_at) >= C.GATE_BAR))
        passes = all(g["passes"] for g in gate.values())
        b0_rates = {c: dict(n=int(sum(1 for i, e in enumerate(sp) if e["cond"] == c and not pre[i])),
                            fell=int(sum(1 for i, e in enumerate(sp) if e["cond"] == c and not pre[i] and e["tc"] <= ff[i] <= e["tc"] + E)))
                    for c in C.CONDS}
        log["bodies"][body] = dict(det=det, d0_choice={k: d0[k] for k in ("w_s", "p_s", "th", "score", "n_fail_fell", "n_alarm_before_fall", "ctrl_alarm_rate")},
                                   b2_choice={k: b2[k] for k in ("w_s", "p_s", "th", "score", "n_fail_fell", "n_alarm_before_fall", "ctrl_alarm_rate")},
                                   grid_d0=[{k: g[k] for k in g if k not in ("m", "s")} for g in grid_d0],
                                   grid_b2=[{k: g[k] for k in g if k not in ("m", "s")} for g in grid_b2],
                                   levels=dict(th1=th1, th2=th2, th3=th3, n_alarmed_failing=int(len(alarmed)), n_failing=len(fail)),
                                   latency_steps=latency, latency_s=latency * C.BODY[body]["dt"], n_latency=len(lat),
                                   online_offline_max_abs_diff=mismatch, b0_calibration=b0_rates,
                                   fell_before_tc=int(pre.sum()), gate=gate, gate_passes=passes, seconds=time.time() - t0)
        print(f"  {body}: D0 w {d0['w_s']} s, T {d0['p_s']} s, th {th1:.3f} (score {d0['score']:.2f}); "
              f"B2 w {b2['w_s']} s, T {b2['p_s']} s, th {b2['th']:.3f} (score {b2['score']:.2f}); levels {th1:.2f}/{th2:.2f}/{th3:.2f}; "
              f"latency {latency * C.BODY[body]['dt']:.2f} s; online/offline diff {mismatch:.2e}", flush=True)
        print(f"  {body}: gate {json.dumps({c: (g['n_held'], g['n_upright_at_switch']) for c, g in gate.items()})} -> "
              f"{'PASS' if passes else 'FAIL'}", flush=True)
        if not passes:
            gate_fail.append(body)
    log["total_seconds"] = time.time() - t_all
    log["gate_failed"] = gate_fail
    json.dump(log, open(path, "w"), indent=1)
    if C.PRIMARY in gate_fail:
        print(f"FALLBACK GATE FAILED on {gate_fail}: stopping before Phase 3 (PREREG_12.md)")
        sys.exit(4)
    print("PHASE 2b done")


def to_jnp(det):
    return {k: jnp.asarray(v, jnp.int32 if k in ("p_d0", "p_c", "w_d0", "w_c") else jnp.float32) for k, v in det.items()}


if __name__ == "__main__":
    main()
