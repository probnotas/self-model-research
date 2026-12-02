"""Rung 11 Phase 3: online updating of the body-code JEPA through each lifetime.

    python rung11/phase3_lifelong.py         # SCALE=smoke for a tiny CPU check

Every lifetime is simulated once (Phase 1); the policy does not depend on the world model, so each
strategy x gate replays the SAME stream online. Once per second of experience (a "tick") the updater
takes K gradient steps on transitions it is allowed to learn from (the gate mask) inside the buffer
[t - LAG - BUF, t - LAG); the lag gives the learned gate time to decide before data are used, and is the
same for every mode. After each tick the normalized imagination error (models11.nie) is measured on
four held-out probe sets per lifetime: nominal, X, X+Y, Y.

Strategies: frozen, full (all JEPA weights + code, EMA target), replay (full, half of each batch from
everything admitted earlier in the lifetime plus the nominal pretraining data), code (16-dim body code
only), code_lora (code + rank-4 LoRA on the predictor's action pathway).
Learning rates: one per strategy, chosen on the DEV lifetimes (oracle gate, model seed 0) from a fixed
grid by the lowest mean imagination error on the current body state over segments 1-4.
Writes <OUT>/<body>/p3_{split}_{strategy}_{gate}_s{seed}[_lr{lr}].npz and <OUT>/phase3.json.
SIMULATION ONLY.
"""
import json
import os
import pickle
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common11 as C  # noqa: E402
import models11 as M  # noqa: E402

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import optax  # noqa: E402

FULL = C.FULL
TICK_S, LAG_S, BUF_S = 1.0, (6.0 if FULL else 1.5), (10.0 if FULL else 2.5)
K, BATCH = 4, 256
STRATS = ("full", "replay", "code", "code_lora")
GATES = ("ungated", "oracle", "learned")
LR_GRID = dict(full=(1e-4, 3e-4, 1e-3), replay=(1e-4, 3e-4, 1e-3), code=(3e-3, 1e-2, 3e-2),
               code_lora=(1e-3, 3e-3, 1e-2))
MSEEDS = (0, 1, 2) if FULL else (0,)
N_PRE = 50000


def nrm(m, x, kind):
    n = m["norm"]
    return ((x - n["sm"]) / n["ss"]).astype(np.float32) if kind == "s" else ((x - n["am"]) / n["as_"]).astype(np.float32)


def setup(body, split, mseed):
    d = C.out_dir(body)
    m = pickle.load(open(os.path.join(d, f"jepa_code_s{mseed}.pkl"), "rb"))
    L = np.load(os.path.join(d, f"life_{split}.npz"))
    P = np.load(os.path.join(d, f"probe_{split}.npz"))
    G = np.load(os.path.join(d, f"gates_{split}.npz"))
    pre = np.load(os.path.join(d, "pretrain.npz"))
    ok = C.valid_transitions(body, pre["fell"].astype(bool))
    i, t = np.where(ok)
    sel = np.random.default_rng(0).choice(len(i), min(N_PRE, len(i)), replace=False)
    data = dict(S=jnp.asarray(nrm(m, L["s"], "s")), A=jnp.asarray(nrm(m, L["a"], "a")),
                PS=jnp.asarray(nrm(m, P["s"], "s")), PA=jnp.asarray(nrm(m, P["a"], "a")),
                PS2=jnp.asarray(nrm(m, P["s2"], "s")),
                preS=jnp.asarray(nrm(m, pre["s"][i[sel], t[sel]], "s")), preA=jnp.asarray(nrm(m, pre["a"][i[sel], t[sel]], "a")),
                preS2=jnp.asarray(nrm(m, pre["s"][i[sel], t[sel] + 1], "s")))
    return m, data, {g: jnp.asarray(G[g]) for g in GATES}, L["T"], L["state"], L["seg"]


def make_runner(body, strategy, lr, m, data, nu):
    tick, lag, buf = C.steps(body, TICK_S), C.steps(body, LAG_S), C.steps(body, BUF_S)
    Tm = data["S"].shape[1]
    targeted = strategy in ("code", "code_lora")
    opt = optax.adamw(lr, weight_decay=1e-4) if not targeted else optax.adam(lr)

    def trainable(st):
        if strategy in ("full", "replay"):
            return dict(e=st["e"], p=st["p"], c=st["c"])
        if strategy == "code":
            return dict(c=st["c"])
        return dict(c=st["c"], lora=st["lora"])

    def init(key):
        st = dict(e=m["e"], p=m["p"], tgt=m["target"], c=m["c"], lora=M.init_lora(key, nu))
        st["opt"] = opt.init(trainable(st))
        return st

    def eval_nie(st, PS, PA, PS2):
        lora = st["lora"] if strategy == "code_lora" else None
        return jax.vmap(lambda s, a, s2: M.nie(st["e"], st["p"], st["tgt"], st["c"], lora, s, a, s2))(PS, PA, PS2)

    def sample(key, mask, k_tick):
        """Indices t (transition t -> t+1) for one gradient step, and whether any data exist."""
        end = k_tick * tick - lag
        start = end - buf
        cand = jnp.clip(start + jnp.arange(buf), 0, Tm - 1)
        w = mask[cand] & (start + jnp.arange(buf) >= 0) & (start + jnp.arange(buf) < end)
        has = w.sum() > 0
        k1, k2, k3, k4 = jax.random.split(key, 4)
        p = jnp.where(has, w / jnp.maximum(w.sum(), 1), 1.0 / buf)
        idx = cand[jax.random.choice(k1, buf, (BATCH,), p=p)]
        if strategy != "replay":
            return idx, has, None
        tt = jnp.arange(Tm)
        past = mask & (tt < start)
        npast = past.sum()
        pp = jnp.where(npast > 0, past / jnp.maximum(npast, 1), 1.0 / Tm)
        pidx = jax.random.choice(k2, Tm, (BATCH // 2,), p=pp)
        use_pre = jax.random.uniform(k3, (BATCH // 2,)) < (N_PRE / (N_PRE + npast))
        preidx = jax.random.randint(k4, (BATCH // 2,), 0, data["preS"].shape[0])
        return idx[:BATCH // 2], has, (pidx, use_pre, preidx)

    def one_tick(st, key, S, S2src, A, mask, k_tick):
        """K gradient steps. For targeted strategies S and S2src are the cached online / target latents
        (the encoder is frozen, so they are computed once per transition); otherwise both are states."""
        def gstep(st, key):
            idx, has, rep = sample(key, mask, k_tick)
            s, a, s2 = S[idx], A[idx], S2src[jnp.minimum(idx + 1, Tm - 1)]
            if rep is not None:
                pidx, use_pre, preidx = rep
                rs = jnp.where(use_pre[:, None], data["preS"][preidx], S[pidx])
                ra = jnp.where(use_pre[:, None], data["preA"][preidx], A[pidx])
                rs2 = jnp.where(use_pre[:, None], data["preS2"][preidx], S[jnp.minimum(pidx + 1, Tm - 1)])
                s, a, s2 = jnp.concatenate([s, rs]), jnp.concatenate([a, ra]), jnp.concatenate([s2, rs2])
            tr = trainable(st)

            def loss(q):
                e = q.get("e", st["e"]); p = q.get("p", st["p"]); c = q["c"]
                lora = q.get("lora") if strategy == "code_lora" else None
                if targeted:
                    z, zt = s, s2
                    cc = jnp.broadcast_to(c, (s.shape[0], M.CODE_DIM))
                    return ((M.PRED.apply(p, z, a, cc, lora) - zt) ** 2).sum(-1).mean()
                return M.full_loss(e, p, st["tgt"], c, None, s, a, s2)
            g = jax.grad(loss)(tr)
            u, ost = opt.update(g, st["opt"], tr)
            new = optax.apply_updates(tr, u)
            nst = dict(st, opt=ost, **new)
            if not targeted:
                nst["tgt"] = jax.tree_util.tree_map(lambda t, o: 0.99 * t + 0.01 * o, st["tgt"], new["e"])
            keep = lambda x, y: jnp.where(has, x, y)
            return jax.tree_util.tree_map(keep, nst, st), has
        st, has = jax.lax.scan(gstep, st, jax.random.split(key, K))
        return st, has.any()

    v_tick = jax.jit(jax.vmap(one_tick, in_axes=(0, 0, 0, 0, 0, 0, None)))
    v_init = jax.vmap(init)
    v_eval = jax.jit(jax.vmap(eval_nie))
    v_enc = jax.jit(jax.vmap(lambda st, S: (M.ENC.apply(st["e"], S), M.ENC.apply(st["tgt"], S))))
    return v_init, v_tick, v_eval, v_enc


def run(body, split, strategy, gate, mseed, lr, setup_cache):
    m, data, masks, Tl, state, seg = setup_cache
    nu = data["A"].shape[-1]
    n = data["S"].shape[0]
    tick = C.steps(body, TICK_S)
    n_ticks = int(np.ceil(data["S"].shape[1] / tick))
    v_init, v_tick, v_eval, v_enc = make_runner(body, "code" if strategy == "frozen" else strategy, lr or 1e-3, m, data, nu)
    st = v_init(jax.random.split(jax.random.PRNGKey(1000 + mseed), n))
    nie0 = np.asarray(v_eval(st, data["PS"], data["PA"], data["PS2"]))        # (n, 4) before any update
    if strategy == "frozen":
        return dict(nie=np.repeat(nie0[:, None], n_ticks, 1), nie0=nie0, tick_seconds=np.zeros(n_ticks),
                    updated=np.zeros((n, n_ticks), bool))
    t0 = time.perf_counter()
    if strategy in ("code", "code_lora"):
        Sin, S2in = v_enc(st, data["S"])                       # once per transition (encode_per_transition)
        jax.block_until_ready(Sin)
    else:
        Sin, S2in = data["S"], data["S"]
    encode_seconds = time.perf_counter() - t0
    out, times, upd = [], [], []
    key = jax.random.PRNGKey(10_000 * mseed + 7)
    for k in range(1, n_ticks + 1):
        key, sk = jax.random.split(key)
        t0 = time.perf_counter()
        st, has = v_tick(st, jax.random.split(sk, n), Sin, S2in, data["A"], masks[gate], k)
        jax.block_until_ready(st)
        times.append(time.perf_counter() - t0)                  # update time only (evaluation excluded)
        out.append(np.asarray(v_eval(st, data["PS"], data["PA"], data["PS2"]))); upd.append(np.asarray(has))
    return dict(nie=np.stack(out, 1), nie0=nie0, tick_seconds=np.array(times), updated=np.stack(upd, 1),
                encode_seconds=np.array(encode_seconds))


def dev_score(body, r, state, seg, Tl):
    """Mean NIE on the current body state over ticks in segments 1-4 (the LR-selection criterion)."""
    tick = C.steps(body, TICK_S)
    vals = []
    for i in range(r["nie"].shape[0]):
        for k in range(r["nie"].shape[1]):
            t = min((k + 1) * tick, Tl[i]) - 1
            if (k + 1) * tick <= Tl[i] and seg[i, t] >= 1:
                vals.append(r["nie"][i, k, state[i, t]])
    return float(np.mean(vals))


def save(body, name, r, **meta):
    np.savez_compressed(os.path.join(C.out_dir(body), f"p3_{name}.npz"), **r, **{k: np.asarray(v) for k, v in meta.items()})


def main():
    t_all = time.time()
    res = dict(scale=C.SCALE, device=str(jax.devices()[0]), tick_s=TICK_S, lag_s=LAG_S, buf_s=BUF_S, k=K, batch=BATCH,
               lr_grid=LR_GRID, bodies={})
    for body in C.BODIES:
        t0 = time.time(); br = dict(dev={}, lr={}, timing={}, flops={})
        sc = setup(body, "dev", 0)
        for s in STRATS:
            for lr in LR_GRID[s]:
                r = run(body, "dev", s, "oracle", 0, lr, sc)
                br["dev"][f"{s}_lr{lr}"] = dev_score(body, r, sc[4], sc[5], sc[3])
                print(f"  {body} dev {s} lr {lr}: {br['dev'][f'{s}_lr{lr}']:.4f}", flush=True)
            br["lr"][s] = min(LR_GRID[s], key=lambda lr: br["dev"][f"{s}_lr{lr}"])
        r = run(body, "dev", "frozen", "oracle", 0, None, sc)
        br["dev"]["frozen"] = dev_score(body, r, sc[4], sc[5], sc[3])
        for ms in MSEEDS:
            sc = setup(body, "test", ms)
            runs = [("frozen", "oracle")] + [(s, g) for s in STRATS for g in (GATES if ms == 0 else ("oracle",))]
            for s, g in runs:
                r = run(body, "test", s, g, ms, br["lr"].get(s), sc)
                save(body, f"test_{s}_{g}_s{ms}", r)
                if ms == 0 and g == "oracle" and s != "frozen":
                    ts = r["tick_seconds"][5:]
                    br["timing"][s] = dict(median_update_tick_seconds=float(np.median(ts)), total_update_seconds=float(r["tick_seconds"].sum()),
                                           encode_seconds=float(r["encode_seconds"]), lifetimes_in_parallel=int(r["nie"].shape[0]),
                                           grad_steps_per_tick=K)
                print(f"  {body} test seed {ms} {s:>9} {g:>8}: mean NIE {np.nanmean(r['nie']):.4f}", flush=True)
        ds, nu = sc[1]["S"].shape[-1], sc[1]["A"].shape[-1]
        n_params = lambda tree: int(sum(np.prod(x.shape) for x in jax.tree_util.tree_leaves(tree)))
        m = sc[0]
        br["params"] = dict(full=n_params(dict(e=m["e"], p=m["p"])) + M.CODE_DIM, replay=n_params(dict(e=m["e"], p=m["p"])) + M.CODE_DIM,
                            code=M.CODE_DIM, code_lora=M.CODE_DIM + M.LORA_R * (nu + 256))
        br["flops"] = {s: M.update_flops(s, ds, nu, BATCH) for s in STRATS}
        br["seconds"] = time.time() - t0
        res["bodies"][body] = br
    res["total_seconds"] = time.time() - t_all
    json.dump(res, open(os.path.join(C.OUT, "phase3.json"), "w"), indent=1)
    print("PHASE 3 done")


if __name__ == "__main__":
    main()
