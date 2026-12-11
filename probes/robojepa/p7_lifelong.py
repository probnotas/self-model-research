"""Phase 7: can RoboJEPA 22M learn a new setting (Stanford HYDRA) without forgetting DROID, and does a surprise gate
help? Exploratory; preregistered in PHASE7.md before any training. Real robot data only (DROID, HYDRA); no hardware
of our own. Encoder always frozen: every condition trains on features cached once by p7_cache.py.

Subcommands (run in this order by run_phase7.sh; part 2 refuses to start until the choices file exists):
  prep    sanity checks (Phase 1 reproduction on the DROID holdout; HYDRA harder than DROID), the surprise gate,
          a timing benchmark, and the step count N (rule below) -> p7_plan.json
  search  learning-rate search: conditions A to E x lr {1e-5, 3e-5, 1e-4}, seed 0, N steps each; validation only
  choose  apply the preregistered lr rule to the validation results -> p7_choices.json (committed before test)
  final   seeds 1 and 2 at the chosen lr, D/E "short" (N x kept fraction) for seeds 0-2, then the test evaluation
          of every final model and of the frozen model (DROID holdout and HYDRA test)

Training (identical for every condition except what it trains on and which parameters move):
  * Unit: a 7-frame window (6 context + 1) of 0.8 s steps, both views (external "left" slot + wrist). Loss = the
    model's teacher-forced feature L1 (compute_loss with shift 1, decode_state is off): mean |pred[t] - feat[t+1]|
    over t = 0..5, tokens, channels and views. The pretraining recipe also used a 10-step rollout loss; we do not
    (budget), noted as a confound.
  * AdamW, betas (0.9, 0.95), weight decay 0.1, eps 1e-8, grad clip 1.0 (the RoboJEPA cooldown settings), lr
    linear warmup over the first 10% of steps from 0, then constant (the cooldown schedule is constant). bf16
    autocast. Batch 16 windows. Windows drawn without replacement (reshuffled each pass) from the condition's pool.
  * A full predictor: every parameter of the transition model. B = A with 4 of 16 windows from the DROID replay
    pool. C LoRA rank 8 (alpha 16, A ~ kaiming, B = 0) on every nn.Linear inside the predictor's transformer
    blocks; the rest frozen. D = A on gated HYDRA windows only. E = D with 4 of 16 from replay.
  * Embodiment `franka` for both datasets (HYDRA is a Franka; PHASE5 action spec).

Evaluation:
  * Validation (lr choice): teacher-forced 0.8 s wrist L1 (= Phase 1 horizon 1) over every 7-frame window of
    HYDRA val and DROID val.
  * Test: Phase 1's rollout (phase1_imagination.rollout_windows: horizons 1..8, true actions and states fed) on the
    DROID holdout (all 14-frame windows, stride 1: Phase 1's 2,418) and on HYDRA test (14-frame windows at stride
    4, fixed in advance for budget). Copy-last-frame reference from the same windows.
"""
import argparse, copy, json, math, os, queue, sys, threading, time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.environ.get("ROBO_JEPA", "/workspace/robo_jepa"))
import phase1_imagination as P1  # noqa: E402
from scripts.evals import eval_droid_holdout as E  # noqa: E402

DTYPE = torch.bfloat16
W7, WIN, CTX = 7, P1.WIN, P1.CTX
BATCH, N_REPLAY = 16, 4
LRS = [1e-5, 3e-5, 1e-4]
CONDS = ["A", "B", "C", "D", "E"]
SEEDS = [0, 1, 2]
N_CHOICES = [2000, 1500, 1000, 600]
TRAIN_BUDGET_H = 2.0          # projected train + eval hours allowed when choosing N (was 3.0; cut before training, user-approved)
HYDRA_TEST_STRIDE = 4
GATE_PCT, GATE_RUN = 90, 2
FORGET_CAP = 0.05             # lr rule: DROID val forgetting under 5%
WRIST_ID = 2                  # semantic view id of the wrist camera (VIEW_MAP)


# ----------------------------------------------------------------------------------------------- data
class Cache:
    def __init__(self, root, name):
        d = os.path.join(root, name)
        m = np.load(os.path.join(d, "meta.npz"))
        self.name = name
        self.shape = tuple(int(x) for x in m["shape"])
        # read the whole file into RAM in one sequential pass: memory-mapped page faults on the pod's network
        # volume were ~100x too slow (Phase 7 fix 5). HYDRA is ~89 GB; the pod has 1 TB of RAM.
        t0 = time.time()
        self.feats = np.fromfile(os.path.join(d, "feats.u16"), dtype=np.uint16).reshape(self.shape)
        print(f"cache {name}: {self.feats.nbytes / 1e9:.1f} GB loaded in {time.time() - t0:.0f}s", flush=True)
        self.ep_start, self.ep_len = m["ep_start"], m["ep_len"]
        self.action, self.state, self.dt = m["action"], m["state"], m["dt"]
        self.views = torch.from_numpy(m["views"])
        self.paths = [str(p) for p in m["paths"]]
        self.ep_i = m["ep_i"]
        self.wrist = int((self.views == WRIST_ID).nonzero()[0, 0])

    def windows(self, length, eps=None, stride=1):
        """[(episode k, start s)] of every window of `length` frames."""
        eps = range(len(self.ep_len)) if eps is None else eps
        return [(k, s) for k in eps for s in range(0, int(self.ep_len[k]) - length + 1, stride)]

    def batch(self, wins, length):
        g = [int(self.ep_start[k]) + s for k, s in wins]
        f = np.stack([self.feats[j:j + length] for j in g])
        sl = lambda x: torch.from_numpy(np.stack([x[j:j + length] for j in g]))  # noqa: E731
        return (torch.from_numpy(f.view(np.int16)).view(DTYPE), sl(self.action), sl(self.state), sl(self.dt))


def to_dev(b, device):
    f, a, s, d = (x.to(device, non_blocking=True) for x in b)
    f = F.layer_norm(f.float(), (f.size(-1),)).to(DTYPE)  # encoder_layernorm, as in Phase 1
    return f, a.to(DTYPE), s.to(DTYPE), d.to(DTYPE)


class Prefetch:
    """Background thread that builds training batches from the memmaps."""

    def __init__(self, make, n):
        self.q, self.n = queue.Queue(maxsize=6), n
        self.t = threading.Thread(target=self._run, args=(make,), daemon=True)
        self.t.start()

    def _run(self, make):
        for i in range(self.n):
            self.q.put(make(i))

    def get(self):
        return self.q.get()


class Sampler:
    """Draws windows without replacement, reshuffling after each full pass."""

    def __init__(self, items, rng):
        self.items, self.rng, self.order, self.pos = list(items), rng, [], 0

    def take(self, n):
        out = []
        while len(out) < n:
            if self.pos >= len(self.order):
                self.order, self.pos = self.rng.permutation(len(self.items)), 0
            out.append(self.items[self.order[self.pos]])
            self.pos += 1
        return out


# ----------------------------------------------------------------------------------------------- model
class LoRALinear(nn.Module):
    def __init__(self, base, r, alpha, gen):
        super().__init__()
        self.base = base
        a = torch.empty(r, base.in_features)                  # init on CPU with the seeded CPU generator, then move
        nn.init.kaiming_uniform_(a, a=math.sqrt(5), generator=gen)
        self.A = nn.Parameter(a.to(base.weight.device))
        self.B = nn.Parameter(torch.zeros(base.out_features, r, device=base.weight.device))
        self.scale = alpha / r

    @property
    def weight(self):
        return self.base.weight

    @property
    def bias(self):
        return self.base.bias

    def forward(self, x):
        return self.base(x) + F.linear(F.linear(x, self.A.to(x.dtype)), self.B.to(x.dtype)) * self.scale


def apply_lora(tm, seed, r=8, alpha=16):
    for p in tm.parameters():
        p.requires_grad_(False)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    n = 0
    for name, mod in list(tm.named_modules()):
        for cname, child in list(mod.named_children()):
            full = f"{name}.{cname}" if name else cname
            if isinstance(child, nn.Linear) and "blocks" in full:
                lora = LoRALinear(child, r, alpha, gen)
                setattr(mod, cname, lora)
                n += 1
    assert n > 0, "no LoRA targets found"
    params = [p for n_, p in tm.named_parameters() if n_.endswith(".A") or n_.endswith(".B")]
    for p in params:
        p.requires_grad_(True)
    return params, n


class Model:
    """The world model with its encoder dropped (features are cached) and a pristine copy of the predictor."""

    def __init__(self, models_dir, encoder, device):
        import p7_cache
        self.wm = p7_cache.load_encoder(models_dir, encoder, device)
        self.wm.encoder = None
        torch.cuda.empty_cache()
        self.wm.predictor_window_steps = 1
        self.wm.rollout_stop_gradient = True
        self.eid = E.embodiment_id(self.wm, E.EMBODIMENT)
        self.tm0 = copy.deepcopy(self.wm.transition_model).cpu()
        self.device = device
        dts = sorted({str(p.dtype) for p in self.tm0.parameters()})
        print(f"predictor params {sum(p.numel() for p in self.tm0.parameters()) / 1e6:.2f}M dtypes {dts}; "
              f"embodiment id {self.eid}", flush=True)

    def fresh(self):
        self.wm.transition_model = copy.deepcopy(self.tm0).to(self.device)
        self.wm.transition_model.eval()
        return self.wm.transition_model

    def fwd(self, f, a, s, d, views):
        n = f.shape[0]
        vl = views.to(self.device).unsqueeze(0).expand(n, -1)
        eids = torch.full((n,), self.eid, device=self.device, dtype=torch.long)
        with torch.amp.autocast("cuda", dtype=DTYPE):
            pr, _, _, _ = self.wm.forward(f, a, s, None, view_map=vl, dt=d, embodiment_ids=eids)
        return pr


# ----------------------------------------------------------------------------------------------- eval
@torch.no_grad()
def eval_h1(M, cache, wins, bs=64):
    """Teacher-forced 0.8 s error of every 7-frame window: model and copy-last-frame, [N, V] each."""
    err, ref = [], []
    for b in range(0, len(wins), bs):
        f, a, s, d = to_dev(cache.batch(wins[b:b + bs], W7), M.device)
        pr = M.fwd(f, a, s, d, cache.views)
        err.append(P1.per_view_l1(pr[:, CTX - 1], f[:, CTX]).cpu())
        ref.append(P1.per_view_l1(f[:, CTX - 1], f[:, CTX]).cpu())
    return torch.cat(err).numpy(), torch.cat(ref).numpy()


@torch.no_grad()
def eval_rollout(M, cache, wins, bs=32):
    """Phase 1's rollout on 14-frame windows: err, ref [N, 8, V]."""
    err, ref = [], []
    for b in range(0, len(wins), bs):
        f, a, s, d = to_dev(cache.batch(wins[b:b + bs], WIN), M.device)
        e, r = P1.rollout_windows(M.wm, f, a, s, d, cache.views, M.eid, M.device)
        err.append(e)
        ref.append(r)
    return torch.cat(err).numpy(), torch.cat(ref).numpy()


# ----------------------------------------------------------------------------------------------- train
def train(M, cond, lr, seed, steps, pools, out_ckpt, log_every=100):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    tm = M.fresh()
    if any(p.dtype != torch.float32 for p in tm.parameters()):
        tm.float()  # fp32 master weights for AdamW; autocast bf16 as in the forward passes
    if cond == "C":
        params, n_lora = apply_lora(tm, seed)
        print(f"  LoRA on {n_lora} linear layers, {sum(p.numel() for p in params) / 1e6:.3f}M trainable", flush=True)
    else:
        params = list(tm.parameters())
        for p in params:
            p.requires_grad_(True)
    tm.train()
    opt = torch.optim.AdamW(params, lr=lr, betas=(0.9, 0.95), weight_decay=0.1, eps=1e-8)
    warm = max(1, steps // 10)
    hyd_key = "hydra_gated" if cond in ("D", "E") else "hydra_train"
    n_rep = N_REPLAY if cond in ("B", "E") else 0
    hcache, hwins = pools[hyd_key]
    assert len(hwins) > 0 and steps > 0, (hyd_key, len(hwins), steps)
    rcache, rwins = pools["droid_replay"]
    hs, rs = Sampler(hwins, rng), Sampler(rwins, rng)
    assert hcache.views.tolist() == rcache.views.tolist()

    def make(_):
        hb = hcache.batch(hs.take(BATCH - n_rep), W7)
        if not n_rep:
            return hb
        rb = rcache.batch(rs.take(n_rep), W7)
        return tuple(torch.cat([x, y]) for x, y in zip(hb, rb))

    pf = Prefetch(make, steps)
    t0, losses = time.time(), []
    for it in range(steps):
        for g in opt.param_groups:
            g["lr"] = lr * min(1.0, (it + 1) / warm)
        f, a, s, d = to_dev(pf.get(), M.device)
        pr = M.fwd(f, a, s, d, hcache.views)
        loss = (pr[:, :-1].float() - f[:, 1:].float()).abs().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        losses.append(loss.item())
        if (it + 1) % log_every == 0 or it == steps - 1:
            print(f"  {cond} lr {lr:g} seed {seed} step {it + 1}/{steps} loss {np.mean(losses[-log_every:]):.4f} "
                  f"({time.time() - t0:.0f}s)", flush=True)
    tm.eval()
    for p in tm.parameters():
        p.requires_grad_(False)
    sd = {k: v.detach().cpu() for k, v in tm.state_dict().items()}
    torch.save({"cond": cond, "lr": lr, "seed": seed, "steps": steps, "state_dict": sd}, out_ckpt)
    return {"train_seconds": round(time.time() - t0, 1), "loss_first100": float(np.mean(losses[:100])),
            "loss_last100": float(np.mean(losses[-100:]))}


def load_trained(M, ckpt):
    c = torch.load(ckpt, map_location="cpu")
    tm = M.fresh()
    if c["cond"] == "C":
        apply_lora(tm, c["seed"])
    tm.load_state_dict(c["state_dict"])
    tm.eval()
    return tm


def run_name(cond, lr, seed):
    return f"{cond}_lr{lr:g}_s{seed}"


# ----------------------------------------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["prep", "search", "choose", "final"])
    p.add_argument("--cache", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--models-dir", default="/workspace/rj/models")
    p.add_argument("--encoder", default="/workspace/rj/vjepa2_1_vitG_384.pt")
    p.add_argument("--phase1-npz", default=os.path.join(HERE, "results", "phase1_22m_150k.npz"))
    p.add_argument("--splits", default=os.path.join(HERE, "data", "hydra_p7_splits.json"))
    p.add_argument("--choices", default=os.path.join(HERE, "results", "phase7", "p7_choices.json"))
    a = p.parse_args()
    os.makedirs(os.path.join(a.out, "ckpt"), exist_ok=True)
    os.makedirs(os.path.join(a.out, "runs"), exist_ok=True)
    device = "cuda"
    torch.cuda.set_device(0)
    T0 = time.time()

    if a.cmd == "choose":
        return choose(a)

    M = Model(a.models_dir, a.encoder, device)
    C = {n: Cache(a.cache, n) for n in ["droid_test", "droid_replay", "droid_val", "hydra"]}
    hy = C["hydra"]
    split = json.load(open(a.splits))
    src_index = [int(os.path.basename(pth).split("_")[1]) for pth in hy.paths]  # ep_0123 -> 123
    eps_of = {k: [j for j, e in enumerate(src_index) if e in set(split[k])] for k in ("train", "val", "test")}
    pools = {
        "hydra_train": (hy, hy.windows(W7, eps_of["train"])),
        "droid_replay": (C["droid_replay"], C["droid_replay"].windows(W7)),
    }
    val_sets = {"hydra_val": (hy, hy.windows(W7, eps_of["val"])), "droid_val": (C["droid_val"], C["droid_val"].windows(W7))}
    test_sets = {"droid_test": (C["droid_test"], C["droid_test"].windows(WIN)),
                 "hydra_test": (hy, hy.windows(WIN, eps_of["test"], stride=HYDRA_TEST_STRIDE))}
    plan_path = os.path.join(a.out, "p7_plan.json")

    assert all(c.wrist == 1 for c in C.values()), "expected views (left, wrist) in every cache"
    if a.cmd == "prep":
        info = {"episodes": {k: len(v) for k, v in eps_of.items()},
                "windows": {"hydra_train_w7": len(pools["hydra_train"][1]),
                            "droid_replay_w7": len(pools["droid_replay"][1]),
                            "droid_replay_w14": len(C["droid_replay"].windows(WIN)),
                            "hydra_val_w7": len(val_sets["hydra_val"][1]), "droid_val_w7": len(val_sets["droid_val"][1]),
                            "droid_test_w14": len(test_sets["droid_test"][1]),
                            "hydra_test_w14_stride4": len(test_sets["hydra_test"][1])},
                "missing_hydra_source_episodes": sorted(set(split["train"] + split["val"] + split["test"]) - set(src_index))}
        print(json.dumps(info, indent=1), flush=True)
        M.fresh()
        # sanity 1: the frozen model reproduces Phase 1 on the DROID holdout (same rows, horizon means within 0.001)
        t1 = time.time()
        dc, dw = test_sets["droid_test"]
        err, ref = eval_rollout(M, dc, dw)
        ph1 = np.load(a.phase1_npz)
        rows_now = [(int(dc.ep_i[k]), s) for k, s in dw]
        rows_p1 = list(zip(ph1["episode"].tolist(), ph1["window_start"].tolist()))
        same_rows = rows_now == rows_p1
        diff = np.abs(err.mean((0, 2)) - ph1["err"].mean((0, 2))) if same_rows else None
        s1 = {"same_rows": same_rows, "windows": len(dw),
              "mean_l1_by_horizon_now": err.mean((0, 2)).round(5).tolist(),
              "mean_l1_by_horizon_phase1": ph1["err"].mean((0, 2)).round(5).tolist(),
              "wrist_by_horizon_now": err[:, :, dc.wrist].mean(0).round(5).tolist(),
              "wrist_by_horizon_phase1": ph1["err"][:, :, dc.wrist].mean(0).round(5).tolist(),
              "max_abs_mean_diff": float(diff.max()) if same_rows else None,
              "max_abs_window_diff": float(np.abs(err - ph1["err"]).max()) if same_rows else None,
              "seconds": round(time.time() - t1, 1)}
        s1["pass"] = bool(same_rows and s1["max_abs_mean_diff"] < 0.001)
        np.savez_compressed(os.path.join(a.out, "runs", "frozen_droid_test.npz"), err=err, ref=ref,
                            rows=np.array(rows_now))
        print("sanity 1", json.dumps(s1), flush=True)
        # sanity 2: frozen error and copy error on HYDRA val vs DROID val (teacher-forced 0.8 s); HYDRA must be harder
        s2 = {}
        for nm, (cc, ww) in val_sets.items():
            e, r = eval_h1(M, cc, ww)
            s2[nm] = {"windows": len(ww), "model_wrist": float(e[:, cc.wrist].mean()),
                      "copy_wrist": float(r[:, cc.wrist].mean()),
                      "model_ext": float(np.delete(e, cc.wrist, 1).mean()),
                      "copy_ext": float(np.delete(r, cc.wrist, 1).mean())}
            s2[nm]["ratio_wrist"] = s2[nm]["model_wrist"] / s2[nm]["copy_wrist"]
            s2[nm]["ratio_ext"] = s2[nm]["model_ext"] / s2[nm]["copy_ext"]
            np.savez_compressed(os.path.join(a.out, "runs", f"frozen_{nm}.npz"), err=e, ref=r)
        # "harder for the model" = higher model / copy-last-frame ratio (scale-free; raw L1 is reported alongside)
        s2["hydra_harder"] = bool(s2["hydra_val"]["ratio_wrist"] > s2["droid_val"]["ratio_wrist"])
        print("sanity 2", json.dumps(s2), flush=True)
        # the surprise gate: frozen wrist error of every HYDRA train window vs the DROID val 90th percentile
        e_tr, _ = eval_h1(M, hy, pools["hydra_train"][1])
        e_dv = np.load(os.path.join(a.out, "runs", "frozen_droid_val.npz"))["err"][:, C["droid_val"].wrist]
        thr = float(np.percentile(e_dv, GATE_PCT))
        above = e_tr[:, hy.wrist] > thr
        wins = pools["hydra_train"][1]
        keep = np.zeros(len(wins), bool)
        for j, (k, s) in enumerate(wins):
            if not above[j]:
                continue
            run = 1
            for step in (-1, 1):
                jj = j + step
                while 0 <= jj < len(wins) and wins[jj][0] == k and wins[jj][1] == s + (jj - j) and above[jj]:
                    run += 1
                    jj += step
            keep[j] = run >= GATE_RUN
        kept = float(keep.mean())
        np.savez_compressed(os.path.join(a.out, "runs", "gate.npz"), err=e_tr, above=above, keep=keep,
                            wins=np.array(wins))
        gate = {"threshold_droid_val_p90": thr, "frac_above": float(above.mean()), "kept_fraction": kept,
                "kept_windows": int(keep.sum())}
        print("gate", json.dumps(gate), flush=True)
        # timing benchmark (full fine-tune, batch 16) and the step count rule
        pools["hydra_gated"] = (hy, [w for w, k in zip(wins, keep) if k])
        t1 = time.time()
        bench_ckpt = os.path.join(a.out, "ckpt", "bench.pt")
        tr = train(M, "A", 3e-5, 99, 60, pools, bench_ckpt, log_every=30)
        sec_step = tr["train_seconds"] / 60
        os.remove(bench_ckpt)
        t2 = time.time()
        _ = eval_rollout(M, hy, test_sets["hydra_test"][1][:256])
        sec_roll_win = (time.time() - t2) / 256
        t3 = time.time()
        _ = eval_h1(M, hy, val_sets["hydra_val"][1][:512])
        sec_h1_win = (time.time() - t3) / 512
        n_val = sum(len(w) for _, w in val_sets.values())
        n_test = sum(len(w) for _, w in test_sets.values())
        proj = {}
        for N in N_CHOICES:
            steps_total = (len(CONDS) * len(LRS) + len(CONDS) * (len(SEEDS) - 1)) * N + 2 * len(SEEDS) * round(kept * N)
            evals = (len(CONDS) * len(LRS) + len(CONDS) * (len(SEEDS) - 1) + 2 * len(SEEDS)) * n_val * sec_h1_win \
                + (7 * len(SEEDS) + 1) * n_test * sec_roll_win
            proj[N] = round((steps_total * sec_step + evals) / 3600, 2)
        N = next((n for n in N_CHOICES if proj[n] <= TRAIN_BUDGET_H), N_CHOICES[-1])
        plan = {"info": info, "sanity1": s1, "sanity2": s2, "gate": gate,
                "bench": {"sec_per_step": sec_step, "sec_per_rollout_window": sec_roll_win,
                          "sec_per_h1_window": sec_h1_win, "projected_hours_by_N": proj, "bench_seconds":
                          round(time.time() - t1, 1)},
                "N": N, "N_short": round(kept * N), "prep_seconds": round(time.time() - T0, 1),
                "gpu": torch.cuda.get_device_name(0)}
        json.dump(plan, open(plan_path, "w"), indent=1)
        print(f"PLAN N={N} N_short={plan['N_short']} projected {proj[N]} h", flush=True)
        if not s1["pass"]:
            print("STOP: sanity 1 failed (Phase 1 not reproduced)", flush=True)
            sys.exit(3)
        if not s2["hydra_harder"]:
            print("STOP: sanity 2 failed (HYDRA is not harder than DROID for the frozen model)", flush=True)
            sys.exit(4)
        print("PREP done", flush=True)
        return

    plan = json.load(open(plan_path))
    g = np.load(os.path.join(a.out, "runs", "gate.npz"))
    gw = [tuple(int(x) for x in w) for w, k in zip(g["wins"], g["keep"]) if k]
    pools["hydra_gated"] = (hy, gw)
    N, NS = plan["N"], plan["N_short"]

    def do_run(cond, lr, seed, steps, tag=None):
        name = tag or run_name(cond, lr, seed)
        res_path = os.path.join(a.out, "runs", f"{name}.json")
        if os.path.exists(res_path):
            return json.load(open(res_path))
        ck = os.path.join(a.out, "ckpt", f"{name}.pt")
        print(f"RUN {name} steps {steps}", flush=True)
        tr = train(M, cond, lr, seed, steps, pools, ck)
        res = {"name": name, "cond": cond, "lr": lr, "seed": seed, "steps": steps, **tr, "val": {}}
        for nm, (cc, ww) in val_sets.items():
            e, r = eval_h1(M, cc, ww)
            res["val"][nm] = {"model_wrist": float(e[:, cc.wrist].mean()), "copy_wrist": float(r[:, cc.wrist].mean()),
                              "model_ext": float(np.delete(e, cc.wrist, 1).mean())}
        json.dump(res, open(res_path, "w"), indent=1)
        print(f"  val {json.dumps(res['val'])}", flush=True)
        return res

    if a.cmd == "search":
        for cond in CONDS:
            for lr in LRS:
                do_run(cond, lr, 0, N)
        print(f"SEARCH done ({(time.time() - T0) / 60:.1f} min)", flush=True)
        return

    if a.cmd == "final":
        if not os.path.exists(a.choices):
            sys.exit("refusing: the choices file (committed before any test evaluation) is missing")
        ch = json.load(open(a.choices))["lr"]
        finals = []
        for cond in CONDS:
            for seed in SEEDS:
                finals.append((cond, ch[cond], seed, N, None))
        for cond in ("D", "E"):
            for seed in SEEDS:
                finals.append((cond, ch[cond], seed, NS, f"{cond}short_lr{ch[cond]:g}_s{seed}"))
        for cond, lr, seed, steps, tag in finals:
            do_run(cond, lr, seed, steps, tag)
        # test evaluation: frozen, then every final model
        names = ["frozen"] + [tag or run_name(c, lr, s) for c, lr, s, _, tag in finals]
        for name in names:
            outp = os.path.join(a.out, "runs", f"test_{name}.npz")
            if os.path.exists(outp):
                continue
            if name == "frozen":
                M.fresh()
            else:
                load_trained(M, os.path.join(a.out, "ckpt", f"{name}.pt"))
            res = {}
            for nm, (cc, ww) in test_sets.items():
                e, r = eval_rollout(M, cc, ww)
                res[f"{nm}_err"], res[f"{nm}_ref"] = e, r
            np.savez_compressed(outp, **res, droid_wrist=C["droid_test"].wrist, hydra_wrist=hy.wrist)
            print(f"TEST {name}: droid wrist h1 {res['droid_test_err'][:, 0, C['droid_test'].wrist].mean():.4f} "
                  f"hydra wrist h1 {res['hydra_test_err'][:, 0, hy.wrist].mean():.4f}", flush=True)
        print(f"FINAL done ({(time.time() - T0) / 60:.1f} min)", flush=True)


def choose(a):
    """The preregistered lr rule, per condition, on validation only."""
    runs = os.path.join(a.out, "runs")
    f_h = np.load(os.path.join(runs, "frozen_hydra_val.npz"))
    f_d = np.load(os.path.join(runs, "frozen_droid_val.npz"))
    plan = json.load(open(os.path.join(a.out, "p7_plan.json")))
    wr = 1  # views are (left, wrist) in every cache; checked in prep via Cache.wrist
    base_h, base_d = float(f_h["err"][:, wr].mean()), float(f_d["err"][:, wr].mean())
    out = {"rule": "lowest HYDRA val wrist error among lrs with DROID val wrist forgetting < 5%; if none qualifies, "
                   "lowest HYDRA val wrist error", "frozen_val": {"hydra": base_h, "droid": base_d},
           "N": plan["N"], "N_short": plan["N_short"], "lr": {}, "table": {}}
    for cond in CONDS:
        rows = []
        for lr in LRS:
            r = json.load(open(os.path.join(runs, f"{run_name(cond, lr, 0)}.json")))
            h, d = r["val"]["hydra_val"]["model_wrist"], r["val"]["droid_val"]["model_wrist"]
            rows.append({"lr": lr, "hydra_val": h, "droid_val": d, "forget": (d - base_d) / base_d})
        ok = [x for x in rows if x["forget"] < FORGET_CAP]
        pick = min(ok or rows, key=lambda x: x["hydra_val"])
        out["lr"][cond] = pick["lr"]
        out["table"][cond] = {"rows": rows, "qualified": bool(ok)}
    os.makedirs(os.path.dirname(a.choices), exist_ok=True)
    json.dump(out, open(a.choices, "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
