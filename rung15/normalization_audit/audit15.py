"""Normalization audit for Rung 15 detector B (read-only; simulation only, CPU).
Re-runs Rung 15 tuning-split rollouts and computes the per-visit log residual twice:
  norm = Rung 15 as run: |apply_mlp(inverse,[S,S2]) - A|   (normalized prediction vs raw action)
  raw  = un-normalized:   |apply_mlp(...)*ys + ym - A|
Usage: python audit15.py N_HEALTHY N_PER_COND OUT.json
"""
import json, os, sys
import numpy as np
REPO = "/Users/armaansharma/Downloads/self-model-research"
sys.path.insert(0, os.path.join(REPO, "rung15"))
import fleet15 as F            # noqa: E402
import signals as S10          # noqa: E402  (rung10, put on path by fleet15)
import jax, jax.numpy as jnp   # noqa: E402

NH, NC, OUT = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
st = json.load(open(os.path.join(F.RES, "strengths.json")))


def run(specs, robots, batch=150):
    E = F.setup(); env = E["env"]; mi = E["det"]["inverse"]; nm = mi["norm"]
    pairs = [(sp, r) for sp in specs for r in robots]
    res = {k: [] for k in ("norm", "raw")}; RM, FL = [], []
    skip = int(round(F.SKIP_S / F.DT))
    for b0 in range(0, len(pairs), batch):
        chunk = pairs[b0:b0 + batch]
        sch = [F.schedule(sp, env, r) for sp, r in chunk]
        stacked = {k: jnp.asarray(np.stack([s[k] for s in sch]), jnp.float32) for k in sch[0]}
        keys = jnp.stack([jax.random.PRNGKey(sp["seed"] * 10 + r) for sp, r in chunk])
        S, A, fell = [np.asarray(x) for x in jax.device_get(E["roll"](keys, stacked))]
        P = S10.apply_mlp(mi, np.concatenate([S[:, :-1], S[:, 1:]], -1))
        Ac = A[:, :-1]
        Bs = dict(norm=np.linalg.norm(P - Ac, axis=-1), raw=np.linalg.norm(P * nm["ys"] + nm["ym"] - Ac, axis=-1))
        ok = F.valid(fell)[:, :-1]
        for n, (sp, r) in enumerate(chunk):
            for k, Bv in Bs.items():
                v_ = []
                for v in range(F.N_VISITS):
                    sl = slice(v * F.VSTEPS + skip, min((v + 1) * F.VSTEPS, F.T - 1))
                    m = ok[n, sl]
                    v_.append(np.log(Bv[n, sl][m].mean()) if m.mean() >= 0.5 else np.nan)
                res[k].append(v_)
            FL.append([int(fell[n, v * F.VSTEPS:(v + 1) * F.VSTEPS].sum()) for v in range(F.N_VISITS)])
            RM.append(list(sp["orders"][r]))
    return {k: np.array(v) for k, v in res.items()}, np.array(RM, int), np.array(FL, int)


out = dict(n_healthy_seeds=NH, n_per_cond=NC)
H = [F.spec("tune", "healthy", i, None) for i in range(NH)]
Vh, RMh, FLh = run(H, range(F.N_ROBOTS))
saved = np.array(json.load(open(os.path.join(F.RES, "healthy_tune.json")))["V"])[:NH * F.N_ROBOTS]
out["repro_max_abs_diff_vs_healthy_tune_json"] = float(np.nanmax(np.abs(Vh["norm"] - saved)))
med = {k: {r: float(np.nanmedian(Vh[k][RMh == r])) for r in range(6)} for k in Vh}
out["healthy"] = {k: dict(room_median=med[k], mean_B=float(np.nanmean(np.exp(Vh[k]))),
                          visit_sd_log=float(np.nanstd(Vh[k] - np.vectorize(med[k].get)(RMh))),
                          p025=float(np.nanpercentile(Vh[k] - np.vectorize(med[k].get)(RMh), 2.5)),
                          p975=float(np.nanpercentile(Vh[k] - np.vectorize(med[k].get)(RMh), 97.5)))
                  for k in Vh}
out["sizes"] = {}
for c in F.BODYC + F.WORLDC:
    specs = [F.spec("tune", c, i, st["chosen"][c]) for i in range(NC)]
    V, RM, FL = run(specs, [0])
    row = dict(strength=st["chosen"][c], saved_size_strengths_json=next(
        r["size"] for r in st["table"][c] if r["strength"] == st["chosen"][c]))
    for k in V:
        sz, fr = F.sizes(c, specs, V[k], RM, FL, med[k])
        ex = V[k] - np.vectorize(med[k].get)(RM)
        app = np.stack([F.appears(c, sp, RM[n]) for n, sp in enumerate(specs)])
        row[k] = dict(size=sz, size_over_visit_sd=sz / out["healthy"][k]["visit_sd_log"],
                      frac_visits_below_median=float(np.nanmean(ex[app] < 0)))
    row["fall_visit_frac"] = fr
    out["sizes"][c] = row
    print(c, json.dumps(row), flush=True)
json.dump(out, open(OUT, "w"), indent=1)
print(json.dumps({k: v for k, v in out.items() if k != "sizes"}, indent=1))
