"""Rung 10-style B and C, normalized vs un-normalized, on Rung 15 tune-split rollouts (robot 0).
Models: rung11/results/ant/detectors.pkl (Rung 10 fit_mlp method; Rung 10's own models are not on disk).
Also a model-free proxy for normalized B: |(A - ym)/ys - A| (what B_norm would be if the inverse model were perfect).
Usage: python audit_bc.py N OUT.json   (simulation only, CPU)"""
import json, os, sys
import numpy as np
REPO = "/Users/armaansharma/Downloads/self-model-research"
sys.path.insert(0, os.path.join(REPO, "rung15"))
import fleet15 as F            # noqa: E402
import signals as S10          # noqa: E402
import jax, jax.numpy as jnp   # noqa: E402

N, OUT = int(sys.argv[1]), sys.argv[2]
st = json.load(open(os.path.join(F.RES, "strengths.json")))
E = F.setup(); env = E["env"]; mi, mf = E["det"]["inverse"], E["det"]["forward"]


def feats(S, A):
    Sx, S2, Ac = S[:, :-1], S[:, 1:], A[:, :-1]
    Pi = S10.apply_mlp(mi, np.concatenate([Sx, S2], -1))
    Pf = S10.apply_mlp(mf, np.concatenate([Sx, Ac], -1))
    ni, nf = mi["norm"], mf["norm"]
    return dict(B_norm=np.linalg.norm(Pi - Ac, axis=-1),
                B_raw=np.linalg.norm(Pi * ni["ys"] + ni["ym"] - Ac, axis=-1),
                B_proxy=np.linalg.norm((Ac - ni["ym"]) / ni["ys"] - Ac, axis=-1),
                C_norm=np.linalg.norm((Pf - (S2 - Sx)) / mf["state_std"], axis=-1),
                C_raw=np.linalg.norm((Pf * nf["ys"] + nf["ym"] - (S2 - Sx)) / mf["state_std"], axis=-1))


def run(cond):
    specs = [F.spec("tune", cond, i, st["chosen"].get(cond)) for i in range(N)]
    sch = [F.schedule(sp, env, 0) for sp in specs]
    stacked = {k: jnp.asarray(np.stack([s[k] for s in sch]), jnp.float32) for k in sch[0]}
    keys = jnp.stack([jax.random.PRNGKey(sp["seed"] * 10) for sp in specs])
    S, A, fell = [np.asarray(x) for x in jax.device_get(E["roll"](keys, stacked))]
    f = feats(S, A); ok = F.valid(fell)[:, :-1]
    skip = int(round(F.SKIP_S / F.DT))
    vis = {k: np.full((N, F.N_VISITS), np.nan) for k in f}
    app = np.stack([F.appears(cond, sp, sp["orders"][0]) for sp in specs]) if cond != "healthy" else np.ones((N, 12), bool)
    for n in range(N):
        for v in range(F.N_VISITS):
            sl = slice(v * F.VSTEPS + skip, min((v + 1) * F.VSTEPS, F.T - 1))
            m = ok[n, sl]
            if m.mean() >= 0.5:
                for k in f:
                    vis[k][n, v] = np.log(f[k][n, sl][m].mean())
    step = {k: f[k][ok] for k in f}
    return vis, app, step


def auc(pos, neg):
    pos, neg = pos[np.isfinite(pos)], neg[np.isfinite(neg)]
    r = np.argsort(np.argsort(np.r_[pos, neg])) + 1
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


Hv, Ha, Hs = run("healthy")
out = dict(n=N, healthy={}, conds={})
for k in Hv:
    out["healthy"][k] = dict(step_mean=float(Hs[k].mean()), visit_sd_log=float(np.nanstd(Hv[k])))
out["healthy_step_corr"] = {a + "~" + b: float(np.corrcoef(Hs[a], Hs[b])[0, 1])
                            for a, b in [("B_norm", "B_raw"), ("B_norm", "B_proxy"), ("C_norm", "C_raw")]}
out["healthy_visit_corr"] = {a + "~" + b: float(np.corrcoef(*[np.nan_to_num(Hv[x].ravel()) for x in (a, b)])[0, 1])
                             for a, b in [("B_norm", "B_raw"), ("B_norm", "B_proxy"), ("C_norm", "C_raw")]}
for c in ["weak", "damp", "payload", "weak_slope", "fric_global", "force_local"]:
    V, app, _ = run(c)
    row = {}
    for k in V:
        mu, sd = np.nanmedian(Hv[k]), np.nanstd(Hv[k])
        x = V[k][app]
        row[k] = dict(size=float(np.nanmedian(x) - mu), size_over_sd=float((np.nanmedian(x) - mu) / sd),
                      auc_vs_healthy=auc(x, Hv[k].ravel()))
    out["conds"][c] = row
    print(c, json.dumps(row), flush=True)
json.dump(out, open(OUT, "w"), indent=1)
print(json.dumps({k: v for k, v in out.items() if k != "conds"}, indent=1))
