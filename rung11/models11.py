"""Rung 11 models.

JEPA with a body code (the self-model that adapts): Rung 10's encoder (256-256-64 GELU), EMA target
(decay 0.99) and predictor (256-256-64), trained with the same loss (prediction + VICReg variance +
0.04 covariance). The predictor's first layer is split into three input pathways, which is the same
function as one Dense on concat[z, a, c]:
    h = Lz z + La a + Lc c (+ LoRA on the action pathway: (a A^T) B^T, rank 4, B starts at 0)
The 16-dim body code c is held at 0 during pretraining (nominal data only); Lc stays at its random
initialisation, so adapting c moves the first layer along a fixed random 16-dim subspace.
SIMULATION ONLY.
"""
import jax
import jax.numpy as jnp
import numpy as np
import optax
import flax.linen as nn

CODE_DIM, LORA_R, LAT = 16, 4, 64


class Enc(nn.Module):                               # identical to rung10/signals.py Enc
    @nn.compact
    def __call__(self, x):
        return nn.Dense(LAT)(nn.gelu(nn.Dense(256)(nn.gelu(nn.Dense(256)(x)))))


class PredC(nn.Module):
    @nn.compact
    def __call__(self, z, a, c, lora=None):
        h = nn.Dense(256, name="Lz")(z) + nn.Dense(256, use_bias=False, name="La")(a) \
            + nn.Dense(256, use_bias=False, name="Lc")(c)
        if lora is not None:
            h = h + (a @ lora["A"].T) @ lora["B"].T
        return nn.Dense(LAT)(nn.gelu(nn.Dense(256)(nn.gelu(h))))


ENC, PRED = Enc(), PredC()


def init_lora(key, nu):
    return dict(A=jax.random.normal(key, (LORA_R, nu)) / np.sqrt(nu), B=jnp.zeros((256, LORA_R)))


def jepa_terms(e, p, tgt, c, lora, s, a, s2):
    z = ENC.apply(e, s)
    zt = jax.lax.stop_gradient(ENC.apply(tgt, s2))
    cc = jnp.broadcast_to(c, (s.shape[0], CODE_DIM))
    pred_l = ((PRED.apply(p, z, a, cc, lora) - zt) ** 2).sum(-1).mean()
    std = jnp.sqrt(z.var(0) + 1e-4)
    var_l = jnp.mean(jax.nn.relu(1.0 - std))
    zc = z - z.mean(0); cov = (zc.T @ zc) / (z.shape[0] - 1)
    cov_l = (jnp.sum(cov ** 2) - jnp.sum(jnp.diag(cov) ** 2)) / z.shape[1]
    return pred_l, var_l, cov_l


def full_loss(e, p, tgt, c, lora, s, a, s2):
    pl, vl, cl = jepa_terms(e, p, tgt, c, lora, s, a, s2)
    return pl + 1.0 * vl + 0.04 * cl


def fit_jepa_code(S, A, S2, seed, epochs, bs=1024):
    """Rung 10's fit_jepa with the body-code predictor; c = 0 throughout; no LoRA."""
    norm = dict(sm=S.mean(0), ss=S.std(0) + 1e-6, am=A.mean(0), as_=A.std(0) + 1e-6)
    Sn, S2n = ((S - norm["sm"]) / norm["ss"]).astype(np.float32), ((S2 - norm["sm"]) / norm["ss"]).astype(np.float32)
    An = ((A - norm["am"]) / norm["as_"]).astype(np.float32)
    k1, k2 = jax.random.split(jax.random.PRNGKey(seed))
    pe = ENC.init(k1, jnp.zeros((1, S.shape[1])))
    pp = PRED.init(k2, jnp.zeros((1, LAT)), jnp.zeros((1, A.shape[1])), jnp.zeros((1, CODE_DIM)))
    params, target, c0 = dict(e=pe, p=pp), pe, jnp.zeros(CODE_DIM)
    opt = optax.adamw(1e-3, weight_decay=1e-4); st = opt.init(params)

    @jax.jit
    def upd(prm, tgt, st, s, a, s2):
        l, g = jax.value_and_grad(lambda q: full_loss(q["e"], q["p"], tgt, c0, None, s, a, s2))(prm)
        u, st = opt.update(g, st, prm)
        prm = optax.apply_updates(prm, u)
        tgt = jax.tree_util.tree_map(lambda t, o: 0.99 * t + 0.01 * o, tgt, prm["e"])
        return prm, tgt, st, l
    rng = np.random.default_rng(seed)
    for ep in range(epochs):
        perm, tot, nb = rng.permutation(len(Sn)), 0.0, 0
        for i in range(0, len(perm) - bs + 1, bs):
            b = perm[i:i + bs]
            params, target, st, l = upd(params, target, st, Sn[b], An[b], S2n[b]); tot += float(l); nb += 1
        if ep in (0, epochs - 1):
            print(f"    jepa-code seed {seed} epoch {ep + 1}/{epochs} loss {tot / max(nb, 1):.4f}", flush=True)
    return dict(e=params["e"], p=params["p"], target=target, c=c0, norm=norm)


def nie(e, p, tgt, c, lora, s, a, s2):
    """Normalized imagination error on one probe set: mean ||pred - target latent||^2 divided by the
    target latents' total variance (1 - R^2 in the model's own target space; scale-free across models)."""
    z, zt = ENC.apply(e, s), ENC.apply(tgt, s2)
    cc = jnp.broadcast_to(c, (s.shape[0], CODE_DIM))
    err = ((PRED.apply(p, z, a, cc, lora) - zt) ** 2).sum(-1).mean()
    var = ((zt - zt.mean(0)) ** 2).sum(-1).mean()
    return err / (var + 1e-9)


# ---------------------------------------------------------------- analytical FLOPs (per sample)
def dense_flops(i, o):
    return 2 * i * o


def flops_per_sample(ds, nu):
    """Forward FLOPs of the encoder and predictor (multiply-adds x 2; activations ignored)."""
    fe = dense_flops(ds, 256) + dense_flops(256, 256) + dense_flops(256, LAT)
    fp = dense_flops(LAT + nu + CODE_DIM, 256) + dense_flops(256, 256) + dense_flops(256, LAT)
    fl = dense_flops(nu, LORA_R) + dense_flops(LORA_R, 256)
    return fe, fp, fl


def update_flops(strategy, ds, nu, batch):
    """FLOPs of ONE gradient step at this batch size, by the accounting fixed in PREREG.md:
    backward = 2x forward for layers whose weights get gradients, 1x for layers only passed through.
    full/replay: online encoder fwd+bwd, target encoder fwd, predictor fwd+bwd, VICReg covariance, EMA.
    code / code_lora: encoder and target are frozen, so their latents are computed once per transition
    (counted separately as encode_per_transition) and each step costs predictor fwd + input-gradient
    backward (+ LoRA fwd/bwd)."""
    fe, fp, fl = flops_per_sample(ds, nu)
    if strategy in ("full", "replay"):
        n_enc = sum(np.prod(s) for s in ((ds, 256), (256, 256), (256, LAT))) + 256 + 256 + LAT
        per = 3 * fe + fe + 3 * fp
        return dict(step=int(batch * per + 2 * batch * LAT * LAT + 3 * n_enc), encode_per_transition=0)
    if strategy == "code":
        return dict(step=int(batch * 2 * fp), encode_per_transition=int(2 * fe))
    if strategy == "code_lora":
        return dict(step=int(batch * (2 * fp + 3 * fl)), encode_per_transition=int(2 * fe))
    return dict(step=0, encode_per_transition=0)
