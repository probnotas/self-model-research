"""Small MLP regression in JAX, one compile per shape. Used for the self-model and the body-velocity estimator."""
import functools
import jax, jax.numpy as jnp, numpy as np, optax


def init(key, sizes):
    ks = jax.random.split(key, len(sizes) - 1)
    return [(jax.random.normal(k, (a, b)) * np.sqrt(1.0 / a), jnp.zeros(b)) for k, a, b in zip(ks, sizes[:-1], sizes[1:])]


def forward(p, x):
    for W, b in p[:-1]:
        x = jax.nn.gelu(x @ W + b)
    return x @ p[-1][0] + p[-1][1]


def fit(X, Y, seed=0, hidden=(256, 256), steps=6000, bs=1024, lr=2e-3):
    n = dict(xm=X.mean(0), xs=X.std(0) + 1e-6, ym=Y.mean(0), ys=Y.std(0) + 1e-6)
    x, y = jnp.asarray((X - n["xm"]) / n["xs"], jnp.float32), jnp.asarray((Y - n["ym"]) / n["ys"], jnp.float32)
    opt = optax.adamw(optax.cosine_decay_schedule(lr, steps), weight_decay=1e-4)
    p = init(jax.random.PRNGKey(seed), (X.shape[1],) + tuple(hidden) + (Y.shape[1],)); st = opt.init(p)

    @functools.partial(jax.jit, static_argnums=3)
    def run(p, st, key, k):
        def one(c, key):
            p, st = c
            i = jax.random.randint(key, (bs,), 0, x.shape[0])
            l, g = jax.value_and_grad(lambda p: ((forward(p, x[i]) - y[i]) ** 2).mean())(p)
            u, st = opt.update(g, st, p)
            return (optax.apply_updates(p, u), st), l
        return jax.lax.scan(one, (p, st), jax.random.split(key, k))
    (p, st), l = run(p, st, jax.random.PRNGKey(seed + 1), steps)
    return dict(p=jax.device_get(p), n=n, loss=float(l[-200:].mean()))


_f = jax.jit(forward)


def predict(m, X):
    x = ((X - m["n"]["xm"]) / m["n"]["xs"]).astype(np.float32)
    k = 4096                                   # fixed chunk so it compiles once
    out = [np.asarray(_f(m["p"], np.concatenate([x[i:i + k], np.zeros((k - len(x[i:i + k]), x.shape[1]), np.float32)])))[:len(x[i:i + k])] for i in range(0, len(x), k)]
    return np.concatenate(out) * m["n"]["ys"] + m["n"]["ym"]
