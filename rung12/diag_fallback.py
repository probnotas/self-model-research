"""Rung 12 diagnostic (exploratory, after the humanoid fallback gate failed): why did the fallback never learn?

Runs the fallback TRAINING environment (bank resets, pushes; no domain randomization) under three policies:
zero action, the trained fallback, and the walking policy. Records episode length (cap 300 steps), the reason
each episode ended, and the mean per-step reward terms. Seeds 3095000+ (Phase 0's exploratory block area,
not used by any Rung 12 split). Writes <OUT>/<body>/diag_fallback.json. SIMULATION ONLY.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common12 as C  # noqa: E402
import fallback12 as FB  # noqa: E402

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

N, T = 64, 300


def run(env, pol, key):
    def ep(k):
        st = env.reset(k)

        def body(c, _):
            st, alive, L = c
            a = pol(st.obs)
            nst = env.step(st, a)
            z = nst.pipeline_state.q[2]
            alive2 = alive & (nst.done < 0.5)
            return (nst, alive2, L + alive2.astype(jnp.int32)), (z, nst.reward, alive, jnp.sum(a ** 2))
        (_, _, L), (z, r, al, a2) = jax.lax.scan(body, (st, jnp.array(True), jnp.array(0, jnp.int32)), None, T)
        return L, z, r, al, a2, st.pipeline_state.q[2]
    return jax.jit(jax.vmap(ep))(jax.random.split(key, N))


def main():
    body = os.environ.get("DIAG_BODY", "humanoid")
    bk = np.load(os.path.join(C.out_dir(body), "bank.npz"))
    env = FB.make_env(body, bk["q"], bk["qd"])
    base = C.make_env(body)
    pols = dict(zero=lambda o: jnp.zeros(env.action_size),
                fallback=C.load_policy(base, FB.fallback_path(body)),
                walk=C.load_policy(base, C.walk_policy_path(body)))
    out = dict(body=body, n=N, cap_steps=T, fall_z=C.BODY[body]["fall_z"], zmax=FB.REWARD[body]["zmax"],
               bank_z=dict(min=float(bk["q"][:, 2].min()), median=float(np.median(bk["q"][:, 2])), max=float(bk["q"][:, 2].max())))
    for name, pol in pols.items():
        L, z, r, al, a2, z0 = [np.asarray(x) for x in run(env, pol, jax.random.PRNGKey(3095000))]
        last = np.array([z[i, min(L[i], T - 1)] for i in range(N)])
        ended = L < T
        out[name] = dict(
            mean_len=float(L.mean()), median_len=float(np.median(L)), frac_full=float((L >= T).mean()),
            end_low=int((ended & (last < C.BODY[body]["fall_z"])).sum()),
            end_high=int((ended & (last > FB.REWARD[body]["zmax"])).sum()),
            end_nonfinite=int((ended & ~np.isfinite(last)).sum()),
            reward_per_step_alive=float((r * al).sum() / max(al.sum(), 1)),
            action_sq_per_step=float((a2 * al).sum() / max(al.sum(), 1)),
            z_reset=dict(min=float(z0.min()), median=float(np.median(z0)), max=float(z0.max())))
        print(name, json.dumps(out[name]), flush=True)
    json.dump(out, open(os.path.join(C.out_dir(body), "diag_fallback.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
