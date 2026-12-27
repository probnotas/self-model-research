"""Rung 23: the only door between the simulator and the features. SIMULATION ONLY.

A rollout returns two records. "obs" holds what a real robot can read; "gt" holds simulator truth. Features are computed
from a Signals object, which is built from "obs" alone, adds sensor noise, and raises Disallowed on anything else."""
import numpy as np

ALLOWED = {"q", "u", "gyro", "acc", "grav"}        # encoders, commands, IMU gyro / accelerometer / orientation
FORBIDDEN_WORDS = ("vel", "contact", "force", "torque", "fric", "mass", "slip", "xy", "touch", "held", "fell", "qvel", "gt")
# old 1x noise (Rung 18) and the grounded multipliers (Rung 21). Accelerometer noise was never set before: 0.3 m/s^2 at both.
SD = dict(grounded=dict(q=0.0017, grav=0.0016, gyro=0.05, acc=0.3, u=0.0), stress=dict(q=0.01, grav=0.02, gyro=0.05, acc=0.3, u=0.0),
          clean=dict(q=0.0, grav=0.0, gyro=0.0, acc=0.0, u=0.0))
NSEED = dict(grounded=2311, stress=2312, clean=0)


class Disallowed(RuntimeError):
    pass


class Signals:
    """Noisy sensor streams for one episode, up to a fall. Joint velocity exists only as a difference of noisy positions."""
    __slots__ = ("_d", "n", "dt", "used")

    def __init__(self, obs, seed, profile, dt):
        bad = set(obs) - ALLOWED
        if bad:
            raise Disallowed(f"not a real-robot signal: {sorted(bad)}")
        ok = np.isfinite(obs["q"]).all(1)
        self.n = len(ok) if ok.all() else int(np.argmin(ok))
        self.dt, self.used, r = dt, set(), np.random.default_rng([seed, NSEED[profile], 23])
        self._d = {}
        for k in sorted(obs):
            x = np.asarray(obs[k][:self.n], np.float64)
            self._d[k] = x + SD[profile][k] * r.standard_normal(x.shape)

    def __getitem__(self, k):
        if k not in ALLOWED or any(w in k for w in FORBIDDEN_WORDS):
            raise Disallowed(f"feature tried to read '{k}'")
        self.used.add(k)
        return self._d[k]

    def __contains__(self, k):
        return k in self._d


def self_test():
    o = dict(q=np.zeros((5, 2)), u=np.zeros((5, 2)))
    s = Signals(o, 1, "grounded", 0.02); s["q"]
    for bad in ("vel", "contact", "xy", "torque", "qvel", "friction", "actuator_force"):
        try:
            s[bad]
        except Disallowed:
            continue
        raise AssertionError(bad)
    try:
        Signals(dict(o, vel=np.zeros((5, 3))), 1, "grounded", 0.02)
    except Disallowed:
        return True
    raise AssertionError("gateway accepted simulator velocity")


if __name__ == "__main__":
    print("signal gateway self-test:", self_test())
