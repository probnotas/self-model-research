#!/usr/bin/env bash
# Pinned stack + playground 0.2.0 (installed --no-deps; its extra deps installed under the same pins).
set -e
cd "$(dirname "$0")"
python -c "import jax; assert jax.__version__ == '0.8.2' and jax.devices()[0].platform == 'gpu'" 2>/dev/null || bash ../rung11/setup.sh
export PIP_BREAK_SYSTEM_PACKAGES=1
pip install -q --no-deps playground==0.2.0
pip install -q -c requirements-g1.txt etils mediapy ml-collections lxml tqdm orbax-checkpoint scikit-learn matplotlib
python - <<'PY'
import jax, brax, mujoco
from mujoco_playground import registry
print('jax', jax.__version__, 'brax', brax.__version__, 'mujoco', mujoco.__version__, 'devices', jax.devices())
env = registry.load('G1JoystickFlatTerrain', config_overrides={'impl': 'jax'})
print('G1 loaded: nq', env.mj_model.nq, 'nu', env.mj_model.nu, 'ctrl_dt', env.dt)
PY
