"""SHA-256 digests of fixed-seed ReacherDelivery v1 trajectories, used to check that the v1 IDs do not change.

For every registered ``-v1`` ID and seeds 0..4 the script records two episodes: uniform random actions from a seeded
generator, and the privileged oracle. Each digest covers every observation, action, reward, termination flag and the
automaton state at every step, as float64 / int64 bytes. ``tests/fixtures/v1_trajectory_hashes.json`` was written by
this script from a checkout of commit 503853a, the internal build that first defined the v1 IDs; ``tests/test_v1_frozen.py`` recomputes the digests with the
installed package and compares them.

To compare an installed package against a checkout of 503853a directly::

    python scripts/v1_trajectory_hashes.py --out now.json
    PYTHONPATH=/path/to/503853a/src python scripts/v1_trajectory_hashes.py --out v100.json
    diff now.json v100.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import warnings

import numpy as np

TASKS = ("Sequence1", "Sequence2", "Sequence3", "Sequence4", "Switch")
SEEDS = (0, 1, 2, 3, 4)
POLICIES = ("random", "oracle")


def numpy_simd() -> str:
    """NumPy's enabled runtime SIMD targets, e.g. "X86_V3 X86_V4 AVX512_ICL".

    NumPy picks its transcendental kernels by these targets, so the oracle's trigonometry, and with it the oracle
    digests, can differ in the last bits between processors with and without AVX-512.
    """
    try:
        from numpy._core._multiarray_umath import __cpu_dispatch__, __cpu_features__
    except ImportError:  # NumPy 1.x
        from numpy.core._multiarray_umath import __cpu_dispatch__, __cpu_features__

    return " ".join(t for t in __cpu_dispatch__ if __cpu_features__.get(t))


def episode_digest(env_id: str, seed: int, policy: str) -> str:
    import gymnasium as gym

    import reacher_delivery  # noqa: F401  (registers the IDs)
    from reacher_delivery.oracle import oracle_action

    env = gym.make(env_id)
    obs, _ = env.reset(seed=seed)
    rng = np.random.default_rng(seed)
    h = hashlib.sha256()
    h.update(np.asarray(obs, dtype=np.float64).tobytes())
    while True:
        if policy == "random":
            action = rng.uniform(-1.0, 1.0, size=2)
        else:
            action = oracle_action(env.unwrapped)
        action = np.asarray(action, dtype=np.float64)
        obs, reward, terminated, truncated, info = env.step(action)
        h.update(action.tobytes())
        h.update(np.asarray(obs, dtype=np.float64).tobytes())
        h.update(np.asarray([reward], dtype=np.float64).tobytes())
        h.update(np.asarray([terminated, truncated, info["automaton_state"], info["t"]], dtype=np.int64).tobytes())
        if terminated or truncated:
            break
    env.close()
    return h.hexdigest()


def compute(version="v1") -> dict[str, str]:
    return {
        f"ReacherDelivery/{task}-{suffix}|seed={seed}|{policy}": episode_digest(
            f"ReacherDelivery/{task}-{suffix}", seed, policy
        )
        for task in TASKS
        for suffix in (("v1",) if version == "v1" else ("v2", "Fixed-v2"))
        for seed in SEEDS
        for policy in POLICIES
    }


def main() -> None:
    warnings.filterwarnings("ignore")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True)
    parser.add_argument("--version", choices=("v1", "v2"), default="v1")
    args = parser.parse_args()
    import gymnasium
    import mujoco

    import reacher_delivery

    record = {
        "package_version": reacher_delivery.__version__,
        "machine": platform.machine(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "gymnasium": gymnasium.__version__,
        "mujoco": mujoco.__version__,
        "numpy_simd": numpy_simd(),
        "digests": compute(args.version),
    }
    with open(args.out, "w") as f:
        json.dump(record, f, indent=1, sort_keys=True)
        f.write("\n")


if __name__ == "__main__":
    main()
