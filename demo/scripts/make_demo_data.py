"""Record the exact substep inputs to the task automaton from the installed wheel."""

import hashlib
import json
import platform
import sys
import warnings
from multiprocessing import Pool
from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np

import reacher_delivery as rd
from reacher_delivery.oracle import CycleController, OrderController, oracle_action, clock_staged_action, task_balls

POLICIES = ["oracle", "wrong", "random_order", "reverse", "random", "clock"]
TASKS = ["Sequence1", "Sequence2", "Sequence3", "Sequence4", "Switch"]
VERSIONS = ["v1", "Fixed-v2"]
SEEDS = list(range(12))


def record(job):
    task, version, seed, name = job
    warnings.filterwarnings("ignore")
    env = gym.make(f"ReacherDelivery/{task}-{version}", observe_time=name == "clock")
    env.reset(seed=seed)
    u = env.unwrapped
    rng = np.random.default_rng(1000003 * (1 + seed))
    word = u.automaton.shortest_word()
    if task == "Switch" and u._signal_at in range(1, 7):
        word = "ryg"
    policy = {
        "oracle": oracle_action,
        "wrong": OrderController(word[::-1] if len(word) > 1 else "gr"),
        "random_order": OrderController("".join(rng.permutation(list(task_balls(u))))),
        "reverse": CycleController(),
        "clock": clock_staged_action,
        "random": lambda _: rng.uniform(-1, 1, 2),
    }[name]
    frames = []
    step = u.automaton.step

    def capture(state, onsets, signal=False):
        new = step(state, onsets, signal)

        def angle(body):
            matrix = u.data.body(body).xmat
            return np.arctan2(matrix[3], matrix[0])

        first = angle("body0")
        measured = u.fingertip
        pose = [first, angle("body1") - first, *measured]
        # Read link orientations at the same RK4 stage as the measured tip. Store in millionths.
        frames.append([*(round(float(x) * 1e6) for x in pose), "".join(sorted(onsets)), int(signal), new, 0])
        return new

    u.automaton.step = capture
    for t in range(u.horizon):
        _, reward, done, _, _ = env.step(policy(u))
        frames[-1][-1] = int(reward)
        assert len(frames) == (t + 1) * 2
    assert done
    balls = {k: list(np.round(p, 7)) for k, p in u.ball_positions.items()}
    env.close()
    return [task, version, seed, name, balls, frames]


def write(path, x):
    path.write_text(json.dumps(x, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(t, v, s, p) for t in TASKS for v in VERSIONS for s in SEEDS for p in POLICIES]
    hashes = {}
    with Pool(10) as pool:
        for i, row in enumerate(pool.imap(record, jobs)):
            if i % 72 == 0:
                group = []
            group.append(row[2:])
            if len(group) == 72:
                f = out / f"{row[0]}-{row[1]}.json"
                write(f, group)
                hashes[f.name] = hashlib.sha256(f.read_bytes()).hexdigest()
    write(
        out / "MANIFEST.json",
        dict(
            package=rd.__version__,
            python=platform.python_version(),
            mujoco=mujoco.__version__,
            seeds=SEEDS,
            files=hashes,
        ),
    )
