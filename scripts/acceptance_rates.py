"""Acceptance rates of the reference policies on the registered ReacherDelivery tasks (the README tables).

Every episode is built with ``gym.make(env_id, **kwargs)`` from the registered IDs of ``--version`` (``v1`` or
``v2``); ``--kwargs`` passes any further constructor keyword arguments as JSON. Policies:

* ``random``: uniform random actions in [-1, 1]^2.
* ``hold5``, ``hold10`` (any ``holdK``): a uniform random action repeated for K steps.
* ``oracle``: the privileged oracle (reads the automaton state).
* ``reverse_cycle``: visit yellow, blue, green, red, cyclically (order-blind control).
* ``random_order``: visit the task's balls once in a uniformly random order (order-blind reference, about 1/k! of
  the oracle rate for a k-ball sequence).
* ``clock``: ``observe_time=True``; head for the k-th ball in the k-th part of the episode (Switch: given the signal).
* ``blind_rbg``, ``blind_ryg``: Switch only; visit red, blue, green (or red, yellow, green) whatever the signal.

Example::

    python scripts/acceptance_rates.py --horizons 60 200 --episodes 300 --csv rates.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import warnings
from multiprocessing import Pool

import numpy as np

POLICIES = ("random", "oracle", "reverse_cycle", "random_order", "clock", "blind_rbg", "blind_ryg")
TASKS = ("Sequence1", "Sequence2", "Sequence3", "Sequence4", "Switch")


def _episode(job):
    warnings.filterwarnings("ignore")
    import gymnasium as gym

    import reacher_delivery  # noqa: F401  (registers the IDs)
    from reacher_delivery.oracle import (
        REVERSE_CYCLE,
        CycleController,
        OrderController,
        clock_staged_action,
        oracle_action,
        task_balls,
    )

    task, policy, seed, kwargs, version = job
    kwargs = dict(kwargs)
    if policy == "clock":
        kwargs["observe_time"] = True
    env = gym.make(f"ReacherDelivery/{task}-{version}", **kwargs)
    env.reset(seed=seed)
    u = env.unwrapped
    rng = np.random.default_rng(1_000_003 * (1 + seed))
    if policy == "random":
        act = lambda e: rng.uniform(-1.0, 1.0, size=2)  # noqa: E731
    elif policy.startswith("hold"):
        k = int(policy[4:])
        state = {"a": None}

        def act(e):
            if (e._t % k) == 0 or state["a"] is None:
                state["a"] = rng.uniform(-1.0, 1.0, size=2)
            return state["a"]

    elif policy == "oracle":
        act = oracle_action
    elif policy == "reverse_cycle":
        act = CycleController(REVERSE_CYCLE)
    elif policy == "random_order":
        balls = list(task_balls(u))
        act = OrderController("".join(rng.permutation(balls)))
    elif policy == "clock":
        act = clock_staged_action
    elif policy in ("blind_rbg", "blind_ryg"):
        act = OrderController(policy[-3:])
    else:
        raise ValueError(policy)
    accept_step = None
    max_progress = 0.0
    while True:
        _, reward, term, trunc, info = env.step(act(u))
        max_progress = max(max_progress, float(info["progress"]))
        if accept_step is None and info["accepted"]:
            accept_step = info["t"]
        if term or trunc:
            break
    env.close()
    return dict(
        task=task,
        policy=policy,
        seed=seed,
        accepted=bool(info["accepted"]),
        progress=float(info["progress"]),
        max_progress=max_progress,
        accept_step=accept_step,
        signal_fired=bool(info["signal_fired"]),
        reward=float(reward),
    )


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (math.nan, math.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def summarise(rows):
    acc = [r["accepted"] for r in rows]
    steps = [r["accept_step"] for r in rows if r["accept_step"] is not None]
    k, n = int(sum(acc)), len(acc)
    lo, hi = wilson(k, n)
    return dict(
        n=n,
        accepted=k,
        rate=k / n,
        ci_low=lo,
        ci_high=hi,
        progress_positive=float(np.mean([r["progress"] > 0 for r in rows])),
        ever_progress=float(np.mean([r["max_progress"] > 0 for r in rows])),
        mean_progress=float(np.mean([r["progress"] for r in rows])),
        steps_median=float(np.median(steps)) if steps else math.nan,
        steps_p95=float(np.percentile(steps, 95)) if steps else math.nan,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--episodes", type=int, default=300)
    parser.add_argument("--first-seed", type=int, default=0)
    parser.add_argument("--horizons", type=int, nargs="+", default=[60, 200])
    parser.add_argument("--n-distractors", type=int, nargs="+", default=[4])
    parser.add_argument("--tasks", nargs="+", default=list(TASKS))
    parser.add_argument("--policies", nargs="+", default=list(POLICIES))
    parser.add_argument("--kwargs", type=json.loads, default={}, help="extra constructor kwargs as JSON")
    parser.add_argument("--version", default="v1", help="registered version suffix: v1 or v2")
    parser.add_argument("--workers", type=int, default=min(32, os.cpu_count() or 1))
    parser.add_argument("--csv", help="write one row per configuration and policy")
    parser.add_argument("--episodes-csv", help="write one row per episode")
    args = parser.parse_args()

    seeds = range(args.first_seed, args.first_seed + args.episodes)
    configs, jobs = [], []
    for horizon in args.horizons:
        for nd in args.n_distractors:
            for task in args.tasks:
                kwargs = dict(args.kwargs, horizon=horizon, n_distractors=nd)
                for policy in args.policies:
                    if policy.startswith("blind_") and task != "Switch":
                        continue
                    configs.append((horizon, nd, task, policy))
                    jobs += [(task, policy, s, tuple(sorted(kwargs.items())), args.version) for s in seeds]
    with Pool(args.workers) as pool:
        results = pool.map(_episode, jobs, chunksize=4)

    table, episodes, i = [], [], 0
    for horizon, nd, task, policy in configs:
        rows = results[i : i + len(seeds)]
        i += len(seeds)
        table.append(dict(horizon=horizon, n_distractors=nd, task=task, policy=policy, **summarise(rows)))
        episodes += [dict(horizon=horizon, n_distractors=nd, **r) for r in rows]

    print(
        "| horizon | distractors | task | policy | accepted | rate [95% CI] | final progress > 0 | steps to accept (median, p95) |"
    )
    print("| --- | --- | --- | --- | --- | --- | --- | --- |")
    for r in table:
        print(
            f"| {r['horizon']} | {r['n_distractors']} | {r['task']} | {r['policy']} | {r['accepted']}/{r['n']} | "
            f"{r['rate']:.3f} [{r['ci_low']:.3f}, {r['ci_high']:.3f}] | {r['progress_positive']:.3f} | "
            f"{r['steps_median']:.0f}, {r['steps_p95']:.0f} |"
        )
    for path, rows in ((args.csv, table), (args.episodes_csv, episodes)):
        if path:
            with open(path, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)


if __name__ == "__main__":
    main()
