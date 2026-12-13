"""Measure the oracle's red-onset and second-ball-onset steps on Switch, to choose the early signal window (1, W).

The signal must fire before the red onset in most episodes; otherwise an oracle that ignores the signal and always
goes red, blue, green is accepted in most episodes. For each W this prints the fraction of (episode, signal step)
pairs, with the signal step uniform on 1..W, in which the signal fires strictly before (and at or before) the red
onset, and the gap from the signal to the second-ball onset.

Example::

    python scripts/signal_window.py --episodes 300
"""

from __future__ import annotations

import argparse
import os
import warnings
from multiprocessing import Pool

import numpy as np


def _episode(job):
    warnings.filterwarnings("ignore")
    import gymnasium as gym

    import reacher_delivery  # noqa: F401
    from reacher_delivery.oracle import oracle_action

    seed, horizon, nd, version = job
    env = gym.make(f"ReacherDelivery/Switch-{version}", p_signal=0.0, horizon=horizon, n_distractors=nd)
    env.reset(seed=seed)
    u = env.unwrapped
    red = second = None
    while True:
        _, _, term, trunc, info = env.step(oracle_action(u))
        if red is None and "r" in info["events"]:
            red = info["t"]
        elif red is not None and second is None and "b" in info["events"]:
            second = info["t"]
        if term or trunc:
            break
    return red, second, bool(info["accepted"])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--episodes", type=int, default=300)
    parser.add_argument("--horizon", type=int, default=60)
    parser.add_argument("--n-distractors", type=int, default=4)
    parser.add_argument("--max-w", type=int, default=12)
    parser.add_argument("--version", default="v1", help="registered version suffix: v1 or v2")
    parser.add_argument("--workers", type=int, default=min(32, os.cpu_count() or 1))
    args = parser.parse_args()
    with Pool(args.workers) as pool:
        res = pool.map(_episode, [(s, args.horizon, args.n_distractors, args.version) for s in range(args.episodes)])
    red = np.array([r[0] for r in res], dtype=float)
    second = np.array([r[1] for r in res], dtype=float)
    print(f"episodes {len(res)}, oracle accepted {np.mean([r[2] for r in res]):.3f} (Switch, no signal)")
    q = [0, 1, 5, 25, 50, 75, 95, 100]
    print("red onset step percentiles", dict(zip(q, np.percentile(red, q).round(1).tolist())))
    print("second-ball onset step percentiles", dict(zip(q, np.percentile(second, q).round(1).tolist())))
    print()
    print("| W | P(signal < red onset) | P(signal <= red onset) | signal-to-second-ball gap: min, 5%, median |")
    print("| --- | --- | --- | --- |")
    for w in range(2, args.max_w + 1):
        steps = np.arange(1, w + 1)
        strict = np.mean([(steps < r).mean() for r in red])
        weak = np.mean([(steps <= r).mean() for r in red])
        gaps = (second[:, None] - steps[None, :]).ravel()
        print(
            f"| {w} | {strict:.4f} | {weak:.4f} | {gaps.min():.0f}, {np.percentile(gaps, 5):.0f}, {np.median(gaps):.0f} |"
        )


if __name__ == "__main__":
    main()
