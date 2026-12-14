"""Run after acceptance_rates.py --csv rates.csv. Pass rates.csv and an output directory."""

import csv
import sys
import warnings
from pathlib import Path

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
from acceptance_rates import TASKS, wilson

import reacher_delivery as rd
from reacher_delivery.oracle import OrderController, oracle_action

ALLOWED = {"pair.pdf", "evidence.tex", "rates.tex"}


def output(name):
    if name not in ALLOWED:
        raise ValueError(name)
    return destination / name


def rollout(policy):
    env = gym.make("ReacherDelivery/Sequence4-v1")
    env.reset(seed=0)
    arm = env.unwrapped
    points = [arm.fingertip]
    events = ""
    for _ in range(arm.horizon):
        _, reward, _, _, info = env.step(policy(arm))
        events += "".join(e for e in info["events"] if e in "rgby")
        points.append(arm.fingertip)
    balls = arm.ball_positions
    env.close()
    return np.array(points), balls, events, int(reward)


def figure():
    plt.rcParams["pdf.fonttype"] = 42
    a, b = rollout(oracle_action), rollout(OrderController("ybgr"))
    assert a[2:] == ("rgby", 1) and b[2:] == ("ybgr", 0)
    assert all(np.array_equal(a[1][k], p) for k, p in b[1].items())
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.6), layout="constrained")
    colors = dict(r="#cb3847", g="#008568", b="#3172c2", y="#f6c445")
    for ax, (path, balls, tape, reward), title in zip(axes, (a, b), ("Oracle", "Wrong order")):
        ax.set(aspect="equal", xlim=(-0.225, 0.225), ylim=(-0.225, 0.225))
        ax.axis("off")
        ax.add_patch(plt.Circle((0, 0), 0.21, color="#f0f4f7"))
        ax.plot(*path.T, color="#29394d", lw=1.4)
        for i in range(2, 50, 6):
            ax.annotate("", path[i + 1], path[i], arrowprops=dict(arrowstyle="->", color="#29394d"))
        for k, p in balls.items():
            ax.add_patch(plt.Circle(p, 0.02, color=colors.get(k, "#c2cbd4"), zorder=3))
            if k in colors:
                ax.text(
                    *p,
                    k.upper(),
                    ha="center",
                    va="center",
                    color="black" if k == "y" else "white",
                    weight="bold",
                    zorder=4,
                )
        ax.set_title(f"{title}    /    reward {reward}", weight="bold", color="#21354c")
        ax.text(0, -0.23, "  →  ".join(tape.upper()), ha="center", fontsize=12)
    fig.savefig(output("pair.pdf"), metadata={"CreationDate": None})


def tables(file):
    with open(file) as f:
        rows = {(r["horizon"], r["task"], r["policy"]): r for r in csv.DictReader(f)}
    lines = []
    for h in ("60", "200"):
        for task in TASKS:
            cells = [h, task]
            for policy in ("random", "reverse_cycle", "random_order", "clock", "oracle"):
                r = rows[h, task, policy]
                assert int(r["n"]) == 300 and r["n_distractors"] == "4"
                k = int(r["accepted"])
                lo, hi = wilson(k, 300)
                cells.append(f"{100 * k / 300:.1f} [{100 * lo:.1f}, {100 * hi:.1f}]")
            lines.append(" & ".join(cells) + r" \\")
        lines.append(r"\midrule")
    output("rates.tex").write_text("\n".join(lines[:-1]) + "\n")
    env = gym.make("ReacherDelivery/Switch-v1").unwrapped
    values = dict(
        Horizon=env.horizon,
        LongH=200,
        Trials=300,
        Radius=env.touch_threshold,
        Deadline=env.signal_window[-1],
        Grey=env.n_distractors,
        Substeps=env.frame_skip,
        Probability=env.p_signal,
        Release=rd.__version__,
        Success=1,
        Failure=0,
        Confidence=95,
        MatchH=100,
        Tolerance=r"10^{-3}",
        ExampleSeed=0,
        Median=int(float(rows["60", "Sequence4", "oracle"]["steps_median"])),
        Hits=rows["60", "Sequence4", "random_order"]["accepted"],
    )
    output("evidence.tex").write_text("".join("\\newcommand{\\" + k + "}{" + str(v) + "}\n" for k, v in values.items()))


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    destination = Path(sys.argv[2])
    destination.mkdir(exist_ok=True)
    figure()
    tables(sys.argv[1])
