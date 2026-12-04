"""Privileged scripted controllers: the oracle and the controls of the benchmark.

:func:`oracle_action` reads the hidden automaton state, picks the ball whose touch brings the automaton closest to
acceptance, and drives the fingertip there. In every task a touch of any other task ball rejects, and straight
joint-space paths brush a non-target ball in about 40% of four-ball episodes, so each leg is planned: before the leg
starts, the controller simulates candidate paths on a copy of the physics state (the real dynamics, the real touch test)
and keeps the fastest one it finds that ends in the onset of the target and never comes within ``touch_threshold +
TOUCH_MARGIN`` of a forbidden ball. A ball that the fingertip starts on (the one it has just touched) becomes an
obstacle once the fingertip is clear of it. A candidate is the joint-space PD law toward the target, either directly or
through one fingertip-space via-point. The leg is then executed with the same law; the simulated and executed
trajectories are identical, so a planned leg cannot touch a forbidden ball. The oracle does not read the future signal
schedule: if the signal fires when the fingertip can no longer avoid a ball that the signal has just made wrong, the
episode is rejected.

Use the oracle to check solvability, to record demonstrations, and as an upper reference; it is not a learning baseline.

The controls use the same planned reaching controller and never read the automaton state:

* :class:`OrderController` visits task balls in a fixed order, once or cyclically. With ``REVERSE_CYCLE`` (yellow,
  blue, green, red, repeated) it is the reverse-order cycle; with a uniformly random permutation of the task's balls it
  is the random-order oracle, the order-blind reference; with ``"rbg"`` or ``"ryg"`` on Switch it is a signal-blind
  oracle.
* :func:`clock_staged_action` heads for the k-th ball of the task's shortest accepting sequence during the k-th part of
  the episode. It needs only the clock, the ball positions and (for Switch) the signal, not memory of the touches.
"""

from __future__ import annotations

from collections.abc import Sequence

import mujoco
import numpy as np

from .automata import BALL_EVENTS
from .env import _segment_point_distance

__all__ = [
    "REVERSE_CYCLE",
    "TOUCH_MARGIN",
    "CycleController",
    "OrderController",
    "clock_staged_action",
    "forbidden_balls",
    "inverse_kinematics",
    "next_target",
    "oracle_action",
    "pd_action",
    "reach_action",
    "task_balls",
]

L1, L2 = 0.1, 0.11
TOUCH_MARGIN = 0.005
MAX_LEG_STEPS = 40
SWITCH_RADII = (0.03, 0.06)
N_FEASIBLE = 3
REVERSE_CYCLE = "ybgr"


def inverse_kinematics(xy: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Joint angles that put the fingertip at ``xy``; picks the elbow branch closest to ``q``."""
    x, y = xy
    r2 = x * x + y * y
    c2 = np.clip((r2 - L1 * L1 - L2 * L2) / (2 * L1 * L2), -1.0, 1.0)
    best = None
    for sign in (1.0, -1.0):
        q1 = sign * np.arccos(c2)
        q1 = float(np.clip(q1, -3.0, 3.0))
        q0 = np.arctan2(y, x) - np.arctan2(L2 * np.sin(q1), L1 + L2 * np.cos(q1))
        q0 = q[0] + (q0 - q[0] + np.pi) % (2 * np.pi) - np.pi
        cand = np.array([q0, q1])
        if best is None or np.abs(cand - q).sum() < np.abs(best - q).sum():
            best = cand
    return best


def _pd(goal: np.ndarray, q: np.ndarray, qd: np.ndarray, kp: float = 2.0, kd: float = 0.15) -> np.ndarray:
    return np.clip(kp * (inverse_kinematics(goal, q) - q) - kd * qd, -1.0, 1.0)


def pd_action(env, goal: np.ndarray) -> np.ndarray:
    """Joint-space PD toward the inverse kinematics of ``goal`` (the unplanned, straight controller)."""
    return _pd(np.asarray(goal, dtype=np.float64), env.data.qpos[:2].copy(), env.data.qvel[:2].copy())


def next_target(env) -> str | None:
    """The ball the oracle heads for, or ``None`` once the automaton has accepted or rejected."""
    automaton = env.automaton
    u = env.automaton_state
    d_now = automaton.distance_to_accept(u)
    if d_now is None or d_now == 0:
        return None
    best, best_d = None, None
    for p in BALL_EVENTS:
        d = automaton.distance_to_accept(automaton.next_state(u, p))
        if d is not None and d < d_now and (best_d is None or d < best_d):
            best, best_d = p, d
    return best


def forbidden_balls(env) -> tuple[str, ...]:
    """Task balls whose touch would make acceptance impossible from the current automaton state."""
    automaton = env.automaton
    u = env.automaton_state
    return tuple(p for p in BALL_EVENTS if automaton.distance_to_accept(automaton.next_state(u, p)) is None)


# ---------------------------------------------------------------------------------------------- leg planning
def _scratch_data(env) -> mujoco.MjData:
    data = env.__dict__.get("_planner_data")
    if data is None:
        data = mujoco.MjData(env.model)
        env.__dict__["_planner_data"] = data
    return data


def _simulate_leg(env, data, target: int, avoid: Sequence[int], via, r_switch: float, max_steps: int):
    """Roll out one leg from the current state. Return ``[(state_key, action), ...]`` if it ends in the onset of the
    target with no onset of an avoided ball and the margin kept, else ``None``."""
    model = env.model
    mujoco.mj_copyData(data, model, env.data)
    labels = env.ball_labels
    balls = env._balls
    thr = env.touch_threshold
    guard = thr + TOUCH_MARGIN
    fid = env._fingertip_id
    target_label = labels[target]
    avoid_labels = {labels[i] for i in avoid}
    prev_tip = env._prev_tip.copy()
    prev_level = env._prev_labels
    # A ball the fingertip starts near (the one it has just touched) is guarded once the fingertip is clear of it.
    guarded = {i: float(np.linalg.norm(prev_tip - balls[i])) >= guard for i in avoid}
    goal = balls[target] if via is None else np.asarray(via, dtype=np.float64)
    switched = via is None
    out = []
    for step in range(max_steps):
        q = data.qpos[:2].copy()
        qd = data.qvel[:2].copy()
        if not switched and float(np.linalg.norm(data.xpos[fid][:2] - goal)) < r_switch:
            switched = True
            goal = balls[target]
        action = _pd(goal, q, qd)
        out.append(((env._t + step, data.qpos.tobytes(), data.qvel.tobytes()), action))
        for k in range(env.frame_skip):
            data.ctrl[:] = action
            mujoco.mj_step(model, data)
            tip = data.xpos[fid][:2].copy()
            for i in avoid:
                d = _segment_point_distance(prev_tip, tip, balls[i])
                if guarded[i]:
                    if d < guard:
                        return None
                elif d >= guard:
                    guarded[i] = True
            if env.touch_test == "swept":
                level = frozenset(env._touched_swept(prev_tip, tip))
            elif k == env.frame_skip - 1:
                level = frozenset(env._touching(tip))
            else:
                level = None
            prev_tip = tip
            if level is None:
                continue
            onsets = level - prev_level
            prev_level = level
            if onsets & avoid_labels:
                return None
            if target_label in onsets:
                return out
    return None


def _candidates(env, target_xy: np.ndarray, avoid_xy: list[np.ndarray]) -> list[np.ndarray]:
    """Via-points in reach and clear of the avoided balls, cheapest estimated joint motion first."""
    q = env.data.qpos[:2].copy()
    points = []
    for centre in avoid_xy + [target_xy]:
        for radius in (0.045, 0.065):
            for j in range(16):
                angle = 2 * np.pi * j / 16
                points.append(centre + radius * np.array([np.cos(angle), np.sin(angle)]))
    for radius in (0.05, 0.09, 0.13, 0.17, 0.20):
        for j in range(24):
            angle = 2 * np.pi * j / 24
            points.append(radius * np.array([np.cos(angle), np.sin(angle)]))
    scored = []
    for p in points:
        r = float(np.linalg.norm(p))
        if r < 0.04 or r > 0.20:
            continue
        if any(float(np.linalg.norm(p - c)) < env.touch_threshold + 0.015 for c in avoid_xy):
            continue
        q_via = inverse_kinematics(p, q)
        q_end = inverse_kinematics(target_xy, q_via)
        scored.append((float(np.abs(q_via - q).max() + np.abs(q_end - q_via).max()), len(scored), p))
    scored.sort(key=lambda s: (s[0], s[1]))
    return [p for _, _, p in scored]


def _plan_leg(env, target: str, avoid: Sequence[str]):
    data = _scratch_data(env)
    labels = env.ball_labels
    ti = labels.index(target)
    ai = [labels.index(p) for p in avoid]
    best = _simulate_leg(env, data, ti, ai, None, 0.0, MAX_LEG_STEPS)
    if best is not None:
        return best
    target_xy = env._balls[ti]
    avoid_xy = [env._balls[i] for i in ai]
    cap, found = MAX_LEG_STEPS, 0
    for via in _candidates(env, target_xy, avoid_xy):
        for r_switch in SWITCH_RADII:
            leg = _simulate_leg(env, data, ti, ai, via, r_switch, cap)
            if leg is not None:
                best, cap, found = leg, len(leg) - 1, found + 1
        if found >= N_FEASIBLE or cap < 1:
            break
    return best


def reach_action(env, target: str, avoid: Sequence[str] = (), plan: bool = True) -> np.ndarray:
    """Action that drives the fingertip to the ball ``target`` without touching any ball in ``avoid``.

    With ``plan=False``, or nothing to avoid, this is the straight joint-space PD law toward the target. Otherwise the
    leg is planned as described in the module docstring and the plan is reused while the state matches it exactly.
    If no candidate is safe, the straight law is used (counted in ``env._reach_stats["fallbacks"]``).
    """
    goal = env.ball_positions[target]
    avoid = tuple(p for p in avoid if p != target)
    if not plan or not avoid or target in env.touching:
        return pd_action(env, goal)
    stats = env.__dict__.setdefault("_reach_stats", {"plans": 0, "fallbacks": 0})
    plan_key = (env._balls.tobytes(), target, avoid)
    state_key = (env._t, env.data.qpos.tobytes(), env.data.qvel.tobytes())
    cached = env.__dict__.get("_reach_plan")
    if cached is not None and cached[0] == plan_key and state_key in cached[1]:
        return cached[1][state_key]
    stats["plans"] += 1
    leg = _plan_leg(env, target, avoid)
    if leg is None:
        stats["fallbacks"] += 1
        env.__dict__["_reach_plan"] = None
        return pd_action(env, goal)
    env.__dict__["_reach_plan"] = (plan_key, dict(leg))
    return leg[0][1]


def oracle_action(env, plan: bool = True) -> np.ndarray:
    """Action for ``env`` (the unwrapped :class:`~reacher_delivery.env.ReacherDeliveryEnv`)."""
    target = next_target(env)
    if target is None:
        return np.clip(-0.15 * env.data.qvel[:2], -1.0, 1.0)
    return reach_action(env, target, forbidden_balls(env), plan=plan)


# ---------------------------------------------------------------------------------------------- controls
def task_balls(env) -> str:
    """The task balls that some transition of the task automaton reads, in ``BALL_EVENTS`` order."""
    used = {e for (_, e) in env.automaton.transitions if e in BALL_EVENTS}
    return "".join(p for p in BALL_EVENTS if p in used)


class OrderController:
    """Visit the balls in ``order`` and avoid the other task balls on the way; never reads the automaton state.

    Call it with the unwrapped environment each step. It moves to the next ball once the fingertip touches the current
    one and starts over when a new episode begins. With ``cycle=False`` it holds still after the last ball; with
    ``cycle=True`` it starts the order again.
    """

    def __init__(self, order: str, cycle: bool = False, plan: bool = True):
        if not order or any(c not in BALL_EVENTS for c in order):
            raise ValueError(f"order must be a non-empty string over {''.join(BALL_EVENTS)}")
        self.order = order
        self.cycle = bool(cycle)
        self.plan = plan
        self._i = 0
        self._last_t = -1

    def __call__(self, env) -> np.ndarray:
        if env._t == 0 or env._t <= self._last_t:
            self._i = 0
        self._last_t = env._t
        if self._i < len(self.order) and self.order[self._i] in env.touching:
            self._i += 1
            if self.cycle and len(self.order) > 1:
                self._i %= len(self.order)
        if self._i >= len(self.order):
            return np.clip(-0.15 * env.data.qvel[:2], -1.0, 1.0)
        target = self.order[self._i]
        return reach_action(env, target, [p for p in BALL_EVENTS if p != target], plan=self.plan)


class CycleController(OrderController):
    """Visit the four task balls in a fixed cyclic order (``REVERSE_CYCLE`` by default), whatever the task."""

    def __init__(self, order: str = REVERSE_CYCLE, plan: bool = True):
        super().__init__(order, cycle=True, plan=plan)


def clock_staged_action(env, order: str | None = None, plan: bool = True) -> np.ndarray:
    """Head for ``order[k]`` during the k-th of ``len(order)`` equal parts of the episode (memoryless).

    ``order`` defaults to the task's shortest accepting ball sequence: ``rgby`` for Sequence4; for Switch, red, then
    yellow if the signal has fired so far (``info["signal_fired"]``, which this control is given) and blue otherwise,
    then green.
    """
    if order is None:
        u = env.automaton.initial
        if env.automaton.uses_signal and env._signal_fired_at > 0:
            u = env.automaton.next_state(u, "s")
        order = env.automaton.shortest_word(u)
    stage = min(len(order) - 1, env._t * len(order) // env.horizon)
    target = order[stage]
    return reach_action(env, target, [p for p in BALL_EVENTS if p != target], plan=plan)
