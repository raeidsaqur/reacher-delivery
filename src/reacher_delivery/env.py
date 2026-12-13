"""ReacherDelivery: a two-link MuJoCo reacher that must touch coloured balls in a task-defined order."""

from __future__ import annotations

from importlib.resources import files
from typing import Any

import mujoco
import numpy as np
from gymnasium import utils
from gymnasium.envs.mujoco.mujoco_env import MujocoEnv
from gymnasium.spaces import Box

from .automata import BALL_EVENTS, COLOUR_NAMES, TaskAutomaton, make_task

__all__ = ["ReacherDeliveryEnv", "SMIRL_LAYOUT"]

XML_PATH = str(files("reacher_delivery") / "assets" / "reacher_delivery.xml")

# Ball centres of the SMIRL ReacherDelivery environment (f-IRL reacher_env.py, rm=True branch).
SMIRL_LAYOUT = {
    "r": (0.10, 0.13),
    "g": (0.10, -0.10),
    "b": (-0.10, 0.13),
    "y": (0.00, 0.08),
}

MAX_DISTRACTORS = 4
REWARD_MODES = ("terminal", "progress", "smirl_legacy")
TOUCH_TESTS = ("swept", "endpoint")

DEFAULT_CAMERA_CONFIG = {
    "trackbodyid": 0,
    "distance": 0.9,
    "azimuth": 90.0,
    "elevation": -90.0,
    "lookat": np.array([0.0, 0.0, 0.0]),
}


def _segment_point_distance(a: np.ndarray, b: np.ndarray, p: np.ndarray) -> float:
    ab = b - a
    denom = float(ab @ ab)
    t = 0.0 if denom == 0.0 else float(np.clip((p - a) @ ab / denom, 0.0, 1.0))
    return float(np.linalg.norm(a + t * ab - p))


class ReacherDeliveryEnv(MujocoEnv, utils.EzPickle):
    """Touch coloured balls in the order a task automaton specifies; the reward arrives at the end of the episode.

    A modified version of the SMIRL ReacherDelivery environment (Saqur, Garg and Rudzicz, 2022), itself a modification
    of the Gym MuJoCo Reacher. The observation shows the arm and every ball but not the automaton state, so the reward is
    a function of the history of touches rather than of the current state.

    Args:
        task: ``"sequence1"`` .. ``"sequence4"``, ``"switch"``, or a :class:`~reacher_delivery.automata.TaskAutomaton`.
        reward_mode: ``"terminal"`` pays 1 at the final step if the automaton accepted and 0 at every other step;
            ``"progress"`` pays the automaton progress in [0, 1] at the final step (0 after a rejection);
            ``"smirl_legacy"`` is SMIRL's dense per-step reward (``-|a|^2 - 0.1`` until acceptance, ``+10`` for every
            automaton transition toward acceptance when ``legacy_training_bonus``). The legacy reward reveals the
            automaton state and is not a delayed-reward task.
        horizon: Episode length in steps. The episode terminates (``terminated=True``) at this step, and only there,
            unless ``terminate_on_accept``. A rejected episode runs to the horizon like any other.
        n_distractors: Grey balls (0..4) that no task refers to. Their touch onsets appear in ``info["events"]``.
        fixed_layout: Put the four task balls at the SMIRL positions instead of sampling a layout per episode.
        p_signal: Probability per episode that the exogenous signal fires. Defaults to 0.5 for tasks that read the
            signal (Switch) and 0 otherwise.
        signal_window: ``(first, last)`` steps, inclusive, from which the signal step is drawn uniformly when it fires.
            The default ``(1, 6)`` is early: under the oracle the red onset happens at step 6 or later, and the signal
            fires strictly before it in 99.8% of episodes (``scripts/signal_window.py``, 300 seeds, horizon 60, four
            distractors). The agent must then remember a one-step impulse until the second ball (oracle gap: median 14
            steps, minimum 6). ``last`` is capped at the horizon.
        observe_signal: Append a channel that is 1 on the step the signal fires and 0 otherwise. Defaults to True for
            tasks that read the signal and False otherwise; ``False`` for a task that reads it is the hidden-signal
            ablation.
        observe_time: Append the elapsed fraction of the episode, ``t / horizon``. Off by default: with the clock
            observed, a memoryless policy that heads for the k-th ball during the k-th part of the episode solves the
            ordered tasks, so the clock is a control setting, not the benchmark.
        touch_threshold: Fingertip-to-ball-centre distance that counts as a touch (0.02 as in SMIRL).
        touch_test: ``"swept"`` checks the fingertip path within each physics substep and advances the automaton
            once per substep, so touches are never skipped and their order is kept. ``"endpoint"`` checks only the
            fingertip position at the end of each step and advances the automaton once per step, as SMIRL did.
        terminate_on_accept: End the episode as soon as the automaton accepts. Off by default, because ending early
            reveals the moment of success.
        legacy_training_bonus: The ``+10`` transition bonus of ``"smirl_legacy"``.
        layout_radius: Inner and outer radius of the annulus from which ball centres are sampled.
        min_separation: Minimum distance between sampled ball centres.
        start_clearance: Minimum distance between the initial fingertip and every ball centre.
        frame_skip: Physics substeps per environment step (timestep 0.01 s).
        action_repeat: Times the agent's action is repeated per environment step: each step runs
            ``frame_skip * action_repeat`` physics substeps with the same torque, and the touch test still checks every
            substep. ``horizon`` and ``signal_window`` count environment (agent) steps. The default 1 is v1.
        ball_size: Rendered radius of every ball. ``None`` (default) draws the balls with radius ``touch_threshold``, so
            a ball is drawn exactly as large as its touch region; with the v1 defaults this is the model's 0.02. The ball
            size does not affect the physics, the observation or the touch test.
        observe_relative: Append the fingertip-to-ball vector ``ball - fingertip`` of every ball (task balls, then
            distractors, in the order of the ball positions), as Gymnasium's Reacher observes its fingertip-to-target
            vector. It is a function of the observation, so it changes how easy the observation is to use, not what it
            contains; it says nothing about the automaton or the order. Off by default (v1).
    """

    metadata = {
        "render_modes": ["human", "rgb_array", "depth_array", "rgbd_tuple"],
        "render_fps": 50,
    }

    def __init__(
        self,
        task: str | TaskAutomaton = "sequence4",
        reward_mode: str = "terminal",
        horizon: int = 60,
        n_distractors: int = 4,
        fixed_layout: bool = False,
        p_signal: float | None = None,
        signal_window: tuple[int, int] = (1, 6),
        observe_signal: bool | None = None,
        observe_time: bool = False,
        touch_threshold: float = 0.02,
        touch_test: str = "swept",
        terminate_on_accept: bool = False,
        legacy_training_bonus: bool = True,
        layout_radius: tuple[float, float] = (0.06, 0.19),
        min_separation: float = 0.06,
        start_clearance: float = 0.05,
        frame_skip: int = 2,
        default_camera_config: dict[str, Any] | None = None,
        action_repeat: int = 1,
        ball_size: float | None = None,
        observe_relative: bool = False,
        **kwargs,
    ):
        utils.EzPickle.__init__(
            self,
            task,
            reward_mode,
            horizon,
            n_distractors,
            fixed_layout,
            p_signal,
            signal_window,
            observe_signal,
            observe_time,
            touch_threshold,
            touch_test,
            terminate_on_accept,
            legacy_training_bonus,
            layout_radius,
            min_separation,
            start_clearance,
            frame_skip,
            default_camera_config,
            action_repeat,
            ball_size,
            observe_relative,
            **kwargs,
        )
        if reward_mode not in REWARD_MODES:
            raise ValueError(f"reward_mode must be one of {REWARD_MODES}")
        if touch_test not in TOUCH_TESTS:
            raise ValueError(f"touch_test must be one of {TOUCH_TESTS}")
        if not 0 <= n_distractors <= MAX_DISTRACTORS:
            raise ValueError(f"n_distractors must be in 0..{MAX_DISTRACTORS}")
        if horizon < 1:
            raise ValueError("horizon must be positive")
        if int(action_repeat) != action_repeat or action_repeat < 1:
            raise ValueError("action_repeat must be a positive integer")
        if int(frame_skip) != frame_skip or frame_skip < 1:
            raise ValueError("frame_skip must be a positive integer")
        if not touch_threshold > 0:
            raise ValueError("touch_threshold must be positive")
        if ball_size is not None and not ball_size > 0:
            raise ValueError("ball_size must be positive")
        r_in, r_out = layout_radius
        if not 0.02 <= r_in < r_out <= 0.20:
            raise ValueError("layout_radius must satisfy 0.02 <= inner < outer <= 0.20 (the fingertip's reach)")

        self.automaton = task if isinstance(task, TaskAutomaton) else make_task(task)
        self.reward_mode = reward_mode
        self.horizon = int(horizon)
        self.n_distractors = int(n_distractors)
        self.fixed_layout = bool(fixed_layout)
        if p_signal is None:
            p_signal = 0.5 if self.automaton.uses_signal else 0.0
        if not 0.0 <= p_signal <= 1.0:
            raise ValueError("p_signal must be in [0, 1]")
        self.p_signal = float(p_signal)
        w_first, w_last = (int(w) for w in signal_window)
        if not 1 <= w_first <= w_last:
            raise ValueError("signal_window must satisfy 1 <= first <= last")
        self.signal_window = (w_first, w_last)
        self.observe_signal = self.automaton.uses_signal if observe_signal is None else bool(observe_signal)
        self.observe_time = bool(observe_time)
        self.touch_threshold = float(touch_threshold)
        self.touch_test = touch_test
        self.terminate_on_accept = bool(terminate_on_accept)
        self.legacy_training_bonus = bool(legacy_training_bonus)
        self.layout_radius = (float(r_in), float(r_out))
        self.min_separation = float(min_separation)
        self.start_clearance = float(start_clearance)
        self.action_repeat = int(action_repeat)
        self.ball_size = self.touch_threshold if ball_size is None else float(ball_size)
        self.observe_relative = bool(observe_relative)

        self.ball_labels: tuple[str, ...] = BALL_EVENTS + tuple(f"d{i}" for i in range(self.n_distractors))
        obs_dim = 2 + 2 + 2 + 2 + 2 * len(self.ball_labels) + int(self.observe_time) + int(self.observe_signal)
        if self.observe_relative:
            obs_dim += 2 * len(self.ball_labels)
        observation_space = Box(low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float64)

        # Instance metadata without render_fps while MujocoEnv checks it, so any frame_skip is accepted.
        self.metadata = {"render_modes": list(type(self).metadata["render_modes"])}
        MujocoEnv.__init__(
            self,
            XML_PATH,
            int(frame_skip) * self.action_repeat,
            observation_space=observation_space,
            default_camera_config=default_camera_config or DEFAULT_CAMERA_CONFIG,
            **kwargs,
        )
        self.metadata = {
            "render_modes": ["human", "rgb_array", "depth_array", "rgbd_tuple"],
            "render_fps": int(np.round(1.0 / self.dt)),
        }

        body_names = [COLOUR_NAMES[p] for p in BALL_EVENTS] + [f"distractor{i}" for i in range(MAX_DISTRACTORS)]
        self._mocap_ids = [int(self.model.body(name).mocapid[0]) for name in body_names]
        for i in range(self.n_distractors, MAX_DISTRACTORS):
            self.model.geom_rgba[self.model.geom(f"distractor{i}").id, 3] = 0.0
        for name in body_names:
            geom_id = self.model.geom(name).id
            if self.model.geom_size[geom_id, 0] != self.ball_size:
                self.model.geom_size[geom_id, 0] = self.ball_size
        self._fingertip_id = self.model.body("fingertip").id

        self._t = 0
        self._u = self.automaton.initial
        self._balls = np.zeros((len(self.ball_labels), 2))
        self._prev_tip = np.zeros(2)
        self._prev_labels: frozenset[str] = frozenset()
        self._signal_at = -1
        self._signal_fired_at = -1
        self._last_signal = False

    # ------------------------------------------------------------------ properties
    @property
    def automaton_state(self) -> int:
        return self._u

    @property
    def accepted(self) -> bool:
        return self._u == self.automaton.accepting

    @property
    def rejected(self) -> bool:
        return self._u == self.automaton.rejecting

    @property
    def fingertip(self) -> np.ndarray:
        return self.data.xpos[self._fingertip_id][:2].copy()

    @property
    def ball_positions(self) -> dict[str, np.ndarray]:
        return {label: self._balls[i].copy() for i, label in enumerate(self.ball_labels)}

    @property
    def touching(self) -> frozenset[str]:
        """Balls touched at the last touch evaluation (the last substep with the swept test)."""
        return self._prev_labels

    # ------------------------------------------------------------------ reset
    def _sample_point(self) -> np.ndarray:
        r_in, r_out = self.layout_radius
        radius = np.sqrt(self.np_random.uniform(r_in**2, r_out**2))
        angle = self.np_random.uniform(-np.pi, np.pi)
        return np.array([radius * np.cos(angle), radius * np.sin(angle)])

    def _sample_layout(self, tip: np.ndarray) -> np.ndarray | None:
        balls: list[np.ndarray] = []
        if self.fixed_layout:
            balls = [np.array(SMIRL_LAYOUT[p], dtype=np.float64) for p in BALL_EVENTS]
            if any(np.linalg.norm(b - tip) < self.start_clearance for b in balls):
                return None
        while len(balls) < len(self.ball_labels):
            for _ in range(200):
                p = self._sample_point()
                if np.linalg.norm(p - tip) < self.start_clearance:
                    continue
                if any(np.linalg.norm(p - q) < self.min_separation for q in balls):
                    continue
                balls.append(p)
                break
            else:
                return None
        return np.stack(balls)

    def reset_model(self):
        for _ in range(100):
            qpos = self.init_qpos + self.np_random.uniform(low=-0.1, high=0.1, size=self.model.nq)
            qvel = self.init_qvel + self.np_random.uniform(low=-0.005, high=0.005, size=self.model.nv)
            self.set_state(qpos, qvel)
            tip = self.fingertip
            balls = self._sample_layout(tip)
            if balls is not None:
                break
        else:
            raise RuntimeError(
                "could not sample a ball layout; loosen layout_radius, min_separation or start_clearance"
            )

        self._balls = balls
        for i, mocap_id in enumerate(self._mocap_ids[: len(self.ball_labels)]):
            self.data.mocap_pos[mocap_id] = (balls[i, 0], balls[i, 1], 0.01)
        mujoco.mj_forward(self.model, self.data)

        # Draw the signal schedule every episode, whatever p_signal is, so the random stream does not depend on it.
        fires = self.np_random.uniform() < self.p_signal
        w_last = min(self.signal_window[1], self.horizon)
        w_first = min(self.signal_window[0], w_last)
        when = int(self.np_random.integers(w_first, w_last + 1))
        self._signal_at = when if fires else -1
        self._signal_fired_at = -1
        self._last_signal = False

        self._t = 0
        self._u = self.automaton.initial
        self._prev_tip = self.fingertip
        self._prev_labels = frozenset(self._touching(self._prev_tip))
        return self._get_obs()

    def _get_reset_info(self) -> dict[str, Any]:
        return self._info(labels=(), events=())

    # ------------------------------------------------------------------ step
    def _touching(self, tip: np.ndarray) -> list[str]:
        d = np.linalg.norm(self._balls - tip, axis=1)
        return [label for label, di in zip(self.ball_labels, d) if di < self.touch_threshold]

    def _touched_swept(self, a: np.ndarray, b: np.ndarray) -> list[str]:
        return [
            label
            for label, p in zip(self.ball_labels, self._balls)
            if _segment_point_distance(a, b, p) < self.touch_threshold
        ]

    def step(self, action):
        action = np.asarray(action, dtype=np.float64)
        d_start = self.automaton.distance_to_accept(self._u)
        t = self._t + 1
        signal_now = t == self._signal_at
        step_labels: set[str] = set()
        step_events: set[str] = set()

        for k in range(self.frame_skip):
            self.do_simulation(action, 1)
            tip = self.fingertip
            last = k == self.frame_skip - 1
            if self.touch_test == "swept":
                touched = self._touched_swept(self._prev_tip, tip)
            elif last:
                touched = self._touching(tip)
            else:
                touched = None
            self._prev_tip = tip
            if touched is None:
                continue
            level = frozenset(touched)
            onsets = level - self._prev_labels
            step_labels |= level
            step_events |= onsets
            self._prev_labels = level
            signal = signal_now and (k == 0 or self.touch_test == "endpoint")
            self._u = self.automaton.step(self._u, onsets, signal=signal)

        self._t = t
        self._last_signal = signal_now
        if signal_now:
            self._signal_fired_at = t

        terminated = t >= self.horizon or (self.terminate_on_accept and self.accepted)
        reward = self._reward(action, d_start, terminated)
        observation = self._get_obs()
        info = self._info(labels=tuple(sorted(step_labels)), events=tuple(sorted(step_events)))
        if self.render_mode == "human":
            self.render()
        return observation, reward, terminated, False, info

    def _reward(self, action: np.ndarray, d_start: int | None, terminated: bool) -> float:
        automaton = self.automaton
        if self.reward_mode == "terminal":
            return float(self.accepted) if terminated else 0.0
        if self.reward_mode == "progress":
            return automaton.progress(self._u) if terminated else 0.0
        # smirl_legacy: SMIRL's dense reward; the bonus is paid only for transitions toward acceptance.
        reward = 0.0 if self.accepted else float(-np.square(action).sum() - 0.1)
        d_end = automaton.distance_to_accept(self._u)
        if self.legacy_training_bonus and d_start is not None and d_end is not None and d_end < d_start:
            reward += 10.0
        return reward

    # ------------------------------------------------------------------ observation and info
    def _get_obs(self) -> np.ndarray:
        theta = self.data.qpos.flatten()[:2]
        parts = [
            np.cos(theta),
            np.sin(theta),
            self.data.qvel.flatten()[:2],
            self.fingertip,
            self._balls.flatten(),
        ]
        if self.observe_relative:
            parts.append((self._balls - self.fingertip).flatten())
        if self.observe_time:
            parts.append(np.array([self._t / self.horizon]))
        if self.observe_signal:
            parts.append(np.array([1.0 if self._last_signal else 0.0]))
        return np.concatenate(parts).astype(np.float64)

    def _info(self, labels: tuple[str, ...], events: tuple[str, ...]) -> dict[str, Any]:
        return {
            "t": self._t,
            "labels": labels,
            "events": events,
            "signal": self._last_signal,
            "signal_fired": self._signal_fired_at > 0,
            "signal_step": self._signal_fired_at,
            "automaton_state": self._u,
            "accepted": self.accepted,
            "rejected": self.rejected,
            "is_success": self.accepted,
            "progress": self.automaton.progress(self._u),
        }
