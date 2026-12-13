"""Shared ReacherDelivery plumbing for the vendored CleanRL learners: environment construction, rewards, evaluation and
the run record.

Rewards (``--reward``):

* ``sparse``: the environment's own terminal reward (1 at the last step if the automaton accepted, else 0).
* ``progress``: a privileged reference. It pays +1 at every step in which the hidden
  automaton moves closer to acceptance (one unit per ball of the accepting sequence), and ``accept_bonus`` at the last
  step if the episode is accepted.

* ``shaped``: a privileged reference using progress plus potential-based shaping
  ``F_t = gamma * Phi(s_{t+1}) - Phi(s_t)`` with ``Phi = -distance(fingertip, next required ball)``, where the next
  required ball is read from the hidden automaton (``reacher_delivery.oracle.next_target``); ``Phi = 0`` once the
  automaton has accepted and at the end of the episode, and ``Phi = -1`` (below any reachable ``-distance``) once it
  has rejected. This discourages wrong touches.
* ``dense_red`` (diagnostic only): minus the fingertip-to-red-ball distance at every step, a Reacher-style shaped reward.

``--observe-automaton`` appends the one-hot automaton state (:class:`reacher_delivery.AutomatonStateObservation`), which
provides privileged information.
"""

from __future__ import annotations

import json
import os
import platform
import time
from dataclasses import asdict

import gymnasium as gym
import numpy as np

import reacher_delivery
from reacher_delivery import AutomatonStateObservation

EVAL_SEED_BASE = 10_000_000


class OracleProgressReward(gym.Wrapper):
    """Replace the reward by +1 per automaton advance toward acceptance, plus ``accept_bonus`` at an accepted end."""

    def __init__(self, env: gym.Env, accept_bonus: float = 1.0):
        super().__init__(env)
        self.accept_bonus = float(accept_bonus)
        self._d = None

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        u = self.env.unwrapped
        self._d = u.automaton.distance_to_accept(u.automaton_state)
        return obs, info

    def step(self, action):
        obs, _, terminated, truncated, info = self.env.step(action)
        u = self.env.unwrapped
        d = u.automaton.distance_to_accept(u.automaton_state)
        reward = 0.0
        if d is not None and self._d is not None and d < self._d:
            reward += float(self._d - d)
        self._d = d
        if (terminated or truncated) and u.accepted:
            reward += self.accept_bonus
        return obs, reward, terminated, truncated, info


class OracleShapedProgressReward(OracleProgressReward):
    """Oracle progress reward plus potential-based shaping toward the next required ball (see the module docstring)."""

    def __init__(self, env: gym.Env, gamma: float = 0.99, accept_bonus: float = 1.0):
        super().__init__(env, accept_bonus)
        self.gamma = float(gamma)
        self.reject_potential = -1.0

    def _phi(self) -> float:
        from reacher_delivery.oracle import next_target

        u = self.env.unwrapped
        d = u.automaton.distance_to_accept(u.automaton_state)
        if d is None:  # rejected (absorbing): below any reachable -distance, so a wrong touch is never paid
            return self.reject_potential
        target = next_target(u)
        if target is None:
            return 0.0
        return -float(np.linalg.norm(u.fingertip - u.ball_positions[target]))

    def reset(self, **kwargs):
        out = super().reset(**kwargs)
        self._p = self._phi()
        return out

    def step(self, action):
        obs, reward, terminated, truncated, info = super().step(action)
        p = 0.0 if (terminated or truncated) else self._phi()
        reward += self.gamma * p - self._p
        self._p = p
        return obs, reward, terminated, truncated, info


class DenseRedDistance(gym.Wrapper):
    """Diagnostic reward: minus the fingertip-to-red-ball distance at every step."""

    def step(self, action):
        obs, _, terminated, truncated, info = self.env.step(action)
        u = self.env.unwrapped
        return obs, -float(np.linalg.norm(u.fingertip - u.ball_positions["r"])), terminated, truncated, info


class EpisodeDiagnostics(gym.Wrapper):
    """Adds the learner's episode return and the minimum and final fingertip-to-red distances to the last info."""

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._ret, self._min = 0.0, np.inf
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        u = self.env.unwrapped
        d = float(np.linalg.norm(u.fingertip - u.ball_positions["r"]))
        self._ret += float(reward)
        self._min = min(self._min, d)
        if terminated or truncated:
            info = dict(info, diag_return=self._ret, diag_min_red=self._min, diag_final_red=d)
        return obs, reward, terminated, truncated, info


def env_id(task: str, version: str) -> str:
    return f"ReacherDelivery/{task}-{version}"


def make_env(
    task: str, version: str, reward: str, observe_automaton: bool, env_kwargs: dict | None = None, gamma: float = 0.99
):
    def thunk():
        env = gym.make(env_id(task, version), **(env_kwargs or {}))
        if reward == "progress":
            env = OracleProgressReward(env)
        elif reward == "shaped":
            env = OracleShapedProgressReward(env, gamma=gamma)
        elif reward == "dense_red":
            env = DenseRedDistance(env)
        elif reward != "sparse":
            raise ValueError(f"unknown reward {reward!r}")
        if observe_automaton:
            env = AutomatonStateObservation(env)
        return EpisodeDiagnostics(env)

    return thunk


def make_vector_env(args, num_envs: int, same_step: bool = True):
    kwargs = json.loads(args.env_kwargs) if args.env_kwargs else {}
    mode = gym.vector.AutoresetMode.SAME_STEP if same_step else gym.vector.AutoresetMode.NEXT_STEP
    return gym.vector.SyncVectorEnv(
        [
            make_env(args.task, args.version, args.reward, args.observe_automaton, kwargs, getattr(args, "gamma", 0.99))
            for _ in range(num_envs)
        ],
        autoreset_mode=mode,
    )


class NormalizedVectorEnv:
    """CleanRL's ClipAction, NormalizeObservation, observation clip, NormalizeReward and reward clip for a vector env,
    with one set of statistics shared by all its environments.

    Gymnasium 1.x's vector normalisation wrappers require next-step autoreset, so the same computations as Gymnasium's
    single-environment ``NormalizeObservation`` and ``NormalizeReward`` are done here: observations (after every step
    and reset) update a running mean and variance and are standardised and clipped to [-10, 10]; each environment's
    discounted return ``R <- gamma * (1 - terminated) * R + r`` updates a running variance, and rewards are divided by
    its square root and clipped to [-10, 10].
    """

    def __init__(self, envs, gamma: float, epsilon: float = 1e-8):
        from gymnasium.wrappers.utils import RunningMeanStd

        self.envs = envs
        self.single_observation_space = envs.single_observation_space
        self.single_action_space = envs.single_action_space
        self.num_envs = envs.num_envs
        self.gamma = gamma
        self.epsilon = epsilon
        self.obs_rms = RunningMeanStd(shape=envs.single_observation_space.shape)
        self.return_rms = RunningMeanStd(shape=())
        self.discounted_reward = np.zeros(envs.num_envs)

    def _obs(self, obs):
        self.obs_rms.update(obs)
        return np.clip((obs - self.obs_rms.mean) / np.sqrt(self.obs_rms.var + self.epsilon), -10, 10)

    def reset(self, seed=None):
        obs, info = self.envs.reset(seed=seed)
        self.discounted_reward[:] = 0.0
        return self._obs(obs), info

    def step(self, action):
        low, high = self.single_action_space.low, self.single_action_space.high
        obs, reward, terminated, truncated, info = self.envs.step(np.clip(action, low, high))
        self.discounted_reward = self.discounted_reward * self.gamma * (1 - terminated) + reward
        self.return_rms.update(self.discounted_reward)
        reward = np.clip(reward / np.sqrt(self.return_rms.var + self.epsilon), -10, 10)
        return self._obs(obs), reward, terminated, truncated, info

    def close(self):
        self.envs.close()


class AcceptTally:
    """Counts finished training episodes and accepted ones, read from the true terminal info of the base env."""

    def __init__(self):
        self.episodes = 0
        self.accepted = 0
        self.accept_steps: list[int] = []
        self.windows: list[tuple[int, int, int]] = []  # (global_step, episodes, accepted) per iteration
        self.episode_diag: list[tuple[float, float, float, bool]] = []  # (return, min, final red distance, accepted)

    def update(self, infos: dict, global_step: int) -> None:
        if "final_info" not in infos:
            return
        mask = infos["_final_info"]
        fi = infos["final_info"]
        acc = fi["accepted"]
        for i in np.flatnonzero(mask):
            if "diag_return" in fi:
                self.episode_diag.append(
                    (
                        float(fi["diag_return"][i]),
                        float(fi["diag_min_red"][i]),
                        float(fi["diag_final_red"][i]),
                        bool(acc[i]),
                    )
                )
            self.episodes += 1
            if bool(acc[i]):
                self.accepted += 1
                self.accept_steps.append(int(global_step))

    def mark(self, global_step: int) -> None:
        self.windows.append((int(global_step), self.episodes, self.accepted))


def maybe_checkpoint(args, agent, obs_rms, global_step: int, saved: set) -> None:
    """Save the agent and the observation statistics once ``global_step`` reaches each fraction of the budget in
    ``args.checkpoint_fracs`` (comma separated, e.g. ``0.1,0.5,1``), to ``<out stem>.ckpt<frac>.pt``. Saving reads the
    state only, so training is unchanged."""
    import torch

    fracs = [f for f in str(getattr(args, "checkpoint_fracs", "") or "").split(",") if f]
    for f in fracs:
        last = getattr(args, "num_iterations", 0) * getattr(args, "batch_size", 0) or args.total_timesteps
        if f not in saved and global_step >= min(float(f) * args.total_timesteps, last):
            path = os.path.splitext(args.out)[0] + f".ckpt{f}.pt"
            torch.save(
                dict(
                    agent=agent.state_dict(),
                    obs_mean=np.asarray(obs_rms.mean),
                    obs_var=np.asarray(obs_rms.var),
                    global_step=int(global_step),
                    args=asdict(args),
                ),
                path,
            )
            saved.add(f)


def normalise(obs: np.ndarray, rms, epsilon: float = 1e-8) -> np.ndarray:
    return np.clip((obs - rms.mean) / np.sqrt(rms.var + epsilon), -10, 10)


def evaluate(args, act_fn, obs_rms, n_episodes: int, batch: int = 50, reset_state=None) -> dict:
    """Deterministic evaluation on held-out seeds ``EVAL_SEED_BASE + i`` with frozen observation statistics
    (``obs_rms=None``: raw observations).

    ``act_fn(obs, state, done) -> (action, state)``; ``reset_state(n)`` returns the initial recurrent state (or None).
    Every episode runs to the horizon (the environments never end early by default), so a batch of environments ends
    together.
    """
    accepted, progress = [], []
    for start in range(0, n_episodes, batch):
        n = min(batch, n_episodes - start)
        envs = make_vector_env(args, n)
        obs, _ = envs.reset(seed=[EVAL_SEED_BASE + start + i for i in range(n)])
        state = reset_state(n) if reset_state is not None else None
        done = np.zeros(n, dtype=bool)
        finished = np.zeros(n, dtype=bool)
        acc = np.zeros(n, dtype=bool)
        prog = np.zeros(n)
        while not finished.all():
            action, state = act_fn(obs if obs_rms is None else normalise(obs, obs_rms), state, done)
            obs, _, term, trunc, infos = envs.step(np.clip(action, -1.0, 1.0))
            done = np.logical_or(term, trunc)
            if "final_info" in infos:
                for i in np.flatnonzero(infos["_final_info"]):
                    if not finished[i]:
                        finished[i] = True
                        acc[i] = bool(infos["final_info"]["accepted"][i])
                        prog[i] = float(infos["final_info"]["progress"][i])
        envs.close()
        accepted += acc.tolist()
        progress += prog.tolist()
    return dict(n=len(accepted), acceptance=float(np.mean(accepted)), mean_progress=float(np.mean(progress)))


def run_record(args, tally: AcceptTally, evals: list, final_eval: dict, start_time: float, global_step: int) -> dict:
    half = args.total_timesteps // 2
    tail_start = int(args.total_timesteps * 0.9)
    tail = [w for w in tally.windows if w[0] >= tail_start]
    before_tail = [w for w in tally.windows if w[0] < tail_start]
    tail_eps = tally.episodes - (before_tail[-1][1] if before_tail else 0)
    tail_acc = tally.accepted - (before_tail[-1][2] if before_tail else 0)
    return dict(
        args=asdict(args),
        package_version=reacher_delivery.__version__,
        package_tree=os.environ.get("RD_TREE", ""),
        machine=platform.machine(),
        global_step=int(global_step),
        wall_seconds=time.time() - start_time,
        sps=global_step / max(1e-9, time.time() - start_time),
        train_episodes=tally.episodes,
        train_accepted=tally.accepted,
        train_accepted_first_half=sum(1 for s in tally.accept_steps if s <= half),
        train_first_accept_step=tally.accept_steps[0] if tally.accept_steps else None,
        train_tail_acceptance=(tail_acc / tail_eps) if tail and tail_eps else None,
        windows=tally.windows,
        train_deciles=deciles(tally.episode_diag),
        evals=evals,
        final_eval=final_eval,
        final_acceptance=final_eval["acceptance"],
    )


def deciles(episode_diag) -> dict:
    """Per tenth of the training episodes: mean return, mean min and final red distance, acceptance."""
    n = len(episode_diag)
    out = {"return": [], "min_red": [], "final_red": [], "acceptance": []}
    if n < 10:
        return out
    a = np.asarray(episode_diag, dtype=float)
    for k in range(10):
        part = a[n * k // 10 : n * (k + 1) // 10]
        for j, key in enumerate(out):
            out[key].append(round(float(part[:, j].mean()), 4))
    return out


def write_record(path: str, record: dict) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(record, f, indent=1)
    os.replace(tmp, path)
