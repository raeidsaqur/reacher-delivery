"""Wrappers for ReacherDelivery."""

from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium.spaces import Box

__all__ = ["AutomatonStateObservation"]


class AutomatonStateObservation(gym.ObservationWrapper):
    """Append a one-hot encoding of the hidden automaton state to the observation.

    The reward is Markov in the product of the observation and the automaton state, so this wrapper makes the task
    Markov. It is the input of an oracle arm that knows the task automaton; it must not be used for methods that are
    meant to infer the task structure from the history.
    """

    def __init__(self, env: gym.Env):
        super().__init__(env)
        self._n = len(env.unwrapped.automaton.states)
        base = env.observation_space
        assert isinstance(base, Box) and len(base.shape) == 1
        low = np.concatenate([base.low, np.zeros(self._n)])
        high = np.concatenate([base.high, np.ones(self._n)])
        self.observation_space = Box(low=low, high=high, dtype=np.float64)

    def observation(self, observation):
        one_hot = np.zeros(self._n)
        one_hot[self.env.unwrapped.automaton_state] = 1.0
        return np.concatenate([observation, one_hot]).astype(np.float64)
