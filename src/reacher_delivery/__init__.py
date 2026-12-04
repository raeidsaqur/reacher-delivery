"""ReacherDelivery: a non-Markovian-reward MuJoCo benchmark for credit assignment over histories.

Importing the package registers the environments with Gymnasium::

    import gymnasium as gym
    env = gym.make("reacher_delivery:ReacherDelivery/Sequence4-v1")
"""

from gymnasium.envs.registration import register, registry

from .automata import TaskAutomaton, make_task, sequence_task, switch_task, task_names
from .env import SMIRL_LAYOUT, ReacherDeliveryEnv
from .wrappers import AutomatonStateObservation

__version__ = "1.0.0"

__all__ = [
    "AutomatonStateObservation",
    "ENV_IDS",
    "ReacherDeliveryEnv",
    "SMIRL_LAYOUT",
    "TaskAutomaton",
    "make_task",
    "sequence_task",
    "switch_task",
    "task_names",
]

_TASKS = {
    "Sequence1": "sequence1",
    "Sequence2": "sequence2",
    "Sequence3": "sequence3",
    "Sequence4": "sequence4",
    "Switch": "switch",
}

ENV_IDS = tuple(f"ReacherDelivery/{name}-v1" for name in _TASKS)

for _name, _task in _TASKS.items():
    _id = f"ReacherDelivery/{_name}-v1"
    if _id not in registry:
        # No max_episode_steps: the environment ends the episode itself at `horizon`, where the reward is paid.
        register(id=_id, entry_point="reacher_delivery.env:ReacherDeliveryEnv", kwargs={"task": _task})
