"""ReacherDelivery: a non-Markovian-reward MuJoCo benchmark for credit assignment over histories.

Importing the package registers the environments with Gymnasium::

    import gymnasium as gym
    env = gym.make("reacher_delivery:ReacherDelivery/Sequence4-v1")

Three families of IDs are registered for the tasks Sequence1-4 and Switch:

* ``ReacherDelivery/<Task>-v1``: the version 1.0 environments, unchanged.
* ``ReacherDelivery/<Task>-Fixed-v2``: the four task balls at the SMIRL positions (``fixed_layout``) and the
  fingertip-to-ball vectors in the observation (``V2_KWARGS``); the setting of the SMIRL environment.
* ``ReacherDelivery/<Task>-v2``: the fingertip-to-ball vectors with a random layout per episode, as in v1.
"""

from importlib.metadata import version

from gymnasium.envs.registration import register, registry

from .automata import TaskAutomaton, make_task, sequence_task, switch_task, task_names
from .env import SMIRL_LAYOUT, ReacherDeliveryEnv
from .wrappers import AutomatonStateObservation

__version__ = version("reacher-delivery")

__all__ = [
    "AutomatonStateObservation",
    "ENV_IDS",
    "ENV_IDS_FIXED_V2",
    "ENV_IDS_V1",
    "ENV_IDS_V2",
    "ReacherDeliveryEnv",
    "SMIRL_LAYOUT",
    "TaskAutomaton",
    "make_task",
    "sequence_task",
    "switch_task",
    "task_names",
    "V2_KWARGS",
]

_TASKS = {
    "Sequence1": "sequence1",
    "Sequence2": "sequence2",
    "Sequence3": "sequence3",
    "Sequence4": "sequence4",
    "Switch": "switch",
}

V2_KWARGS = {"observe_relative": True}

ENV_IDS_V1 = tuple(f"ReacherDelivery/{name}-v1" for name in _TASKS)
ENV_IDS_FIXED_V2 = tuple(f"ReacherDelivery/{name}-Fixed-v2" for name in _TASKS)
ENV_IDS_V2 = tuple(f"ReacherDelivery/{name}-v2" for name in _TASKS)
ENV_IDS = ENV_IDS_V1 + ENV_IDS_FIXED_V2 + ENV_IDS_V2

_FAMILIES = (
    ("-v1", {}),
    ("-Fixed-v2", {**V2_KWARGS, "fixed_layout": True}),
    ("-v2", dict(V2_KWARGS)),
)
for _suffix, _extra in _FAMILIES:
    for _name, _task in _TASKS.items():
        _id = f"ReacherDelivery/{_name}{_suffix}"
        if _id not in registry:
            # No max_episode_steps: the environment ends the episode itself at `horizon`, where the reward is paid.
            register(id=_id, entry_point="reacher_delivery.env:ReacherDeliveryEnv", kwargs={"task": _task, **_extra})
