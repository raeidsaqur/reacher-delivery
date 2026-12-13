# Getting started

`pip install reacher-delivery`

or, from a checkout, `uv pip install -e ".[test]"`. Python 3.10 or later. Runtime dependencies: `gymnasium[mujoco]`,
`mujoco` and `numpy` only.

## Quick start

```python
import gymnasium as gym

env = gym.make("reacher_delivery:ReacherDelivery/Sequence4-v1")
obs, info = env.reset(seed=0)
terminated = truncated = False
while not (terminated or truncated):
    obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
print(reward, info["accepted"], info["automaton_state"])
```

Keyword arguments to `gym.make` set the options below, for example
`gym.make("ReacherDelivery/Switch-v1", observe_signal=False)`.
