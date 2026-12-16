# Stochastic filtering on arm replays

A recorded arm trajectory can drive a second task. Estimate a sensor bias from noisy measurements of a known motion. The bias evolves faster when the fingertip has moved quickly and recent residuals have been large. This offline task leaves the episode dynamics, reward, observation space and random stream unchanged.

## Example

Collect the reset observation and every subsequent observation, in chronological order.

```python
import gymnasium as gym
import numpy as np
import reacher_delivery
from reacher_delivery.filtering import Sensor, motion_input, posterior, simulate
from reacher_delivery.oracle import OrderController

with gym.make("ReacherDelivery/Switch-v2") as env:
    controller = OrderController("rbg")
    trace = [env.reset(seed=12)[0]]
    dt = env.unwrapped.dt
    for _ in range(env.unwrapped.horizon):
        trace.append(env.step(controller(env.unwrapped))[0])

speed = motion_input(trace, dt)
sensor = Sensor(memory_steps=15, coupling=1.0, noise=0.2)
bias, residual = simulate(speed, dt, sensor, np.random.default_rng(52))
inputs = np.column_stack((dt * np.arange(len(trace)), speed, residual))
targets = posterior(speed, residual, dt, sensor)
assert inputs.shape == (61, 3) and targets.shape == (61, 2)
```

Use only the prefix of `inputs` available at prediction time. The latent `bias` is useful for checking credible intervals. The two target columns are the conditional mean and variance. Keep all replays from one layout in the same dataset split.

## Model

The input speed is an exponential moving average of fingertip speed with a 100 ms time constant. A hyperbolic tangent bounds this feature using a scale of 1 m/s. It depends only on the fingertip coordinates. At sample n the memory value averages speed times the squared hyperbolic tangent of the scaled accumulated residual over the preceding `memory_steps` samples. Missing terms at the beginning of an episode count as zero.

The bias starts with a standard normal distribution and the accumulated residual starts at zero. For a fixed movement trace, use independent standard normal draws z and e at each interval of length dt.

```text
volatility = base_volatility + coupling * memory
bias_next = (1 - decay * dt) * bias + volatility * sqrt(dt) * z
residual_next = residual + dt * bias + noise * sqrt(dt) * e
```

The observation increment measures the current bias. The reference recursion conditions the current Gaussian law on that increment before propagating it to the next time point. It is exact for this discrete model. Setting `coupling=0` removes dependence on motion and past residuals. The default sensor scales are illustrative simulation parameters.
