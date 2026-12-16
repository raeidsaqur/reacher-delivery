"""Scalar bias filtering on a known movement trace, using left-endpoint Euler steps."""

from dataclasses import dataclass

import numpy as np

__all__ = ["Sensor", "motion_input", "posterior", "simulate"]


@dataclass(frozen=True)
class Sensor:
    """History length in sample intervals and scales for the scalar bias model."""

    memory_steps: int = 15
    coupling: float = 1.0
    noise: float = 0.2
    decay: float = 1.0
    base_volatility: float = 0.1
    residual_scale: float = 0.1

    def __post_init__(self):
        if not isinstance(self.memory_steps, (int, np.integer)) or self.memory_steps < 1:
            raise ValueError("memory_steps must be positive")
        scales = (self.noise, self.decay, self.base_volatility, self.residual_scale)
        if not all(np.isfinite(x) and x > 0 for x in scales):
            raise ValueError("sensor scales must be finite and positive")
        if not np.isfinite(self.coupling) or self.coupling < 0:
            raise ValueError("coupling must be finite and non-negative")

    def volatility(self, speed, residual):
        """Use samples strictly before the current time, with zero prehistory."""
        start = max(0, len(residual) - self.memory_steps)
        energy = np.tanh(residual[start:] / self.residual_scale) ** 2
        memory = speed[start:] @ energy / self.memory_steps
        return self.base_volatility + self.coupling * memory


def _vector(values, dt):
    values = np.asarray(values, dtype=float)
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError("dt must be positive and finite")
    if values.ndim != 1 or values.size == 0 or not np.isfinite(values).all():
        raise ValueError("expected a non-empty finite vector")
    return values


def simulate(speed, dt, sensor, rng):
    """Draw a standard normal initial bias and independent process and observation noise."""
    speed = _vector(speed, dt)
    bias = np.empty(len(speed))
    residual = np.zeros(len(speed))
    bias[0] = rng.normal()
    increments = rng.normal(size=(len(speed) - 1, 2)) * np.sqrt(dt)
    for n, (dw, dv) in enumerate(increments):
        sigma = sensor.volatility(speed[:n], residual[:n])
        bias[n + 1] = (1 - sensor.decay * dt) * bias[n] + sigma * dw
        residual[n + 1] = residual[n] + dt * bias[n] + sensor.noise * dv
    return bias, residual


def posterior(speed, residual, dt, sensor):
    """Return mean and variance given observations through each sample, including t=0."""
    speed = _vector(speed, dt)
    residual = _vector(residual, dt)
    if len(speed) != len(residual):
        raise ValueError("speed and residual must share the same time grid")
    moments = np.empty((len(speed), 2))
    moments[0] = 0.0, 1.0
    decay = 1 - sensor.decay * dt
    for n, dy in enumerate(np.diff(residual)):
        mean, variance = moments[n]
        sigma = sensor.volatility(speed[:n], residual[:n])
        # The increment measures X_n, so condition first, then propagate to X_{n+1}.
        gain = variance / (dt * variance + sensor.noise**2)
        moments[n + 1, 0] = decay * (mean + gain * (dy - dt * mean))
        moments[n + 1, 1] = decay**2 * (1 - dt * gain) * variance + dt * sigma**2
    return moments


def motion_input(observations, dt):
    """Causally smooth fingertip speed over 100 ms and bound it using a 1 m/s scale."""
    observations = np.asarray(observations, dtype=float)
    if observations.ndim != 2 or len(observations) == 0 or observations.shape[1] < 8:
        raise ValueError("expected a trajectory of ReacherDelivery observations including reset")
    fingertip = observations[:, 6:8]
    if not np.isfinite(fingertip).all() or not np.isfinite(dt) or dt <= 0:
        raise ValueError("fingertip coordinates must be finite and dt positive and finite")
    raw = np.linalg.norm(np.diff(fingertip, axis=0), axis=1) / dt
    smoothed = np.zeros(len(fingertip))
    weight = 1 - np.exp(-dt / 0.1)
    for i, speed in enumerate(raw):
        smoothed[i + 1] = smoothed[i] + weight * (speed - smoothed[i])
    return np.tanh(smoothed)
