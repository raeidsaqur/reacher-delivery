import numpy as np
import pytest

from reacher_delivery.filtering import Sensor, motion_input, posterior, simulate


def test_posterior_matches_joint_gaussian_conditioning():
    # With coupling disabled, express every state in terms of X_0 and independent
    # standard normal shocks, then condition on all increments in a single solve.
    cfg = Sensor(coupling=0)
    dt = 0.02
    y = np.array([0, 0.01, 0.02, -0.02, 0.03])
    n = len(y) - 1
    loadings = np.eye(n + 1)
    loadings[1:] *= np.sqrt(dt) * cfg.base_volatility
    for i in range(n):
        loadings[i + 1] += (1 - cfg.decay * dt) * loadings[i]
    cov = loadings @ loadings.T
    obs_cov = dt**2 * cov[:-1, :-1] + dt * cfg.noise**2 * np.eye(n)
    cross = dt * cov[-1, :-1]
    weights = np.linalg.solve(obs_cov, cross)
    expected = [weights @ np.diff(y), cov[-1, -1] - weights @ cross]
    np.testing.assert_allclose(posterior(np.ones_like(y), y, dt, cfg)[-1], expected)


def test_memory_is_causal_and_expires():
    cfg = Sensor(memory_steps=2)
    speed = np.ones(5)
    y = np.array([0, 0.3, 0, 0, 0])
    assert cfg.volatility(speed[:2], y[:2]) > cfg.base_volatility
    assert cfg.volatility(speed[:4], y[:4]) == cfg.base_volatility
    moments = posterior(speed, y, 0.02, cfg)
    np.testing.assert_array_equal(moments[:3], posterior(speed[:3], y[:3], 0.02, cfg))
    assert moments[3, 1] > posterior(np.zeros_like(speed), y, 0.02, cfg)[3, 1]


def test_noise_stream_is_repeatable():
    def sample():
        return simulate(np.ones(61), 0.02, Sensor(), np.random.default_rng(1))

    np.testing.assert_array_equal(sample(), sample())


@pytest.mark.parametrize("bad", [0, -1, 1.5])
def test_bad_memory(bad):
    with pytest.raises(ValueError):
        Sensor(memory_steps=bad)


def test_motion_ignores_pulse_and_future():
    obs = np.zeros((10, 41))
    obs[:, 6] = np.arange(10) / 100
    original = motion_input(obs, 0.02)
    obs[1, -1] = 1.0
    obs[6:, 7] = 0.1
    np.testing.assert_array_equal(motion_input(obs, 0.02)[:6], original[:6])
    assert original[0] == 0 and 0 < original[-1] <= 1


def test_bad_grid():
    with pytest.raises(ValueError):
        posterior([0, 1], [0], 0.02, Sensor())
    with pytest.raises(ValueError):
        simulate([0, 1], 0, Sensor(), np.random.default_rng(0))
