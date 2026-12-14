"""The motor-difficulty keyword arguments added for the v2 IDs: action_repeat and ball_size (with the existing
touch_threshold, min_separation, layout_radius, start_clearance and horizon)."""

import gymnasium as gym
import numpy as np
import pytest

import reacher_delivery  # noqa: F401
from reacher_delivery import ReacherDeliveryEnv

pytestmark = pytest.mark.filterwarnings("ignore::UserWarning")

SEQ2 = "ReacherDelivery/Sequence2-v1"


def _trace(env, seed, actions):
    obs, _ = env.reset(seed=seed)
    out = [obs]
    for a in actions:
        obs, r, term, trunc, info = env.step(a)
        out.append(np.concatenate([obs, [r, term, info["automaton_state"]]]))
        if term:
            break
    return np.stack([np.resize(o, out[-1].shape) for o in out])


def test_defaults_are_v1():
    env = ReacherDeliveryEnv(task="sequence2")
    assert env.action_repeat == 1 and env.frame_skip == 2
    assert env.ball_size == env.touch_threshold == 0.02
    assert all(env.model.geom_size[env.model.geom(n).id, 0] == 0.02 for n in ("red", "green", "blue", "yellow"))


def test_explicit_defaults_give_the_same_episode():
    actions = np.random.default_rng(0).uniform(-1, 1, size=(60, 2))
    a = _trace(gym.make(SEQ2), 3, actions)
    b = _trace(gym.make(SEQ2, action_repeat=1, ball_size=0.02), 3, actions)
    assert np.array_equal(a, b)


@pytest.mark.parametrize("k", [2, 4])
def test_action_repeat_holds_the_action_for_k_steps_of_physics(k):
    rng = np.random.default_rng(1)
    actions = rng.uniform(-1, 1, size=(10, 2))
    rep = gym.make(SEQ2, action_repeat=k, horizon=10)
    one = gym.make(SEQ2, horizon=10 * k)
    rep.reset(seed=5)
    one.reset(seed=5)
    assert rep.unwrapped.frame_skip == 2 * k
    assert np.isclose(rep.unwrapped.dt, k * one.unwrapped.dt)
    for a in actions:
        obs_r, *_, info_r = rep.step(a)
        for _ in range(k):
            obs_o, *_, info_o = one.step(a)
        assert np.array_equal(obs_r, obs_o)
        assert info_r["automaton_state"] == info_o["automaton_state"]


def test_horizon_and_signal_window_count_agent_steps():
    env = gym.make("ReacherDelivery/Switch-v1", action_repeat=4, horizon=30, p_signal=1.0)
    env.reset(seed=0)
    steps = 0
    fired = None
    while True:
        _, r, term, trunc, info = env.step(np.zeros(2))
        steps += 1
        if info["signal"]:
            fired = info["t"]
        if term:
            break
    assert steps == 30 and 1 <= fired <= 6


def test_ball_size_is_drawn_and_changes_nothing_else():
    actions = np.random.default_rng(2).uniform(-1, 1, size=(60, 2))
    big = gym.make(SEQ2, ball_size=0.05)
    u = big.unwrapped
    assert all(u.model.geom_size[u.model.geom(n).id, 0] == 0.05 for n in ("red", "distractor0"))
    assert np.array_equal(_trace(gym.make(SEQ2), 4, actions), _trace(big, 4, actions))


def test_ball_size_follows_a_larger_touch_radius():
    u = gym.make(SEQ2, touch_threshold=0.03, min_separation=0.08).unwrapped
    assert u.ball_size == 0.03
    assert u.model.geom_size[u.model.geom("yellow").id, 0] == 0.03


def test_larger_touch_radius_touches_from_further_away():
    u = gym.make(SEQ2, touch_threshold=0.04, min_separation=0.10, start_clearance=0.07).unwrapped
    u.reset(seed=0)
    centre = u.ball_positions["r"]
    assert u._touching(centre + np.array([0.035, 0.0])) == ["r"]
    small = gym.make(SEQ2).unwrapped
    small.reset(seed=0)
    assert small._touching(small.ball_positions["r"] + np.array([0.035, 0.0])) == []


@pytest.mark.parametrize("seed", range(20))
def test_placement_constraints_hold_with_scaled_radius(seed):
    u = gym.make(
        SEQ2, touch_threshold=0.03, min_separation=0.08, start_clearance=0.06, layout_radius=(0.06, 0.19)
    ).unwrapped
    u.reset(seed=seed)
    balls = np.array(list(u.ball_positions.values()))
    r = np.linalg.norm(balls, axis=1)
    assert np.all((r >= 0.06) & (r <= 0.19))
    d = np.linalg.norm(balls[:, None] - balls[None], axis=-1)
    assert d[np.triu_indices(len(balls), 1)].min() >= 0.08
    assert np.linalg.norm(balls - u.fingertip, axis=1).min() >= 0.06


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(action_repeat=0),
        dict(action_repeat=1.5),
        dict(ball_size=0.0),
        dict(touch_threshold=0.0),
        dict(frame_skip=0),
    ],
)
def test_bad_motor_arguments(kwargs):
    with pytest.raises(ValueError):
        ReacherDeliveryEnv(**kwargs)


def test_observe_relative_appends_fingertip_to_ball_vectors():
    plain = gym.make(SEQ2)
    rel = gym.make(SEQ2, observe_relative=True)
    assert rel.observation_space.shape == (plain.observation_space.shape[0] + 16,)
    a, _ = plain.reset(seed=6)
    b, _ = rel.reset(seed=6)
    u = rel.unwrapped
    assert np.array_equal(b[:24], a)
    assert np.allclose(b[24:].reshape(8, 2), u._balls - u.fingertip)
    obs, *_ = rel.step(np.array([0.5, -0.5]))
    assert np.allclose(obs[24:].reshape(8, 2), u._balls - u.fingertip)


def test_observe_relative_keeps_the_signal_channel_last():
    env = gym.make("ReacherDelivery/Switch-v1", observe_relative=True, p_signal=1.0, signal_window=(1, 1))
    env.reset(seed=0)
    obs, *_, info = env.step(np.zeros(2))
    assert obs.shape == (41,) and obs[-1] == 1.0 and info["signal"]


def test_observe_relative_does_not_change_the_dynamics():
    actions = np.random.default_rng(9).uniform(-1, 1, size=(60, 2))
    a = _trace(gym.make(SEQ2), 2, actions)
    b = _trace(gym.make(SEQ2, observe_relative=True), 2, actions)
    assert np.array_equal(a[1:, :24], b[1:, :24]) and np.array_equal(a[1:, -3:], b[1:, -3:])
