import pickle

import gymnasium as gym
import numpy as np
import pytest
from gymnasium.envs.registration import registry
from gymnasium.utils.env_checker import check_env

import reacher_delivery
from reacher_delivery import SMIRL_LAYOUT, AutomatonStateObservation, ReacherDeliveryEnv
from reacher_delivery.env import _segment_point_distance
from reacher_delivery.oracle import (
    REVERSE_CYCLE,
    CycleController,
    OrderController,
    clock_staged_action,
    oracle_action,
    pd_action,
    reach_action,
    task_balls,
)

pytestmark = pytest.mark.filterwarnings("ignore::UserWarning")

SEQ4 = "ReacherDelivery/Sequence4-v1"
SWITCH = "ReacherDelivery/Switch-v1"
TASK_BALLS = ("r", "g", "b", "y")


def rollout(env, seed, policy, n=None):
    obs, info = env.reset(seed=seed)
    trace = [(obs.copy(), None, False, False, info)]
    u = env.unwrapped
    for _ in range(n or u.horizon):
        obs, r, term, trunc, info = env.step(policy(u))
        trace.append((obs.copy(), r, term, trunc, info))
        if term or trunc:
            break
    return trace


def random_policy(seed):
    rng = np.random.default_rng(seed)
    return lambda u: rng.uniform(-1, 1, size=2)


def onset_word(trace):
    """Task-ball onsets in the order they happened (one entry per step; steps with two onsets give a sorted pair)."""
    return [e for *_, info in trace[1:] for e in info["events"] if e in TASK_BALLS]


def joint_pd(q_goal):
    q_goal = np.asarray(q_goal, dtype=np.float64)
    return lambda u: np.clip(2.0 * (q_goal - u.data.qpos[:2]) - 0.15 * u.data.qvel[:2], -1.0, 1.0)


# ------------------------------------------------------------------------------------------ registration and defaults
def test_registered_ids():
    names = ("Sequence1", "Sequence2", "Sequence3", "Sequence4", "Switch")
    assert reacher_delivery.ENV_IDS_V1 == tuple(f"ReacherDelivery/{n}-v1" for n in names)
    assert reacher_delivery.ENV_IDS_V2 == tuple(f"ReacherDelivery/{n}-v2" for n in names)
    assert reacher_delivery.ENV_IDS_FIXED_V2 == tuple(f"ReacherDelivery/{n}-Fixed-v2" for n in names)
    assert reacher_delivery.ENV_IDS == (
        reacher_delivery.ENV_IDS_V1 + reacher_delivery.ENV_IDS_FIXED_V2 + reacher_delivery.ENV_IDS_V2
    )
    rd = sorted(k for k in registry if k.startswith("ReacherDelivery/"))
    assert rd == sorted(reacher_delivery.ENV_IDS)
    assert not any(k.endswith("-v0") for k in rd)
    from importlib.metadata import version

    assert reacher_delivery.__version__ == version("reacher-delivery")


def test_v1_registrations_are_unchanged():
    tasks = ("sequence1", "sequence2", "sequence3", "sequence4", "switch")
    for env_id, task in zip(reacher_delivery.ENV_IDS_V1, tasks):
        assert registry[env_id].kwargs == {"task": task}


def test_v2_registrations_are_v1_plus_the_motor_settings():
    tasks = ("sequence1", "sequence2", "sequence3", "sequence4", "switch")
    families = ((reacher_delivery.ENV_IDS_V2, False), (reacher_delivery.ENV_IDS_FIXED_V2, True))
    for ids, fixed in families:
        for env_id, task in zip(ids, tasks):
            extra = {"fixed_layout": True} if fixed else {}
            assert registry[env_id].kwargs == {"task": task, **reacher_delivery.V2_KWARGS, **extra}
            env = gym.make(env_id)
            u = env.unwrapped
            for key, value in {**reacher_delivery.V2_KWARGS, **extra}.items():
                assert getattr(u, key) == value
            assert u.fixed_layout == fixed and u.ball_size == u.touch_threshold
            assert (u.n_distractors, u.reward_mode, u.observe_time, u.touch_test) == (4, "terminal", False, "swept")
            assert (u.horizon, u.action_repeat, u.frame_skip, u.signal_window) == (60, 1, 2, (1, 6))
            v1 = gym.make(env_id.replace("-Fixed-v2", "-v1").replace("-v2", "-v1"))
            n_balls = len(u.ball_labels)
            assert env.observation_space.shape == (v1.observation_space.shape[0] + 2 * n_balls,)


def test_v2_settings_match_registration():
    assert reacher_delivery.V2_KWARGS == {"observe_relative": True}


def test_v2_ids_match_v1_with_the_v2_kwargs():
    """A -v2 (-Fixed-v2) episode is the v1 episode with the same constructor kwargs, step for step."""
    rng = np.random.default_rng(3)
    actions = rng.uniform(-1, 1, size=(60, 2))
    for env_id in reacher_delivery.ENV_IDS_V2 + reacher_delivery.ENV_IDS_FIXED_V2:
        v1_id = env_id.replace("-Fixed-v2", "-v1").replace("-v2", "-v1")
        extra = {"fixed_layout": True} if "Fixed" in env_id else {}
        a, b = gym.make(env_id), gym.make(v1_id, **reacher_delivery.V2_KWARGS, **extra)
        oa, _ = a.reset(seed=5)
        ob, _ = b.reset(seed=5)
        assert np.array_equal(oa, ob)
        for act in actions:
            ra, rb = a.step(act), b.step(act)
            assert np.array_equal(ra[0], rb[0]) and ra[1:4] == rb[1:4]


def test_fixed_v2_puts_the_task_balls_at_the_smirl_positions():
    for env_id in reacher_delivery.ENV_IDS_FIXED_V2:
        env = gym.make(env_id)
        for seed in range(3):
            env.reset(seed=seed)
            pos = env.unwrapped.ball_positions
            for p, xy in reacher_delivery.SMIRL_LAYOUT.items():
                assert np.allclose(pos[p], xy)


@pytest.mark.parametrize("env_id", reacher_delivery.ENV_IDS)
def test_check_env(env_id):
    env = gym.make(env_id)
    check_env(env.unwrapped, skip_render_check=True)
    assert env.spec.max_episode_steps is None


def test_headline_defaults():
    u = gym.make(SEQ4).unwrapped
    assert (u.horizon, u.n_distractors, u.observe_time, u.reward_mode) == (60, 4, False, "terminal")
    assert u.p_signal == 0.0 and not u.observe_signal and not u.terminate_on_accept
    assert u.signal_window == (1, 6) and u.touch_test == "swept" and u.touch_threshold == 0.02
    assert gym.make(SEQ4).observation_space.shape == (2 + 2 + 2 + 2 + 2 * 8,)
    s = gym.make(SWITCH).unwrapped
    assert s.p_signal == 0.5 and s.observe_signal
    assert gym.make(SWITCH).observation_space.shape == (25,)
    assert gym.make(SWITCH, observe_signal=False).observation_space.shape == (24,)


def test_registered_through_module_prefix():
    env = gym.make("reacher_delivery:ReacherDelivery/Sequence2-v1", n_distractors=2, observe_time=True)
    assert env.observation_space.shape == (2 + 2 + 2 + 2 + 2 * 6 + 1,)


# ------------------------------------------------------------------------------------------ layouts, determinism
def test_fixed_layout_is_smirl():
    env = gym.make(SEQ4, fixed_layout=True)
    env.reset(seed=3)
    balls = env.unwrapped.ball_positions
    for label, xy in SMIRL_LAYOUT.items():
        assert np.allclose(balls[label], xy)
    u = env.unwrapped
    for colour, label in [("red", "r"), ("green", "g"), ("blue", "b"), ("yellow", "y")]:
        assert np.allclose(u.data.body(colour).xpos[:2], balls[label])


@pytest.mark.parametrize("seed", range(40))
def test_layout_constraints(seed):
    env = gym.make(SEQ4)
    env.reset(seed=seed)
    u = env.unwrapped
    balls = np.stack(list(u.ball_positions.values()))
    assert len(balls) == 8
    radii = np.linalg.norm(balls, axis=1)
    assert np.all(radii >= u.layout_radius[0] - 1e-12) and np.all(radii <= u.layout_radius[1] + 1e-12)
    gaps = [np.linalg.norm(a - b) for i, a in enumerate(balls) for b in balls[i + 1 :]]
    assert min(gaps) >= u.min_separation
    assert np.all(np.linalg.norm(balls - u.fingertip, axis=1) >= u.start_clearance)


def test_same_seed_same_episode():
    a = rollout(gym.make(SWITCH), 7, random_policy(1))
    b = rollout(gym.make(SWITCH), 7, random_policy(1))
    assert len(a) == len(b)
    for (oa, ra, ta, ua, ia), (ob, rb, tb, ub, ib) in zip(a, b):
        assert np.array_equal(oa, ob) and ra == rb and ta == tb and ua == ub and ia == ib


def test_reset_does_not_carry_over_state():
    env = gym.make(SWITCH, p_signal=1.0)
    rollout(env, 11, random_policy(2))
    rollout(env, 12, oracle_action)
    reused = rollout(env, 5, random_policy(3))
    fresh = rollout(gym.make(SWITCH, p_signal=1.0), 5, random_policy(3))
    for (oa, ra, _, _, ia), (ob, rb, _, _, ib) in zip(reused, fresh):
        assert np.array_equal(oa, ob) and ra == rb and ia == ib


# ------------------------------------------------------------------------------------------ reward and episode end
@pytest.mark.parametrize("env_id", reacher_delivery.ENV_IDS)
def test_terminal_reward_only_at_the_end_and_no_early_termination(env_id):
    for seed in range(2):
        for policy in (random_policy(seed), oracle_action, CycleController()):
            env = gym.make(env_id)
            trace = rollout(env, seed, policy)
            steps = trace[1:]
            assert len(steps) == env.unwrapped.horizon
            assert all(r == 0.0 and not term and not trunc for _, r, term, trunc, _ in steps[:-1])
            _, r_final, term, trunc, info = steps[-1]
            assert term and not trunc
            assert r_final == float(info["accepted"])


def test_rejected_episode_runs_to_the_horizon():
    trace = rollout(gym.make(SEQ4), 0, CycleController())
    first_reject = next(i for i, (*_, info) in enumerate(trace) if info["rejected"])
    assert first_reject < 30 and len(trace) == 61
    assert all(info["rejected"] for *_, info in trace[first_reject:])


def test_terminate_on_accept_is_optional():
    trace = rollout(gym.make(SEQ4, terminate_on_accept=True), 0, oracle_action)
    _, r, term, _, info = trace[-1]
    assert term and r == 1.0 and info["accepted"] and info["t"] < 60
    with pytest.raises(TypeError):
        ReacherDeliveryEnv(terminate_on_reject=True)


def test_progress_reward_is_terminal_and_zero_after_rejection():
    trace = rollout(gym.make(SEQ4, reward_mode="progress"), 4, random_policy(4))
    assert all(r == 0.0 for _, r, _, _, _ in trace[1:-1])
    assert trace[-1][1] == trace[-1][4]["progress"]
    assert rollout(gym.make(SEQ4, reward_mode="progress"), 4, oracle_action)[-1][1] == 1.0
    trace = rollout(gym.make(SEQ4, reward_mode="progress"), 4, OrderController("rgy"))  # r, g done, then y rejects
    assert trace[-1][4]["rejected"] and trace[-1][1] == 0.0


def test_smirl_legacy_reward():
    env = gym.make(SEQ4, reward_mode="smirl_legacy")
    env.reset(seed=0)
    u = env.unwrapped
    seen_bonus = 0
    for _ in range(60):
        before = u.automaton_state
        a = np.asarray(oracle_action(u), dtype=np.float64)
        _, r, term, _, info = env.step(a)
        expected = 0.0 if info["accepted"] else -np.square(a).sum() - 0.1
        if info["automaton_state"] != before:
            expected += 10.0
            seen_bonus += 1
        assert r == pytest.approx(expected)
        if term:
            break
    assert seen_bonus == 4


# ------------------------------------------------------------------------------------------ oracle and controls
@pytest.mark.parametrize("env_id", reacher_delivery.ENV_IDS)
@pytest.mark.parametrize("seed", range(6))
def test_oracle_solves_every_task_within_the_horizon(env_id, seed):
    trace = rollout(gym.make(env_id), seed, oracle_action)
    _, r_final, term, _, info = trace[-1]
    assert term and info["accepted"] and r_final == 1.0


@pytest.mark.parametrize("env_id", reacher_delivery.ENV_IDS)
def test_reverse_order_cycle_is_never_accepted(env_id):
    for seed in range(8):
        trace = rollout(gym.make(env_id), seed, CycleController(REVERSE_CYCLE))
        assert not trace[-1][4]["accepted"] and trace[-1][1] == 0.0
        assert onset_word(trace)[0] == "y"


def test_random_order_oracle_accepts_only_the_correct_order():
    env = gym.make("ReacherDelivery/Sequence3-v1")
    assert task_balls(env.unwrapped) == "rgb"
    for order, accept in (("rgb", True), ("rbg", False), ("grb", False), ("bgr", False)):
        trace = rollout(env, 3, OrderController(order))
        assert trace[-1][4]["accepted"] == accept, order


def test_clock_staged_control_needs_the_clock():
    trace = rollout(gym.make("ReacherDelivery/Sequence3-v1", observe_time=True), 0, clock_staged_action)
    assert trace[-1][4]["accepted"]


def test_endpoint_touch_test_is_solvable():
    for env_id in (SEQ4, SWITCH):
        assert rollout(gym.make(env_id, touch_test="endpoint"), 0, oracle_action)[-1][4]["accepted"]


# ------------------------------------------------------------------------------------------ semantics in the environment
def test_staying_on_the_ball_is_not_a_new_onset_but_returning_is():
    env = gym.make("ReacherDelivery/Sequence2-v1")
    env.reset(seed=1)
    u = env.unwrapped
    others = [p for p in TASK_BALLS if p != "r"]
    for _ in range(40):
        env.step(reach_action(u, "r", others))
        if u.automaton_state == 1:
            break
    assert u.automaton_state == 1
    red = u.ball_positions["r"]
    for _ in range(15):  # hold on red: the level stays high, no new onset, no rejection
        _, _, _, _, info = env.step(pd_action(u, red))
        assert "r" in info["labels"] and "r" not in info["events"]
        assert u.automaton_state == 1
    away = red + 0.06 * np.array([-red[1], red[0]]) / np.linalg.norm(red)  # sideways, clear of the other balls
    for _ in range(25):
        env.step(pd_action(u, away))
        if np.linalg.norm(u.fingertip - red) > 0.04:
            break
    assert "r" not in u.touching and u.automaton_state == 1
    for _ in range(25):
        _, _, _, _, info = env.step(pd_action(u, red))
        if "r" in info["events"]:
            break
    assert "r" in info["events"] and u.rejected


def test_two_task_ball_onsets_in_one_substep_reject():
    env = gym.make("ReacherDelivery/Sequence2-v1", n_distractors=0)
    env.reset(seed=0)
    u = env.unwrapped
    # Put green exactly on red: their onsets coincide.
    u._balls[1] = u._balls[0]
    target = u.ball_positions["r"]
    for _ in range(40):
        _, _, _, _, info = env.step(pd_action(u, target))
        if info["events"]:
            break
    assert {"r", "g"} <= set(info["events"]) and u.rejected


def test_signal_is_processed_before_a_touch_in_the_same_step():
    # Record a path red -> yellow with no signal (yellow then rejects), then replay it with the signal forced onto the
    # step of the yellow onset: the signal comes first, so yellow is now the required ball.
    env = gym.make(SWITCH, p_signal=0.0)
    for seed in range(20):
        env.reset(seed=seed)
        u = env.unwrapped
        actions, t_yellow = [], None
        for target in ("r", "y"):
            for _ in range(40):
                a = reach_action(u, target, [p for p in TASK_BALLS if p != target])
                actions.append(a)
                _, _, _, _, info = env.step(a)
                if target in info["events"]:
                    break
        if "y" in info["events"] and info["rejected"] and u.automaton_state == u.automaton.rejecting:
            t_yellow = info["t"]
            break
    assert t_yellow is not None
    env.reset(seed=seed)
    u = env.unwrapped
    u._signal_at = t_yellow
    for a in actions:
        _, _, _, _, info = env.step(a)
    assert info["t"] == t_yellow and info["signal"] and "y" in info["events"]
    assert info["automaton_state"] == 4 and not info["rejected"]


def test_switch_follows_the_signal():
    for p_signal, middle in ((1.0, "y"), (0.0, "b")):
        for seed in range(4):
            trace = rollout(gym.make(SWITCH, p_signal=p_signal), seed, oracle_action)
            assert trace[-1][4]["accepted"]
            assert onset_word(trace)[:3] == ["r", middle, "g"]


def test_switch_branch_is_fixed_after_the_second_ball():
    # Signal at step 50, long after the oracle has touched blue: it changes nothing.
    trace = rollout(gym.make(SWITCH, p_signal=1.0, signal_window=(50, 50)), 0, oracle_action)
    assert trace[-1][4]["signal_step"] == 50 and trace[-1][4]["accepted"]
    assert onset_word(trace)[:3] == ["r", "b", "g"]


def test_switch_signal_blind_oracles_fail_on_the_other_branch():
    for p_signal, good, bad in ((1.0, "ryg", "rbg"), (0.0, "rbg", "ryg")):
        env = gym.make(SWITCH, p_signal=p_signal)
        assert rollout(env, 2, OrderController(good))[-1][4]["accepted"]
        assert not rollout(env, 2, OrderController(bad))[-1][4]["accepted"]


def test_signal_window_channel_and_info():
    env = gym.make(SWITCH, p_signal=1.0)
    steps = set()
    for seed in range(30):
        trace = rollout(env, seed, random_policy(seed))
        fired = [i for i, (*_, info) in enumerate(trace) if info["signal"]]
        assert len(fired) == 1
        step = fired[0]
        steps.add(step)
        assert trace[-1][4]["signal_step"] == step and 1 <= step <= 6
        assert [o[-1] for o, *_ in trace] == [1.0 if i == step else 0.0 for i in range(len(trace))]
        assert all(info["signal_fired"] == (i >= step) for i, (*_, info) in enumerate(trace))
        assert all(info["signal_step"] == (step if i >= step else -1) for i, (*_, info) in enumerate(trace))
    assert steps == set(range(1, 7))
    trace = rollout(gym.make(SWITCH, p_signal=1.0, signal_window=(10, 12)), 0, random_policy(0))
    assert 10 <= trace[-1][4]["signal_step"] <= 12
    assert rollout(gym.make(SWITCH, p_signal=1.0, horizon=3), 0, random_policy(0))[-1][4]["signal_step"] <= 3
    assert not any(info["signal_fired"] for *_, info in rollout(gym.make(SWITCH, p_signal=0.0), 9, random_policy(9)))
    env = gym.make(SWITCH)
    fired = [rollout(env, s, random_policy(s), n=8)[-1][4]["signal_fired"] for s in range(200)]
    assert 0.38 < np.mean(fired) < 0.62
    # Sequence tasks never fire the signal and have no signal channel.
    assert not any(info["signal_fired"] for *_, info in rollout(gym.make(SEQ4), 0, random_policy(0)))


def test_hidden_signal_ablation():
    env = gym.make(SWITCH, p_signal=1.0, observe_signal=False)
    trace = rollout(env, 0, oracle_action)
    assert trace[0][0].shape == (24,) and trace[-1][4]["accepted"] and trace[-1][4]["signal_fired"]


def test_swept_touch_detects_tunnelling():
    a, b, p = np.array([0.0, 0.1]), np.array([0.2, 0.1]), np.array([0.1, 0.105])
    assert _segment_point_distance(a, b, p) == pytest.approx(0.005)
    assert np.linalg.norm(a - p) > 0.02 and np.linalg.norm(b - p) > 0.02
    env = gym.make(SEQ4).unwrapped
    env.reset(seed=0)
    env._balls[:] = 1.0
    env._balls[0] = p
    assert env._touched_swept(a, b) == ["r"]
    assert env._touching(b) == []


def test_distractor_onsets_are_logged_and_ignored():
    env = gym.make(SEQ4)
    for seed in range(10):
        env.reset(seed=seed)
        u = env.unwrapped
        events = []
        for _ in range(40):
            _, _, _, _, info = env.step(pd_action(u, u.ball_positions["d0"]))
            events += list(info["events"])
            if "d0" in info["events"]:
                break
        if "d0" in events and not set(events) & set(TASK_BALLS):
            break
    assert "d0" in events and "d0" in info["labels"]
    assert u.automaton_state == 0 and not u.rejected


def test_non_markov_same_final_observation_different_reward():
    # Same layout. Episode A: the oracle touches r, g, b, y (accepted) and rests on yellow. Episode B: a joint-space PD
    # law drives the arm straight to A's final configuration, touching yellow without the correct history (rejected).
    # Both end at rest in the same configuration with the same observation, but the rewards differ.
    for seed in range(3):
        env = gym.make(SEQ4, horizon=100)
        env.reset(seed=seed)
        u = env.unwrapped
        while True:
            action = pd_action(u, u.ball_positions["y"]) if u.accepted else oracle_action(u)
            obs_a, r_a, term, _, info_a = env.step(action)
            if term:
                break
        q_final = u.data.qpos[:2].copy()
        trace_b = rollout(gym.make(SEQ4, horizon=100), seed, joint_pd(q_final))
        obs_b, r_b, _, _, info_b = trace_b[-1]
        assert info_a["accepted"] and r_a == 1.0
        assert info_b["rejected"] and r_b == 0.0
        assert "y" in u.touching and "y" in info_b["labels"]
        assert np.allclose(obs_a, obs_b, atol=1e-3), np.abs(obs_a - obs_b).max()


# ------------------------------------------------------------------------------------------ wrappers and plumbing
def test_observation_has_no_automaton_state():
    env = gym.make(SEQ4, observe_time=True)
    env.reset(seed=0)
    u = env.unwrapped
    for _ in range(30):
        obs, *_ = env.step(oracle_action(u))
    q, qd = u.data.qpos[:2], u.data.qvel[:2]
    expected = np.concatenate(
        [np.cos(q), np.sin(q), qd, u.fingertip, np.stack(list(u.ball_positions.values())).ravel(), [u._t / u.horizon]]
    )
    assert u.automaton_state > 0
    assert np.array_equal(obs, expected)


def test_automaton_state_wrapper():
    env = AutomatonStateObservation(gym.make(SWITCH))
    obs, _ = env.reset(seed=0)
    assert obs.shape == (25 + 7,) and obs[-7:].tolist() == [1.0] + [0.0] * 6
    u = env.unwrapped
    for _ in range(60):
        obs, _, term, _, info = env.step(oracle_action(u))
        assert obs[25 + info["automaton_state"]] == 1.0 and obs[25:].sum() == 1.0
        if term:
            break


def test_pickle_and_frame_skip():
    env = gym.make(SWITCH, n_distractors=3)
    clone = pickle.loads(pickle.dumps(env))
    a, _ = env.reset(seed=1)
    b, _ = clone.reset(seed=1)
    assert np.array_equal(a, b)
    env = ReacherDeliveryEnv(task="sequence2", frame_skip=4)
    assert env.metadata["render_fps"] == 25
    env.reset(seed=0)
    env.step(np.zeros(2))


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(reward_mode="dense"),
        dict(touch_test="mid"),
        dict(n_distractors=5),
        dict(horizon=0),
        dict(p_signal=1.5),
        dict(signal_window=(0, 5)),
        dict(signal_window=(5, 3)),
        dict(task="sequential"),
    ],
)
def test_bad_arguments(kwargs):
    with pytest.raises(ValueError):
        ReacherDeliveryEnv(**kwargs)


def test_clock_is_off_by_default_and_optional():
    env = gym.make(SEQ4, observe_time=True)
    obs, _ = env.reset(seed=0)
    assert obs.shape == (25,) and obs[-1] == 0.0
    obs, *_ = env.step(np.zeros(2))
    assert obs[-1] == 1 / 60
