# reacher-delivery

A continuous-control benchmark with non-Markovian (history-dependent), delayed, terminal-only rewards, for credit
assignment over histories. Built on [Gymnasium](https://gymnasium.farama.org) and MuJoCo.

A two-link reacher must touch coloured balls in a task-defined order. The only reward is paid at the last step of the
episode: 1 if the touch history satisfied the task, 0 otherwise. The observation shows the arm and every ball but not
the task progress, so the reward depends on the order of past touches, not on the current state.

The environment is a modified version of the SMIRL ReacherDelivery environment (Saqur, Garg and Rudzicz, 2022), itself
a modification of the Gym MuJoCo Reacher. The tasks, their semantics, the reward and the layouts are new in this
package (see "Differences from the SMIRL environment").

[![Tests](https://github.com/raeidsaqur/reacher-delivery/actions/workflows/tests.yml/badge.svg)](https://github.com/raeidsaqur/reacher-delivery/actions/workflows/tests.yml)
[![PyPI](https://img.shields.io/pypi/v/reacher-delivery)](https://pypi.org/project/reacher-delivery/)
[Documentation](https://raeidsaqur.github.io/reacher-delivery/) · Demo and preprint forthcoming.

## What the benchmark tests

The benchmark combines three challenges for credit assignment. The evidence is at the
headline configuration (horizon 60, four distractors, 300 seeds per row; `scripts/acceptance_rates.py`).

1. **Delay.** The reward arrives only at step 60. The touches that decide it happen much earlier: the oracle completes
   Sequence4 at a median step of 36 (95th percentile 41), and an episode never ends early, so the moment of success is
   not revealed.
2. **Non-Markovian (history-dependent) reward.** The reward is a function of the order of touch events. A wrong
   task-ball touch fails the episode, so the order itself must be credited. On Sequence4, an order-blind policy that
   visits the four balls in a random order is accepted in 5.0% of episodes (1/4! = 4.2%), the reverse-order cycle in
   0%, and the oracle in 100%. Two episodes can end in final observations within 1e-3 at horizon 100 with different rewards (tested).
3. **Distractors.** Four grey balls that no task refers to sit among the task balls; their touches appear in `info` but
   never change the reward. In Switch, an exogenous signal that the agent does not control decides the second ball.

Formally, the task is a non-Markovian reward decision process (NMRDP; Bacchus, Boutilier and Grove, 1996): the reward is
a regular function of the touch-event history, computed by a small deterministic automaton, and can be evaluated from events in the
product of the observation with the hidden automaton state (`AutomatonStateObservation` gives that product to oracle
baselines). Non-Markovian reward environments are not new; this package provides a continuous-control instance with
terminal-only reward, strict order, distractors and a conditional task.

### Reference points (horizon 60, `n_distractors=4`, 300 seeds)

| Task | Uniform random | Oracle | Reverse-order cycle | Random-order oracle | Clock control |
| --- | --- | --- | --- | --- | --- |
| `Sequence1-v1` | 0.110 | 1.000 | 0.000 | 1.000 | 1.000 |
| `Sequence2-v1` | 0.013 | 1.000 | 0.000 | 0.470 | 1.000 |
| `Sequence3-v1` | 0.000 | 1.000 | 0.000 | 0.173 | 0.993 |
| `Sequence4-v1` | 0.000 | 1.000 | 0.000 | 0.050 | 0.990 |
| `Switch-v1` | 0.003 | 1.000 | 0.000 | 0.057 | 0.990 |

On Switch the two signal-blind oracles (always red, blue, green; always red, yellow, green) are accepted in 0.533 and
0.467 of episodes. Uniform random actions end with automaton progress above 0 (the `progress` reward) in 7.3% of
episodes on every task with two or more balls; they make some progress at some point in about 11% (the first red
touch), but most of those episodes later reject. At horizon 200 the oracle, reverse-cycle, random-order and
signal-blind rates are unchanged and uniform random accepts Sequence4 in 0/300.

- **Oracle**: `reacher_delivery.oracle.oracle_action`, privileged (reads the automaton state), with path planning.
- **Reverse-order cycle**: visits yellow, blue, green, red, cyclically; a semantics check (0 by construction, since
  every task starts with red).
- **Random-order oracle**: the oracle controller visits the task's balls once in a uniformly random order; the
  order-blind reference. For Sequence-k it permutes the k balls (expected rate 1/k!); for Switch it permutes all four
  balls (expected 1/24).
- **Clock control**: `observe_time=True`; a memoryless policy heads for the k-th ball in the k-th part of the episode
  (for Switch it is also given the signal). It shows why the clock is hidden by default.

Reproduce with `python scripts/acceptance_rates.py --horizons 60 200`.

## Install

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

## Tasks

Use `-v2` for fingertip-to-ball vectors to ease motor exploration, or `-Fixed-v2` for those vectors with the SMIRL task layout.

| ID | Task | Automaton states | Fewest touches |
| --- | --- | --- | --- |
| `ReacherDelivery/Sequence1-v1` | red | 3 | 1 |
| `ReacherDelivery/Sequence2-v1` | red, green | 4 | 2 |
| `ReacherDelivery/Sequence3-v1` | red, green, blue | 5 | 3 |
| `ReacherDelivery/Sequence4-v1` | red, green, blue, yellow (the headline task) | 6 | 4 |
| `ReacherDelivery/Switch-v1` | red; then yellow if the signal has fired, otherwise blue; then green | 7 | 3 |

Every task is **strict**: from each automaton state exactly one task ball is required, and the onset of a touch of any
other task ball moves to an absorbing rejecting state. Acceptance is absorbing too.

**Events and order.** The automaton reads touch *onsets* (rising edges), evaluated in every physics substep with the
swept touch test. Staying on the ball that caused the last transition is not a new event; leaving a ball and touching
it again is a new onset (and rejects). Two task-ball onsets in the same substep reject, because their order is
ambiguous. Distractor onsets are ignored by every task and logged in `info["events"]`.

**Switch and the signal.** With probability `p_signal` (default 0.5) an exogenous signal fires once per episode, at a
step drawn uniformly from `signal_window` (default steps 1 to 6). It is observed as a one-step impulse in the last
observation channel (`observe_signal=True`, default for Switch); `observe_signal=False` is the hidden-signal ablation.
The automaton latches the signal (fired or not) and reads the latch at the onset of the second ball: yellow is
required if the signal has fired by then, blue otherwise. Within one substep the signal is processed before touches.
After the second ball the branch is fixed, and a later signal changes nothing. The window is early so that the signal
almost always fires before the first touch: under the oracle the red onset happens at step 6 or later, and the signal
fires strictly before it in 99.8% of episodes. The agent must then remember the impulse until the second ball (oracle
gap: median 14 steps, 5th percentile 9, minimum 6). With a window over the whole horizon the signal would mostly fire
after the decision, and a signal-blind policy would be accepted in most episodes. Measure it with
`python scripts/signal_window.py`.

## Observation, action and reward

| Part | Size | Notes |
| --- | --- | --- |
| cos and sin of the joint angles | 4 | |
| joint velocities | 2 | |
| fingertip position | 2 | |
| ball positions: red, green, blue, yellow, then distractors | 8 + 2·`n_distractors` | |
| elapsed fraction `t / horizon` | 1 | if `observe_time` (default off) |
| signal impulse | 1 | if `observe_signal` (default on for Switch, off otherwise) |

v1 observation sizes: 24 (Sequence tasks) and 25 (Switch). Actions are joint torques in [-1, 1]² (gear 200).
One step is two physics substeps of 0.01 s.

Reward modes (`reward_mode`):

- `terminal` (default): 1 at the final step if the automaton accepted, otherwise 0; 0 at every other step.
- `progress`: at the final step, the automaton progress in [0, 1] (1 minus the remaining fewest touches over those at
  the start); 0 after a rejection; 0 at every other step. A graded variant; still terminal.
- `smirl_legacy`: SMIRL's dense reward, `-|a|^2 - 0.1` per step until acceptance plus 10 for every transition toward
  acceptance (`legacy_training_bonus`). It reveals the automaton state every step; it is for reproduction only.

The episode always ends with `terminated=True` at step `horizon` (default 60), where the reward is paid, accepted or
rejected; no `TimeLimit` wrapper is registered. `terminate_on_accept=True` ends it at acceptance instead (off by
default, because it reveals the moment of success). There is no option to end on rejection.

`info` holds `t`, `labels` (balls touched during the step), `events` (sorted union of substep onsets),
`signal` (fired this step), `signal_fired`, `signal_step` (-1 until it fires), `automaton_state`, `accepted`,
`rejected`, `is_success` and `progress`. `info` is privileged: learners must not read it.

## Options

| Argument | Default | Meaning |
| --- | --- | --- |
| `task` | per ID | `"sequence1"` .. `"sequence4"`, `"switch"`, or a `TaskAutomaton` |
| `reward_mode` | `"terminal"` | see above |
| `horizon` | 60 | episode length in steps |
| `n_distractors` | 4 | grey balls (0–4) that no task refers to; their onsets appear as `d0`..`d3` in `info` |
| `fixed_layout` | False | task balls at the SMIRL positions (red (0.10, 0.13), green (0.10, −0.10), blue (−0.10, 0.13), yellow (0, 0.08)) instead of a new layout each episode |
| `p_signal` | 0.5 for Switch, else 0 | probability that the signal fires in an episode |
| `signal_window` | (1, 6) | first and last step (inclusive) of the uniform signal step; the last is capped at the horizon |
| `observe_signal` | True for Switch, else False | signal impulse channel |
| `observe_time` | False | elapsed-time channel (a control setting) |
| `touch_threshold` | 0.02 | fingertip-to-ball-centre distance that counts as a touch |
| `touch_test` | `"swept"` | `"swept"` tests the fingertip path in every substep and advances the automaton once per substep; `"endpoint"` tests only the end of each step, as SMIRL did |
| `terminate_on_accept` | False | end the episode at acceptance |
| `legacy_training_bonus` | True | the +10 transition bonus of `smirl_legacy` |
| `layout_radius` | (0.06, 0.19) | annulus for ball centres (the fingertip reaches 0.018–0.21) |
| `min_separation` | 0.06 | between ball centres |
| `start_clearance` | 0.05 | between the initial fingertip and every ball |
| `frame_skip` | 2 | physics substeps per step |
| `action_repeat` | 1 | multiplier for physics substeps per action |
| `ball_size` | None | visual radius, defaults to touch threshold |
| `observe_relative` | False on v1 | append a displacement vector for each ball before optional time and signal channels |

Layouts are sampled uniformly over the annulus by rejection, from the environment's seeded generator only. The oracle
needs no layout constraint beyond these.

**Why the clock is off.** With `observe_time=True`, a memoryless policy that uses the clock and ball
positions (plus the Switch signal) solves the ordered tasks in 99–100% of episodes (table above). Use the clock only as a control.

## Oracle, controls and wrappers

- `reacher_delivery.oracle.oracle_action(env.unwrapped)` is a privileged scripted controller. It reads the automaton
  state and drives the fingertip to the next required ball with a joint-space PD law on the inverse kinematics. Straight
  paths brush a wrong task ball in about 40% of four-ball episodes, so each leg is planned: before the leg, the
  controller simulates candidate paths (direct, or through one fingertip-space via-point) on a copy of the physics
  state and keeps the fastest one that ends in the onset of the target and keeps the fingertip more than
  `touch_threshold + 0.005` from every other task ball (a ball just touched becomes an obstacle once the fingertip has
  left it). The oracle does not read the future signal schedule.
- `reacher_delivery.oracle.OrderController(order, cycle=False)` visits balls in a fixed order with the same planned
  reaching (the reverse-cycle, random-order and signal-blind controls); `clock_staged_action` is the clock control.
- `reacher_delivery.AutomatonStateObservation` appends a one-hot automaton state to the observation. This exposes the
  task state and is the input of reward-machine oracle baselines. Do not use it for methods that must infer the task
  structure.

## Differences from the SMIRL environment

| | SMIRL ReacherDelivery | reacher-delivery v1 |
| --- | --- | --- |
| Tasks | SMIRL's task set | strict tasks: Sequence1–4 and the conditional Switch |
| Semantics | a touch the current state does not mention is ignored | any out-of-order task-ball onset rejects (absorbing); onsets, not touch levels; simultaneous onsets reject |
| Reward | dense, `-|a|^2 - 0.1` plus 10 per transition | terminal only by default; `progress` and `smirl_legacy` modes |
| Observation | automaton state, cos/sin of joint angles, red ball position, joint velocities, fingertip−red | arm, fingertip, all balls; no automaton state |
| Exogenous signal | none | Switch: observed one-step impulse, p = 0.5, early window |
| Distractors | none | four grey balls by default |
| Layout | fixed | sampled per episode; `fixed_layout=True` for SMIRL's |
| Start | at a ball or at (0.15, 0) | Gymnasium Reacher start (joint noise ±0.1) |
| Actions | clipped to ±0.5 | ±1 (the actuator range) |
| Horizon | 800 | 60; the episode never ends early |
| Touch test | fingertip at the end of each step | swept fingertip path in every substep (`touch_test="endpoint"` for SMIRL's) |
| Balls | slide joints in the state vector | mocap bodies; the state vector is the arm only |

`smirl_legacy` reproduces SMIRL's reward form, not its full setup.

## Tests

```bash
uv pip install -e ".[test]"
python -m pytest
```

The suite runs Gymnasium's `check_env` on every ID; checks every task automaton on every state and every set of events
against an independent statement of the task; checks the onset semantics (staying on a ball versus touching it again),
simultaneous onsets, signal-before-touch ordering, the Switch latch and late signals; shows two episodes with nearly identical
final observation and different rewards; checks determinism, reset hygiene, terminal-only rewards with no early
termination, layout constraints, the swept touch test, signal timing, distractor labels, the reward modes and
pickling; and checks that the oracle solves every task and that the reverse-order cycle is never accepted. Nothing
renders, so CI needs no display.

## Provenance and citation

See [NOTICE](NOTICE) for the sources of the model, and [CITATION.cff](CITATION.cff) for how to cite. If you use this
package, please cite SMIRL, the environment it modifies:

```bibtex
@software{saqur2026reacherdelivery,
  author = {Raeid Saqur},
  title = {ReacherDelivery: A Continuous-Control Benchmark with Non-Markovian, Delayed, Terminal-Only Rewards},
  year = {2026},
  version = {0.1.0},
  url = {https://github.com/raeidsaqur/reacher-delivery}
}

@article{saqur2022smirl,
  title   = {Reward Learning using Structural Motifs in Inverse Reinforcement Learning},
  author  = {Saqur, Raeid and Garg, Animesh and Rudzicz, Frank},
  journal = {arXiv preprint arXiv:2209.13489},
  year    = {2022}
}
```

For the NMRDP concept:

```bibtex
@inproceedings{bacchus1996rewarding,
  title     = {Rewarding Behaviors},
  author    = {Bacchus, Fahiem and Boutilier, Craig and Grove, Adam},
  booktitle = {Proceedings of the Thirteenth National Conference on Artificial Intelligence (AAAI-96)},
  pages     = {1160--1167},
  year      = {1996}
}
```

## Licence

MIT (see [LICENSE](LICENSE)).

## Reproducing the tables and figure

From a checkout, install `pip install -e '.[evidence]'`. Run `python scripts/acceptance_rates.py --csv rates.csv` and then `python scripts/evidence.py rates.csv generated`. The latter checks two Sequence4 histories before drawing the paired trajectories.
