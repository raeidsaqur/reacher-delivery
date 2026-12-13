# Environment API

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


Use `reset(seed=...)` to receive an observation and info. Each `step(action)` returns observation, reward, terminated, truncated and info. Call `close()` when done. Inspect `reacher_delivery.ENV_IDS` for all registrations.
