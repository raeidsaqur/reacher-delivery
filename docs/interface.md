# Observations, actions and rewards

| Part | Size | Notes |
| --- | --- | --- |
| cos and sin of the joint angles | 4 | |
| joint velocities | 2 | |
| fingertip position | 2 | |
| ball positions: red, green, blue, yellow, then distractors | 8 + 2·`n_distractors` | |
| ball positions minus fingertip position | 8 + 2·`n_distractors` | if `observe_relative` (on for both v2 variants) |
| elapsed fraction `t / horizon` | 1 | if `observe_time` (default off) |
| signal impulse | 1 | if `observe_signal` (default on for Switch, off otherwise) |

With four distractors, Sequence and Switch observations have 24 and 25 entries on v1, or 40 and 41 on v2. Actions are joint torques in [-1, 1]² (gear 200).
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


The [baseline wrappers](baselines.md) can pay privileged intermediate rewards. Keep the default terminal mode for sparse comparisons.
