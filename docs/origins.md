# Differences from SMIRL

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
