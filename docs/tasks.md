# Tasks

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


### Transition diagrams

```text
Sequence4   Start ─R→ wait G ─G→ wait B ─B→ wait Y ─Y→ accept
Switch      Start ─R→ wait B ─B→ wait G ─G→ accept
              │         │
            signal    signal
              ↓         ↓
            wait R ─R→ wait Y ─Y→ wait G ─G→ accept
```

Shorter sequences accept at the corresponding prefix. Any unlisted task touch before acceptance rejects. Both terminal states absorb all later inputs.

## Two branches of Switch

![Switch with a shared layout. The pulse at step 5 changes the second target from blue to yellow. Both runs earn 1.](assets/switch.gif)

These oracle runs force the signal off and on with `p_signal=0` and `p_signal=1`. The replay keeps the pulse time on screen for the viewer.
