# ReacherDelivery

A continuous-control benchmark with non-Markovian (history-dependent), delayed, terminal-only rewards, for credit
assignment over histories. Built on [Gymnasium](https://gymnasium.farama.org) and MuJoCo.

A two-link reacher must touch coloured balls in a task-defined order. The only reward is paid at the last step of the
episode: 1 if the touch history satisfied the task, 0 otherwise. The observation shows the arm and every ball but not
the task progress, so the reward depends on the order of past touches, not on the current state.

The environment is a modified version of the SMIRL ReacherDelivery environment (Saqur, Garg and Rudzicz, 2022), itself
a modification of the Gym MuJoCo Reacher. The tasks, their semantics, the reward and the layouts are new in this
package (see "Differences from the SMIRL environment").


Install with `pip install reacher-delivery`. [Run your first episode](start.md) or [compare scripted controls](results.md).

The interactive demo is forthcoming. To build the replay locally, see [the demo sources](https://github.com/raeidsaqur/reacher-delivery/tree/main/demo).
