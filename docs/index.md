# ReacherDelivery

A two-link arm must touch red, green, blue and yellow in order. Both controllers below reach all four targets.
Only one earns a reward. The first wrong touch settles the outcome, but the environment waits until step 60 to pay.

![Sequence4 on one layout. The oracle touches R, G, B, Y and earns 1. The reversed tour earns 0.](assets/sequence4.gif)

Numbers beside the letters give contact steps. The rings mark visited targets. Grey balls never affect the reward.
[Sequence4 video](assets/sequence4.mp4) · [Switch video](assets/switch.mp4)

[Run your first episode](start.md) · [Choose an environment](versions.md) · [Compare controls](results.md)

ReacherDelivery adapts the [SMIRL environment](origins.md) for Gymnasium and MuJoCo.
Explore [Switch](tasks.md) to see how a brief pulse changes the required order, or [build the interactive replay](https://github.com/raeidsaqur/reacher-delivery/tree/main/demo).
