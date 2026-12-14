# Choosing an environment

| Suffix | Task layout | Relative vectors |
| --- | --- | --- |
| `-v1` | Random | No |
| `-v2` | Random | Yes |
| `-Fixed-v2` | SMIRL | Yes |

All three sample distractors per episode. Choose v2 for direct displacement feedback during motor exploration. The fixed variant also removes task layout variation. Neither reveals task progress.

Package versions (0.1.0, ...) and environment versions (the `-v1` and `-v2` suffixes) are numbered separately. The suite checks 50 v1 trajectories against the internal build that first defined the v1 IDs (commit 503853a; its fixture records it as 1.0.0) and 100 v2 trajectories against the internal build that first defined the v2 IDs (its fixture records 1.1.0). Each uses five seeds and two controllers. The canonical Linux x86-64 job uses Python 3.12.15, Gymnasium 1.2.3, MuJoCo 3.5.0 and NumPy 2.5.5. Set `REACHER_REQUIRE_FROZEN=1` to fail on any platform or stack mismatch. Other matrix jobs run the behavioural suite. Native reference fixtures for Arm and macOS are pending.
