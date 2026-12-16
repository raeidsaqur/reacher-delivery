# Changelog

## [0.1.1] — 2026-12-16

### Added

- Estimate a hidden sensor bias from a recorded arm trajectory with `reacher_delivery.filtering`. The module simulates noisy measurements and computes the exact Gaussian posterior for the discrete model. See the [Switch replay example](https://raeidsaqur.github.io/reacher-delivery/filtering/).

### Fixed

- Frozen trajectory tests now use the NumPy SIMD targets recorded for each CPU. This accounts for rounding differences in 39 oracle trajectories on x86-64 processors without AVX-512 and preserves all original reference digests. Processors that also report `AVX512_SPR` use the same 150 reference digests as the original AVX-512 stack.

All 15 Gymnasium environment IDs, dynamics, observations and rewards are unchanged.

## [0.1.0] — 2026-12-14

First public release.

### Added

- The `-v1` environments for Sequence1–4 and Switch: strict-order tasks with a hidden automaton, a terminal-only reward, distractors and an exogenous signal on Switch.
- Random and fixed `-v2` environments with fingertip-to-ball vectors (`observe_relative`), fixed layouts and motor options for ball size and action repeat.
- Frozen trajectory checks for the `-v1` and `-v2` IDs, a scripted oracle and reference controls. The repository also holds CleanRL baselines, the documentation sources and an interactive replay, which are not part of the package.
