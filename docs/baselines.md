# CleanRL baselines

From the repository root, install the extra and run a learner.

```bash
pip install -e '.[baselines]'
cd baselines/cleanrl
python ppo_continuous_action.py --task Sequence2 --version v2 --reward sparse
python ppo_continuous_action_lstm.py --task Sequence2 --version v2 --reward sparse
python sac_continuous_action.py --task Sequence2 --version v2 --reward sparse
```

Use `--help` to inspect budgets and seeds. The default `sparse` setting uses terminal acceptance. The privileged `progress` reference pays for advances in hidden task state. The privileged `shaped` reference adds a potential based on distance to the next required target. Neither bounds achievable performance. These wrappers differ from the environment's terminal-only progress option. The `dense_red` diagnostic targets a single ball.

The repository includes the CleanRL MIT licence beside the scripts.
