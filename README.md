# Learning to play 11×11 Hex

COGS 188 project. We compare a random player, shortest-path alpha-beta, Monte Carlo tree search with random rollouts, and a policy-value network trained by expert iteration.

Group members: Anshul Kolli, Brycen Martin, Cameron Chen.

## Reproduce

```bash
pip install -r requirements.txt
python -m pytest tests/test_hex.py
python -m hexai.experiment
```

`python -m hexai.experiment` regenerates `results/summary.json`, the self-play datasets, `results/policy_value.pt`, and the figures under `results/figures/`. The final report is `FinalProject_YourGroupNameHere.ipynb`. A short pipeline check is `HEX_QUICK=1 python -m hexai.experiment`.
