# What helps search in 11×11 Hex?

COGS 188 final project by Anshul Kolli, Brycen Martin and Cameron Chen.

We compare a random player, alpha beta search with a shortest path evaluation, UCT Monte Carlo tree search with random playouts, and PV MCTS, which guides the search with a policy value network. The network first imitates alpha beta and then improves through self play by Expert Iteration. The full write up is [`FinalProject_YourGroupNameHere.ipynb`](FinalProject_YourGroupNameHere.ipynb), and the plan it follows is [`Proposal_Project_YourGroupNameHere.ipynb`](Proposal_Project_YourGroupNameHere.ipynb).

## Reproduce

```bash
pip install -r requirements.txt
python -m pytest tests/test_hex.py
python -m hexai.experiment    # stage 1: imitation data, features, architecture, learning rate, teacher, depth
python -m hexai.rl            # stage 2: self play reinforcement learning with gating
python -m hexai.sweeps        # stage 3: exploration constants, simulations, simulation efficiency
python -m hexai.tournament    # stage 4: round robin, Elo and the equal time match
python -m hexai.followup      # how playing strength changes with the amount of imitation data
```

Each stage writes a JSON file in `results`, and the notebook reads only those files. Running `python report/build.py` rebuilds and executes the notebook from the files in `report`. Setting `HEX_QUICK=1` runs every stage at a tiny size to check the pipeline. The OpenSpiel test in `tests/test_hex.py` runs only when the `open_spiel` package is installed.

## Layout

The engine, agents and network live in `hexai`. [`engine.py`](hexai/engine.py) holds the board, union find win detection, random playouts and the shortest path distance. [`agents.py`](hexai/agents.py) holds the four agents and the greedy network player. [`model.py`](hexai/model.py) defines the plain and residual networks and their training loop. [`selfplay.py`](hexai/selfplay.py) creates the imitation data, [`rl.py`](hexai/rl.py) runs self play training, and [`runner.py`](hexai/runner.py) and [`evaluate.py`](hexai/evaluate.py) play matches in parallel and compute Wilson intervals, binomial tests and Elo ratings. Network weights are in `checkpoints`, and `checkpoints/final.pt` is the network used in the report.
