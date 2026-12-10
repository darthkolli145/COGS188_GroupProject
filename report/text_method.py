"""Data, Proposed Solution and Evaluation Metrics sections."""

DATA_1 = r"""# Data

Hex has no labelled dataset, so every observation comes from games our own agents played inside our engine. We produced three datasets.

**Imitation data.** Alpha beta search of depth 2 with a beam of 6 played 3,000 games against itself, which is the target our proposal set. At every position we stored the board, the player to move, the expert's move distribution and the final result. The distribution is a softmax with temperature 2 over the search values of the six beam moves. To keep the games from repeating one line, the move actually played was a uniformly random legal move 12 percent of the time, and every game opened with a random Black stone in the central 7×7 region. The result $z$ is one if the player to move at that position went on to win and negative one otherwise.

**Self play data.** During reinforcement learning, PV MCTS played games against itself with the current network, and each position stores the board, the player to move, the visit distribution of the search and the final result. Section 3 of the Results describes this loop.

**Match records.** Every evaluation game records both agents and their settings, which colour each agent had, the opening, the winner and the time each agent spent. These records are saved in the JSON files in `results`.

One observation is one position. The network never sees the target policy or the result as an input. Its input is either 3 planes of 11×11 cells, marking the mover's stones, the opponent's stones and the empty cells, or 6 planes, where the empty plane is replaced by four masks of stones already joined to each edge. The 3 plane input has 363 binary features. When White is to move, the board is transposed and the colours are swapped, so the network always sees the mover trying to join top and bottom. Training rotates a random half of every batch by 180 degrees, which is a symmetry of the board. Validation positions are always whole held out games, namely the last 15 percent of game ids, because positions from one game share a result and are strongly correlated. The cell below summarises the data."""

DATA_2 = r"""The imitation set has about 89,000 positions. That passes the course guideline of 10,000 observations and is above 100 positions per input feature, which for 363 features is about 36,300. Black won about four games in five, which shows how large the first move advantage is when the same agent plays both sides. This is why every evaluation match below plays each opening once with each agent as Black."""

SOLUTION = r"""# Proposed Solution

**Engine and tests.** The board is a NumPy array with union find win detection compiled by Numba, using the standard six hexagonal neighbours. The tests in `tests/test_hex.py` check full rows and columns, connection distances and that every random game ends with one winner. Our proposal also promised two checks that our first draft had skipped, and adding them changed the project. The first plays 300 random games in our engine and in DeepMind's OpenSpiel<a name="lanctot"></a>[<sup>[14]</sup>](#lanctotnote) side by side and checks that both agree on the legal moves and the winner at every position. They agree everywhere. The second gives every search agent a position where one move wins at once and any other move loses next turn. Both tree searches failed it. When a simulation reached a finished game, the code returned the result without counting the visit, so a winning move kept zero visits and could never be chosen as the most visited move. We fixed that, and a third test now checks that every opening in a match is played with both colour assignments. Our match runner had tied the colour to the opening, so no opening was ever swapped. Finally, the 180 degree rotation used in training rotated the four edge masks without swapping north with south and west with east, which gave wrong inputs in 199 of 200 random positions we checked. All three bugs were fixed before any of the results below were produced.

**Random** plays a uniformly random legal move.

**Alpha beta** is negamax with alpha beta pruning. A position is scored by the number of empty cells the opponent still needs to connect minus the number we still need, computed by a breadth first search in which our stones cost nothing, empty cells cost one and opponent stones are walls. To keep the search affordable, every node expands only the 6 moves with the best one ply score. We compared depths 2, 3 and 4.

**UCT** is Monte Carlo tree search with the UCB1 rule, which picks the child $a$ that maximises

$$Q_a + c\,\sqrt{\frac{\ln N}{N_a}}$$

where $Q_a$ is the mean result through $a$, $N_a$ its visit count and $N$ the visit count of the node. A new leaf is scored by one random playout and is expanded on its next visit. With 121 moves at the start and a few hundred simulations, a full width tree would hardly ever revisit a move, so each node expands the 12 moves with the best shortest path score. That score only decides which moves enter the tree, and the value that is backed up is still the random playout.

**The network** has a policy head with one output per cell, where occupied cells are masked before the softmax, and a value head ending in $\tanh$. We compared the original plain network of three convolutional layers with 32 channels against residual networks with the sizes named in our proposal, namely 2 blocks of 32 channels, 4 blocks of 64 and 6 blocks of 64. The loss for one position is the cross entropy between the target policy $\pi$ and the network policy $p$ plus the squared difference between the result $z$ and the value $v$,

$$\ell = \sum_a \pi_a \log \frac{1}{p_a} + \left[z - v\right]^2,$$

minimised with Adam, weight decay of $10^{-4}$ and batches of 128. Every training run keeps the weights from the epoch with the lowest validation loss, so an overfit final epoch is never the one that plays.

**PV MCTS** uses the network inside the tree. A new leaf is scored by the value head, and selection follows the PUCT rule

$$Q_a + c_{\mathrm{puct}}\,P_a\,\frac{\sqrt{N}}{1+N_a}$$

where $P_a$ is the policy head's probability for move $a$. **Greedy** plays the network's most likely legal move with no search, which isolates what the search adds to the network.

**Training by imitation and then self play.** Following Expert Iteration<a name="anthony2"></a>[<sup>[12]</sup>](#anthonynote) and AlphaZero<a name="silver2018b"></a>[<sup>[11]</sup>](#silver2018note), the network first learns to imitate the alpha beta expert and then improves by playing itself. That first network is generation 0. Each later generation plays 120 self play games with PV MCTS at 32 simulations per move, and we ran three generations. Dirichlet noise is mixed into the root priors, and the first 10 moves of each game are sampled in proportion to visit counts while later moves take the most visited move. A copy of the current best network then trains on a window of the 40,000 most recent positions, and it replaces the best network only if it wins more than 55 percent of a 30 game match against it. That gating rule comes from our proposal. Every candidate also plays the alpha beta agent, both with search and as a greedy policy, which gives the learning curve.

**Model selection.** Every setting that involves training was run with three seeds, and every search setting was played on three independent sets of openings. Each training run in the sweeps had the same budget of 4 epochs of 120 batches. For the network size we kept the simplest architecture whose mean validation loss lies within one standard error of the best one, which is the parsimony rule from our proposal. For the search constants we kept the default, 1.4 for UCT and 1.5 for PUCT, unless another value had a Wilson interval that did not overlap the default's. For the simulation budget we kept the smallest budget whose interval overlaps the interval of the best budget. Alpha beta used the shallowest depth that no deeper search beat with an interval above one half. Our benchmark is this tuned alpha beta search together with tuned UCT. We did not have a working build of MoHex, which was the stretch goal in our proposal.

**Compute.** All runs used a cloud machine with two CPU cores and no GPU, with one game or one training run per core. Because of a deadline we cut the sweep budgets after a first attempt, so several samples are smaller than our proposal planned, and the Limitations section lists each one."""

METRICS = r"""# Evaluation Metrics

**Win rate.** If agent A wins $W$ of $n$ games against agent B, its win rate is $\hat p = W / n$. Each opening is played once with each agent as Black, so a win rate of one half is the null hypothesis that the agents are equally strong. We report the two sided exact binomial test of that null.

**Wilson interval.** With $\hat q$ written for the fraction of games A lost and $z = 1.96$, the 95 percent interval is

$$\frac{\hat p + \frac{z^2}{2n} \pm z\sqrt{\frac{\hat p\,\hat q}{n} + \frac{z^2}{4n^2}}}{1 + \frac{z^2}{n}} .$$

It stays inside the range from 0 to 1 and behaves well when one agent wins almost every game<a name="wilson"></a>[<sup>[15]</sup>](#wilsonnote). We call one agent stronger only when its whole interval lies above one half.

**Elo rating.** To put all tournament agents on one scale, each agent gets a rating $R$ and a strength $Q = 10^{R/400}$, and A beats B with probability $\frac{Q_A}{Q_A + Q_B}$<a name="elo"></a>[<sup>[16]</sup>](#elonote). We fit the ratings by maximum likelihood over every tournament game with Random fixed at 0. An agent that wins every game would push the likelihood to infinity, so each rating also gets a normal prior with mean 0 and standard deviation 400. The intervals come from 300 bootstrap resamples of the games within each pairing. A gap of 100 points corresponds to a win rate of about 64 percent.

**Time per move.** For agent $a$, the total wall clock time it spent choosing moves divided by the number of moves it played, summed over all games of a match. It includes network inference for PV MCTS and the playouts for UCT.

**Simulation efficiency.** For PV MCTS with $N$ simulations per move, we find the smallest UCT budget $N^{*}$ among $N$, $4N$ and $16N$ that wins at least half of a head to head match and report the ratio $N^{*}/N$, as defined in our proposal.

**Network diagnostics.** On held out games we report the value error, which is the mean squared difference between the result and the value head, and the top move accuracy, which is how often the network's most likely move is the target's most likely move. Because the results are balanced between wins and losses, a value head that always predicts 0 has an error of about one, so a value error above one is worse than a coin flip."""
