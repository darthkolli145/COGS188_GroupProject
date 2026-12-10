"""Correctness checks for the Hex engine and the rating helpers."""

import numpy as np

from hexai.engine import N, Board, connection_distance, random_playout_winner, winner_of
from hexai.evaluate import wilson_interval
from hexai.model import encode_board, rotate_sample, swap_perspective


def test_column_is_a_black_win():
    board = np.zeros((N, N), dtype=np.int8)
    board[:, 0] = 1
    assert winner_of(board) == 1
    assert connection_distance(board, 1) == 0


def test_row_is_a_white_win():
    board = np.zeros((N, N), dtype=np.int8)
    board[0, :] = 2
    assert winner_of(board) == 2
    assert connection_distance(board, 2) == 0


def test_empty_distance_is_the_board_size():
    board = np.zeros((N, N), dtype=np.int8)
    assert connection_distance(board, 1) == N
    assert connection_distance(board, 2) == N


def test_game_always_has_one_winner():
    rng = np.random.default_rng(0)
    for _ in range(30):
        state = Board(N)
        while state.winner == 0:
            legal = state.legal()
            state.play(*legal[int(rng.integers(len(legal)))])
        assert state.winner in (1, 2)
        assert winner_of(state.board) == state.winner


def test_playout_agrees_with_a_full_game():
    rng = np.random.default_rng(1)
    for k in range(20):
        state = Board(7)
        for _ in range(8):
            if state.winner:
                break
            legal = state.legal()
            state.play(*legal[int(rng.integers(len(legal)))])
        if state.winner:
            assert random_playout_winner(state.board, state.to_move, 10 + k) == state.winner
        else:
            w = random_playout_winner(state.board, state.to_move, 10 + k)
            assert w in (1, 2)


def test_swap_perspective_roundtrip():
    rng = np.random.default_rng(2)
    board = np.zeros((N, N), dtype=np.int8)
    cells = [(int(r), int(c)) for r, c in zip(*np.where(np.ones((N, N))))]
    rng.shuffle(cells)
    player = 1
    for r, c in cells[:20]:
        board[r, c] = player
        player = 3 - player
    swapped = swap_perspective(swap_perspective(board))
    assert np.array_equal(swapped, board)


def test_edges_feature_shape_and_rotation():
    board = np.zeros((N, N), dtype=np.int8)
    board[0, 3] = 1
    feat = encode_board(board, 1, "edges")
    assert feat.shape == (6, N, N)
    pi = np.zeros(N * N, dtype=np.float64)
    pi[3] = 1.0
    feat_r, pi_r = rotate_sample(feat, pi)
    assert feat_r.shape == feat.shape
    assert abs(pi_r.sum() - 1) < 1e-9


def test_wilson_contains_half_for_an_even_match():
    low, high = wilson_interval(10, 20)
    assert low < 0.5 < high


# ---------------------------------------------------------------------------
# Search sanity checks and match pairing, added after the terminal-visit bug.
# ---------------------------------------------------------------------------

def _must_win_now():
    """Black to move. (10, 5) wins for Black, and if Black does not take it,
    White takes it next move and wins along the bottom row."""
    import numpy as np
    from hexai.engine import Board

    b = np.zeros((11, 11), dtype=np.int8)
    for r in range(10):
        b[r, 5] = 1
    for c in range(11):
        if c != 5:
            b[10, c] = 2
    s = Board(11, b)
    s.to_move = 1
    return s


def test_must_win_position_is_set_up_correctly():
    s = _must_win_now()
    assert s.winner == 0
    wins = [m for m in s.legal() if (lambda t: (t.play(*m), t.winner)[1])(s.clone()) == 1]
    assert wins == [(10, 5)]


def test_search_agents_play_the_winning_move():
    import numpy as np
    from hexai.agents import AlphaBetaAgent, UCTAgent

    rng = np.random.default_rng(0)
    for agent in (AlphaBetaAgent(1, 6), AlphaBetaAgent(3, 6), UCTAgent(sims=40), UCTAgent(sims=160)):
        for _ in range(5):
            assert agent.select(_must_win_now(), rng) == (10, 5), agent.name


def test_pv_mcts_plays_the_winning_move():
    import numpy as np
    from hexai.agents import PVMCTSAgent
    from hexai.model import load_checkpoint
    net, mode, _ = load_checkpoint("checkpoints/final.pt")
    agent = PVMCTSAgent(net, mode, sims=32)
    assert agent.select(_must_win_now(), np.random.default_rng(0)) == (10, 5)


def test_every_opening_is_played_with_both_colours():
    import numpy as np
    from hexai.agents import RandomAgent
    from hexai.evaluate import OPENINGS, play_match

    m = play_match(RandomAgent(), RandomAgent(), 2 * len(OPENINGS), np.random.default_rng(0))
    seen = {}
    for g in m["games_log"]:
        seen.setdefault(tuple(g["opening"]), set()).add(g["a_black"])
    assert len(seen) == len(OPENINGS)
    assert all(v == {True, False} for v in seen.values())


def test_engine_matches_openspiel():
    import numpy as np
    import pytest
    pyspiel = pytest.importorskip("pyspiel")
    from hexai.engine import Board

    game = pyspiel.load_game("hex", {"board_size": 11})
    rng = np.random.default_rng(0)
    for _ in range(300):
        ours, theirs = Board(11), game.new_initial_state()
        while True:
            assert (ours.winner != 0) == theirs.is_terminal()
            if theirs.is_terminal():
                assert ours.winner == (1 if theirs.returns()[0] > 0 else 2)
                break
            legal = sorted(r * 11 + c for r, c in ours.legal())
            assert legal == sorted(theirs.legal_actions())
            a = int(rng.choice(legal))
            ours.play(a // 11, a % 11)
            theirs.apply_action(a)
