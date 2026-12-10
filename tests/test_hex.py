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
