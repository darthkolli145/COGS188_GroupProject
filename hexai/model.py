"""Policy-value network and board encoding for Hex."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .engine import N, edge_connected_masks


def swap_perspective(board: np.ndarray) -> np.ndarray:
    """Transpose and swap colors so the current (white) player plays vertically."""
    transposed = np.ascontiguousarray(board.T)
    out = np.zeros_like(transposed)
    out[transposed == 1] = 2
    out[transposed == 2] = 1
    return out


def encode_board(board: np.ndarray, player: int, mode: str) -> np.ndarray:
    """Return float features shaped (C, n, n) from the player-to-move perspective."""
    view = board if int(player) == 1 else swap_perspective(board)
    own = (view == 1).astype(np.float32)
    opp = (view == 2).astype(np.float32)
    empty = (view == 0).astype(np.float32)
    if mode == "basic":
        return np.stack([own, opp, empty], axis=0)
    if mode != "edges":
        raise ValueError(mode)
    bn, bs, ww, we = edge_connected_masks(np.ascontiguousarray(view))
    return np.stack(
        [own, opp, bn.astype(np.float32), bs.astype(np.float32), ww.astype(np.float32), we.astype(np.float32)],
        axis=0,
    )


def channels_for(mode: str) -> int:
    return 3 if mode == "basic" else 6


class PolicyValueNet(nn.Module):
    def __init__(self, in_channels: int, width: int = 32, n: int = N):
        super().__init__()
        self.n = n
        self.trunk = nn.Sequential(
            nn.Conv2d(in_channels, width, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(width, width, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(width, width, 3, padding=1),
            nn.ReLU(),
        )
        self.policy = nn.Conv2d(width, 1, 1)
        self.value_head = nn.Sequential(
            nn.Linear(width * n * n, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Tanh(),
        )

    def forward(self, x):
        h = self.trunk(x)
        policy = self.policy(h).flatten(1)
        value = self.value_head(h.flatten(1)).squeeze(-1)
        return policy, value


def policy_value(net: PolicyValueNet, board: np.ndarray, player: int, mode: str, device: str = "cpu"):
    """Legal-move policy over the original board, and a value for `player`."""
    canonical = board if int(player) == 1 else swap_perspective(board)
    features = encode_board(board, player, mode)
    x = torch.from_numpy(features).unsqueeze(0).to(device)
    with torch.inference_mode():
        logits, value = net(x)
        logits = logits.squeeze(0)
        # Mask cells that are occupied in the canonical view.
        occupied = torch.from_numpy(canonical.reshape(-1) != 0).to(device)
        logits = logits.masked_fill(occupied, -1e9)
        probs = torch.softmax(logits, dim=0).detach().cpu().numpy()
    probs = probs.reshape(board.shape)
    if int(player) != 1:
        probs = np.ascontiguousarray(probs.T)
    return probs.reshape(-1), float(value.item())


def rotate_sample(features: np.ndarray, pi: np.ndarray):
    """180-degree rotation, a symmetry of square Hex."""
    n = features.shape[-1]
    feat = np.rot90(features, 2, axes=(1, 2)).copy()
    pi_r = np.rot90(pi.reshape(n, n), 2).reshape(-1).copy()
    return feat, pi_r


def train_net(net, features, pis, zs, game_ids, lr, epochs, batch_size, seed, weight_decay=1e-4, on_epoch=None):
    """Train on positions. The last 15% of game ids are the validation set."""
    rng = np.random.default_rng(seed)
    games = np.unique(game_ids)
    cut = max(1, int(round(len(games) * 0.85)))
    train_games = set(games[:cut].tolist())
    train_idx = np.array([i for i, g in enumerate(game_ids) if g in train_games])
    val_idx = np.array([i for i, g in enumerate(game_ids) if g not in train_games])
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=weight_decay)
    history = []
    net.train()
    for epoch in range(epochs):
        order = train_idx.copy()
        rng.shuffle(order)
        total = 0.0
        seen = 0
        for start in range(0, len(order), batch_size):
            batch = order[start:start + batch_size]
            xb, pb, zb = _augment_batch(features[batch], pis[batch], zs[batch], rng)
            x = torch.from_numpy(xb)
            p = torch.from_numpy(pb)
            z = torch.from_numpy(zb)
            opt.zero_grad()
            logits, value = net(x)
            logp = F.log_softmax(logits, dim=1)
            policy_loss = -(p * logp).sum(dim=1).mean()
            value_loss = (z - value).pow(2).mean()
            loss = policy_loss + value_loss
            loss.backward()
            opt.step()
            total += float(loss.item()) * len(batch)
            seen += len(batch)
        val = _eval_loss(net, features[val_idx], pis[val_idx], zs[val_idx])
        row = {"epoch": epoch + 1, "train_loss": total / max(seen, 1), **val}
        history.append(row)
        if on_epoch is not None:
            on_epoch(net, row)
        net.train()
    return history


def _augment_batch(features, pis, zs, rng):
    xs, ps = [], []
    for i in range(len(zs)):
        f, p = features[i], pis[i]
        if rng.random() < 0.5:
            f, p = rotate_sample(f, p)
        xs.append(f)
        ps.append(p)
    return (
        np.stack(xs).astype(np.float32),
        np.stack(ps).astype(np.float32),
        zs.astype(np.float32),
    )


def _eval_loss(net, features, pis, zs):
    net.eval()
    if len(zs) == 0:
        return {"val_loss": None, "val_value_mse": None, "val_policy_nll": None, "val_policy_acc": None}
    x = torch.from_numpy(features.astype(np.float32))
    p = torch.from_numpy(pis.astype(np.float32))
    z = torch.from_numpy(zs.astype(np.float32))
    with torch.inference_mode():
        logits, value = net(x)
        logp = F.log_softmax(logits, dim=1)
        policy_nll = float((-(p * logp).sum(dim=1).mean()).item())
        value_mse = float((z - value).pow(2).mean().item())
        pred = logits.argmax(dim=1).numpy()
        target = p.argmax(dim=1).numpy()
        acc = float((pred == target).mean())
    return {
        "val_loss": policy_nll + value_mse,
        "val_value_mse": value_mse,
        "val_policy_nll": policy_nll,
        "val_policy_acc": acc,
    }
