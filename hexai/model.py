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


class _ResBlock(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.c1 = nn.Conv2d(width, width, 3, padding=1, bias=False)
        self.b1 = nn.BatchNorm2d(width)
        self.c2 = nn.Conv2d(width, width, 3, padding=1, bias=False)
        self.b2 = nn.BatchNorm2d(width)

    def forward(self, x):
        y = F.relu(self.b1(self.c1(x)))
        return F.relu(x + self.b2(self.c2(y)))


class ResidualPolicyValueNet(nn.Module):
    """Residual network in the AlphaZero layout: a convolutional stem, `blocks`
    residual blocks, a policy head over the 121 cells and a tanh value head."""

    def __init__(self, in_channels: int, blocks: int = 4, width: int = 64, n: int = N):
        super().__init__()
        self.n = n
        self.stem = nn.Sequential(nn.Conv2d(in_channels, width, 3, padding=1, bias=False),
                                  nn.BatchNorm2d(width), nn.ReLU())
        self.blocks = nn.Sequential(*[_ResBlock(width) for _ in range(blocks)])
        self.p_head = nn.Sequential(nn.Conv2d(width, 2, 1, bias=False), nn.BatchNorm2d(2), nn.ReLU())
        self.p_fc = nn.Linear(2 * n * n, n * n)
        self.v_head = nn.Sequential(nn.Conv2d(width, 1, 1, bias=False), nn.BatchNorm2d(1), nn.ReLU())
        self.v_fc = nn.Sequential(nn.Linear(n * n, 64), nn.ReLU(), nn.Linear(64, 1), nn.Tanh())

    def forward(self, x):
        h = self.blocks(self.stem(x))
        policy = self.p_fc(self.p_head(h).flatten(1))
        value = self.v_fc(self.v_head(h).flatten(1)).squeeze(-1)
        return policy, value


# Architectures compared in the study. "plain" is the original three layer network.
ARCHS = {
    "plain-3x32": {"kind": "plain", "width": 32},
    "res-2x32": {"kind": "res", "blocks": 2, "width": 32},
    "res-4x64": {"kind": "res", "blocks": 4, "width": 64},
    "res-6x64": {"kind": "res", "blocks": 6, "width": 64},
}


def build_net(arch: str, mode: str):
    spec = ARCHS[arch]
    if spec["kind"] == "plain":
        return PolicyValueNet(channels_for(mode), width=spec["width"])
    return ResidualPolicyValueNet(channels_for(mode), blocks=spec["blocks"], width=spec["width"])


def n_params(net) -> int:
    return int(sum(p.numel() for p in net.parameters()))


def save_checkpoint(net, path, arch: str, mode: str, **meta):
    torch.save({"arch": arch, "mode": mode, "state_dict": net.state_dict(), "meta": meta}, path)


def load_checkpoint(path):
    """Return (net, mode, meta). Also reads the original bare state_dict format."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(ck, dict) and "state_dict" in ck:
        net = build_net(ck["arch"], ck["mode"])
        net.load_state_dict(ck["state_dict"])
        mode, meta = ck["mode"], ck.get("meta", {})
    else:
        net = PolicyValueNet(channels_for("basic"), width=32)
        net.load_state_dict(ck)
        mode, meta = "basic", {}
    net.eval()
    return net, mode, meta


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


# A 180 degree rotation moves the north edge to the south and the west edge to the
# east, so the 6-plane encoding must also swap those masks: planes are
# own, opponent, north, south, west, east.
_ROT_PLANES = {3: [0, 1, 2], 6: [0, 1, 3, 2, 5, 4]}


def rotate_sample(features: np.ndarray, pi: np.ndarray):
    """180-degree rotation, a symmetry of square Hex."""
    n = features.shape[-1]
    feat = np.rot90(features, 2, axes=(1, 2))[_ROT_PLANES[features.shape[0]]].copy()
    pi_r = np.rot90(pi.reshape(n, n), 2).reshape(-1).copy()
    return feat, pi_r


def train_net(net, features, pis, zs, game_ids, lr, epochs, batch_size, seed, weight_decay=1e-4, on_epoch=None,
              keep_best=True, max_steps_per_epoch=None, max_val=4000):
    """Train on positions. The last 15% of game ids are the validation set.

    With keep_best, the weights from the epoch with the lowest validation loss are
    restored at the end, so an overfit final epoch is never the one that is played.
    """
    import copy
    rng = np.random.default_rng(seed)
    games = np.unique(game_ids)
    cut = max(1, int(round(len(games) * 0.85)))
    train_games = games[:cut]
    is_train = np.isin(game_ids, train_games)
    train_idx = np.flatnonzero(is_train)
    val_idx = np.flatnonzero(~is_train)
    if max_val is not None and len(val_idx) > max_val:
        val_idx = val_idx[:max_val]
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=weight_decay)
    history = []
    best_loss, best_state = float("inf"), None
    net.train()
    for epoch in range(epochs):
        order = train_idx.copy()
        rng.shuffle(order)
        if max_steps_per_epoch is not None:
            order = order[: max_steps_per_epoch * batch_size]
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
        if keep_best and val["val_loss"] is not None and val["val_loss"] < best_loss:
            best_loss, best_state = val["val_loss"], copy.deepcopy(net.state_dict())
            row["best_so_far"] = True
        if on_epoch is not None:
            on_epoch(net, row)
        net.train()
    if keep_best and best_state is not None:
        net.load_state_dict(best_state)
    net.eval()
    return history


def _augment_batch(features, pis, zs, rng):
    """Rotate a random half of the batch by 180 degrees, swapping edge masks."""
    xs = np.array(features, dtype=np.float32, copy=True)
    ps = np.array(pis, dtype=np.float32, copy=True)
    flip = rng.random(len(zs)) < 0.5
    if flip.any():
        n = xs.shape[-1]
        rotated = xs[flip][:, :, ::-1, ::-1][:, _ROT_PLANES[xs.shape[1]]]
        xs[flip] = rotated
        ps[flip] = ps[flip][:, ::-1]
    return xs, ps, zs.astype(np.float32)


def _eval_loss(net, features, pis, zs):
    net.eval()
    if len(zs) == 0:
        return {"val_loss": None, "val_value_mse": None, "val_policy_nll": None, "val_policy_acc": None}
    p = torch.from_numpy(pis.astype(np.float32))
    z = torch.from_numpy(zs.astype(np.float32))
    with torch.inference_mode():
        outs = [net(torch.from_numpy(features[i:i + 2048].astype(np.float32))) for i in range(0, len(zs), 2048)]
        logits = torch.cat([o[0] for o in outs])
        value = torch.cat([o[1] for o in outs])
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
