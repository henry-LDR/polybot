"""Policy/value network: a residual CNN over the board that scores each legal move.

Design (validated by polytopia-ai, see docs/plan.md):
- trunk: conv stem + residual blocks; every other block adds a global-pooling bias (KataGo style), so one set of
  weights serves any board size;
- policy: one logit per legal move, read from the trunk at the move's source and target tiles plus embeddings of the
  move's kind and option; softmax over the position's legal list only;
- value: P(the player to move wins).

Moves arrive as a flat int tensor [M, 6] (kind, source tile, target tile, option, opponent, price; -1 = not used)
with `move_pos` [M] saying which position in the batch each move belongs to.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

MOVE_FIELDS = ("kind", "source", "target", "option", "opponent", "price")


@dataclass
class ModelConfig:
    tile_channels: int  # input feature planes per tile
    global_dim: int  # input global features (rating included when conditioning)
    channels: int = 96
    blocks: int = 6
    kinds: int = 64  # vocabulary of move kinds
    options: int = 256  # vocabulary of the option field, clamped
    opponents: int = 16


class GlobalPoolBias(nn.Module):
    """Mean and max over the board, mapped to a per-channel bias."""

    def __init__(self, c: int):
        super().__init__()
        self.fc = nn.Linear(2 * c, c)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pooled = torch.cat([x.mean(dim=(2, 3)), x.amax(dim=(2, 3))], dim=1)
        return x + self.fc(pooled)[:, :, None, None]


class ResBlock(nn.Module):
    def __init__(self, c: int, global_pool: bool):
        super().__init__()
        self.bn1, self.conv1 = nn.BatchNorm2d(c), nn.Conv2d(c, c, 3, padding=1, bias=False)
        self.bn2, self.conv2 = nn.BatchNorm2d(c), nn.Conv2d(c, c, 3, padding=1, bias=False)
        self.gp = GlobalPoolBias(c) if global_pool else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.conv1(F.relu(self.bn1(x)))
        if self.gp is not None:
            y = self.gp(y)
        y = self.conv2(F.relu(self.bn2(y)))
        return x + y


class PolicyValueNet(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        c = cfg.channels
        self.stem = nn.Conv2d(cfg.tile_channels, c, 3, padding=1)
        self.global_in = nn.Linear(cfg.global_dim, c)
        self.blocks = nn.ModuleList(ResBlock(c, global_pool=(i % 2 == 1)) for i in range(cfg.blocks))
        self.trunk_norm = nn.BatchNorm2d(c)
        # policy head
        self.kind_emb = nn.Embedding(cfg.kinds, c)
        self.option_emb = nn.Embedding(cfg.options, c)
        self.opp_emb = nn.Embedding(cfg.opponents, c)
        self.no_tile = nn.Parameter(torch.zeros(c))  # stands in for "no source/target tile"
        self.policy_mlp = nn.Sequential(nn.Linear(4 * c, c), nn.ReLU(), nn.Linear(c, 1))
        # value head
        self.value_mlp = nn.Sequential(nn.Linear(2 * c, c), nn.ReLU(), nn.Linear(c, 1))

    def trunk(self, tiles: torch.Tensor, globals_: torch.Tensor) -> torch.Tensor:
        x = self.stem(tiles) + self.global_in(globals_)[:, :, None, None]
        for b in self.blocks:
            x = b(x)
        return F.relu(self.trunk_norm(x))

    def forward(self, tiles, globals_, moves, move_pos):
        """Returns (move_logits [M], value_logit [B])."""
        x = self.trunk(tiles, globals_)
        b, c, h, w = x.shape
        flat = x.flatten(2).transpose(1, 2)  # [B, H*W, C]
        pooled = torch.cat([x.mean(dim=(2, 3)), x.amax(dim=(2, 3))], dim=1)

        def at(tile_col: torch.Tensor) -> torch.Tensor:
            valid = (tile_col >= 0) & (tile_col < h * w)
            feat = flat[move_pos, tile_col.clamp(0, h * w - 1)]
            return torch.where(valid[:, None], feat, self.no_tile.to(feat.dtype).expand_as(feat))

        kind = moves[:, 0].clamp(0, self.cfg.kinds - 1)
        option = (moves[:, 3] + 1).clamp(0, self.cfg.options - 1)
        opp = (moves[:, 4] + 1).clamp(0, self.cfg.opponents - 1)
        move_feat = torch.cat(
            [at(moves[:, 1]), at(moves[:, 2]), self.kind_emb(kind) + self.option_emb(option) + self.opp_emb(opp),
             self.global_to_move(pooled, move_pos, c)],
            dim=1,
        )
        logits = self.policy_mlp(move_feat).squeeze(1)
        value = self.value_mlp(pooled).squeeze(1)
        return logits, value

    @staticmethod
    def global_to_move(pooled: torch.Tensor, move_pos: torch.Tensor, c: int) -> torch.Tensor:
        return pooled[move_pos, :c]  # the board's mean features, per move


def segment_log_softmax(logits: torch.Tensor, move_pos: torch.Tensor, n_pos: int) -> torch.Tensor:
    """log-softmax of each move's logit within its own position's legal list."""
    logits = logits.float()
    seg_max = torch.full((n_pos,), float("-inf"), device=logits.device).scatter_reduce(
        0, move_pos, logits, reduce="amax", include_self=True)
    shifted = logits - seg_max[move_pos]
    seg_sum = torch.zeros(n_pos, device=logits.device).index_add(0, move_pos, shifted.exp())
    return shifted - seg_sum.log()[move_pos]


def losses(logits, value, move_pos, target_flat, outcome, n_pos):
    """Imitation loss (NLL of the chosen move), value loss (BCE against the game result) and top-1 accuracy."""
    logp = segment_log_softmax(logits, move_pos, n_pos)
    policy_nll = -logp[target_flat].mean()
    value_bce = F.binary_cross_entropy_with_logits(value.float(), outcome.float())
    with torch.no_grad():
        seg_best = torch.full((n_pos,), float("-inf"), device=logits.device).scatter_reduce(
            0, move_pos, logits.float(), reduce="amax", include_self=True)
        acc = (logits.float()[target_flat] >= seg_best).float().mean()
    return policy_nll, value_bce, acc
