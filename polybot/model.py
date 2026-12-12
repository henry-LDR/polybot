"""Policy/value network: a residual CNN over the board that scores each legal move.

Design (validated by polytopia-ai, see docs/plan.md):
- trunk: conv stem + residual blocks; every other block adds a global-pooling bias (KataGo style), so one set of
  weights serves any board size;
- policy: one logit per legal move, read from the trunk at the move's source and target tiles plus embeddings of the
  move's kind and option; softmax over the position's legal list only;
- value: P(the player to move wins);
- optional attention layers over the tiles (`attention` > 0): each one lets every tile look at every other tile, with
  a learned bonus for each offset between two tiles, so the network can relate distant parts of the board.

Moves arrive as a flat int tensor [M, 6] (kind, source tile, target tile, option, opponent, price; -1 = not used)
with `move_pos` [M] saying which position in the batch each move belongs to.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

MOVE_FIELDS = ("kind", "source", "target", "option", "opponent", "price")
AUX_OPP, AUX_FUTURE, AUX_FOG = 7, 3, 5 + 7 + 10  # sizes of the guessing outputs (polybot.extras)


@dataclass
class ModelConfig:
    tile_channels: int  # input feature planes per tile
    global_dim: int  # input global features (rating included when conditioning)
    channels: int = 96
    blocks: int = 6
    kinds: int = 64  # vocabulary of move kinds
    options: int = 256  # vocabulary of the option field, clamped
    opponents: int = 16
    attention: int = 0  # attention layers over the tiles, spread evenly between the residual blocks
    heads: int = 4
    extras: int = 0  # extra inputs (counted in tile_channels and global_dim) and guessing outputs: 0 none, 1 step 1,
    # 2 steps 1 and 2 (which also gives the policy each move's price), 3 steps 1-3 (and each move's effects, as extra
    # columns of the moves); True from older checkpoints means 1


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


class TileAttention(nn.Module):
    """Pre-norm self-attention over the board's tiles plus a small MLP, both residual. A learned bias per head for
    each (dy, dx) offset between two tiles stands in for position, so one set of weights serves any board up to
    MAX_SIDE. The output projections start at zero: a new layer begins as the identity and leaves the CNN unchanged."""

    MAX_SIDE = 32

    def __init__(self, c: int, heads: int, mlp: int = 2):
        super().__init__()
        assert c % heads == 0
        self.heads = heads
        self.norm1, self.qkv, self.proj = nn.LayerNorm(c), nn.Linear(c, 3 * c), nn.Linear(c, c)
        self.norm2 = nn.LayerNorm(c)
        self.mlp = nn.Sequential(nn.Linear(c, mlp * c), nn.GELU(), nn.Linear(mlp * c, c))
        self.rel = nn.Parameter(torch.zeros(heads, (2 * self.MAX_SIDE - 1) ** 2))
        for lin in (self.proj, self.mlp[2]):
            nn.init.zeros_(lin.weight)
            nn.init.zeros_(lin.bias)
        self._index: dict = {}

    def rel_index(self, h: int, w: int, device) -> torch.Tensor:
        key = (h, w, str(device))
        if key not in self._index:
            ys, xs = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
            ys, xs = ys.flatten(), xs.flatten()
            span = 2 * self.MAX_SIDE - 1
            dy = ys[:, None] - ys[None, :] + self.MAX_SIDE - 1
            dx = xs[:, None] - xs[None, :] + self.MAX_SIDE - 1
            self._index[key] = (dy * span + dx).to(device)
        return self._index[key]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        n = h * w
        t = x.flatten(2).transpose(1, 2)  # [B, N, C]
        q, k, v = self.qkv(self.norm1(t)).view(b, n, 3, self.heads, c // self.heads).permute(2, 0, 3, 1, 4)
        bias = self.rel[:, self.rel_index(h, w, x.device)].to(q.dtype)  # [heads, N, N]
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=bias.unsqueeze(0))
        t = t + self.proj(o.transpose(1, 2).reshape(b, n, c))
        t = t + self.mlp(self.norm2(t))
        return t.transpose(1, 2).reshape(b, c, h, w)


def attention_after(blocks: int, layers: int) -> list[int]:
    """Indices of the residual blocks followed by an attention layer: evenly spaced, the last after the last block
    (9 blocks, 3 layers: after blocks 3, 6 and 9)."""
    if layers <= 0:
        return []
    return sorted({round(blocks * (i + 1) / layers) - 1 for i in range(layers)})


def bucket(b: int) -> int:
    """The batch size a compiled trunk runs at for `b` positions: a power of two up to 256, then a multiple of 256."""
    if b <= 256:
        return max(64, 1 << (b - 1).bit_length())
    return -(-b // 256) * 256


class PolicyValueNet(nn.Module):
    _fast = None  # the compiled trunk, after fast()
    _fast_raw = None  # the compiled input encoding and trunk, after fast()

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        c = cfg.channels
        self.stem = nn.Conv2d(cfg.tile_channels, c, 3, padding=1)
        self.global_in = nn.Linear(cfg.global_dim, c)
        self.blocks = nn.ModuleList(ResBlock(c, global_pool=(i % 2 == 1)) for i in range(cfg.blocks))
        self.attn_after = attention_after(cfg.blocks, cfg.attention)
        self.attn = nn.ModuleList(TileAttention(c, cfg.heads) for _ in self.attn_after)
        self.trunk_norm = nn.BatchNorm2d(c)
        # policy head
        self.kind_emb = nn.Embedding(cfg.kinds, c)
        self.option_emb = nn.Embedding(cfg.options, c)
        self.opp_emb = nn.Embedding(cfg.opponents, c)
        self.no_tile = nn.Parameter(torch.zeros(c))  # stands in for "no source/target tile"
        if cfg.extras >= 2:  # each move's price in stars (item 17), and whether it has one
            self.price_fc = nn.Linear(2, c)
            nn.init.zeros_(self.price_fc.weight)  # starts as a no-op, so a network grown from step 1 plays the same
            nn.init.zeros_(self.price_fc.bias)
        if cfg.extras >= 3:  # what each move does (item 26; polybot.extras.encode_effects), also starting as a no-op
            from polybot.extras import EFFECTS

            self.effect_fc = nn.Linear(EFFECTS, c)
            nn.init.zeros_(self.effect_fc.weight)
            nn.init.zeros_(self.effect_fc.bias)
        self.policy_mlp = nn.Sequential(nn.Linear(4 * c, c), nn.ReLU(), nn.Linear(c, 1))
        # value head
        self.value_mlp = nn.Sequential(nn.Linear(2 * c, c), nn.ReLU(), nn.Linear(c, 1))
        if cfg.extras:  # guessing outputs (polybot.extras): opponent's hidden numbers, the next 5 turns, the fog
            self.aux_opp = nn.Sequential(nn.Linear(2 * c, c), nn.ReLU(), nn.Linear(c, AUX_OPP))
            self.aux_future = nn.Sequential(nn.Linear(2 * c, c), nn.ReLU(), nn.Linear(c, AUX_FUTURE))
            self.aux_fog = nn.Sequential(nn.Conv2d(c, c, 1), nn.ReLU(), nn.Conv2d(c, AUX_FOG, 1))

    def fast(self) -> "PolicyValueNet":
        """Run the trunk compiled (torch.compile; needs a GPU with Triton, as on Linux) on channels-last weights, with
        each batch padded to a size from `bucket`, so that only a few shapes are ever compiled. The weights and the
        outputs are unchanged (batch norm is in eval mode wherever this is used, so padding cannot affect the rest).
        `raw_forward` also compiles the input encoding with the trunk, so it runs as a few fused kernels rather than
        dozens of small ones, and the full-size float input planes are never written out."""
        import torch._dynamo.config as dynamo
        for limit in ("recompile_limit", "cache_size_limit"):  # one per bucket, with and without grad, per network
            if hasattr(dynamo, limit):
                setattr(dynamo, limit, max(256, getattr(dynamo, limit)))
        self.to(memory_format=torch.channels_last)
        self._fast = torch.compile(self._trunk, dynamic=False)
        self._fast_raw = torch.compile(self._raw_trunk, dynamic=False)
        return self

    def _raw_trunk(self, tiles, scalars, players, tech, rating, xg, xp) -> torch.Tensor:
        from polybot.encoding import features

        x, g = features(tiles, scalars, players, tech, rating, xg, xp, version=self.cfg.extras)
        return self._trunk(x.contiguous(memory_format=torch.channels_last) if self._fast_raw is not None else x, g)

    def raw_trunk(self, raw: tuple) -> torch.Tensor:
        """The trunk's output from the raw views (tiles, scalars, players, tech, rating, xg, xp), as
        `trunk(*features(...))` gives it; compiled after `fast`, at the batch sizes of `bucket`."""
        if self._fast_raw is None:
            return self._raw_trunk(*raw)
        b = raw[0].shape[0]
        size = bucket(b)
        if size != b:
            raw = tuple(None if a is None else torch.cat([a, a.new_zeros((size - b,) + tuple(a.shape[1:]))])
                        for a in raw)
        return self._fast_raw(*raw)[:b]

    def raw_forward(self, raw: tuple, moves, move_pos, aux: bool = False):
        """`forward` from the raw views (see `raw_trunk`) rather than from the encoded inputs."""
        return self.heads(self.raw_trunk(raw), moves, move_pos, aux)

    def trunk(self, tiles: torch.Tensor, globals_: torch.Tensor) -> torch.Tensor:
        if self._fast is None:
            return self._trunk(tiles, globals_)
        b = tiles.shape[0]
        size = bucket(b)
        if size != b:
            tiles = torch.cat([tiles, tiles.new_zeros((size - b,) + tuple(tiles.shape[1:]))])
            globals_ = torch.cat([globals_, globals_.new_zeros((size - b,) + tuple(globals_.shape[1:]))])
        return self._fast(tiles.contiguous(memory_format=torch.channels_last), globals_)[:b]

    def _trunk(self, tiles: torch.Tensor, globals_: torch.Tensor) -> torch.Tensor:
        x = self.stem(tiles) + self.global_in(globals_)[:, :, None, None]
        layer = {after: i for i, after in enumerate(self.attn_after)}
        for i, b in enumerate(self.blocks):
            x = b(x)
            if i in layer:
                x = self.attn[layer[i]](x)
        return F.relu(self.trunk_norm(x))

    def value_only(self, tiles, globals_):
        """The value logit alone: [B]."""
        x = self.trunk(tiles, globals_)
        return self.value_mlp(torch.cat([x.mean(dim=(2, 3)), x.amax(dim=(2, 3))], dim=1)).squeeze(1)

    def fog(self, tiles, globals_):
        """The fog output alone: [B, AUX_FOG, S*S]."""
        return self.aux_fog(self.trunk(tiles, globals_)).flatten(2)

    def forward(self, tiles, globals_, moves, move_pos, aux: bool = False):
        """Returns (move_logits [M], value_logit [B]), and with `aux` also the guessing outputs as a dict."""
        return self.heads(self.trunk(tiles, globals_), moves, move_pos, aux)

    def heads(self, x, moves, move_pos, aux: bool = False):
        """The policy and value outputs (and with `aux` the guessing outputs) from the trunk's output `x`."""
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
        what = self.kind_emb(kind) + self.option_emb(option) + self.opp_emb(opp)
        if self.cfg.extras >= 2:
            price = moves[:, 5]
            what = what + self.price_fc(torch.stack([price.clamp(min=0) / 10.0, (price >= 0).float()], 1).to(what.dtype))
        if self.cfg.extras >= 3:
            from polybot.extras import encode_effects

            what = what + self.effect_fc(encode_effects(moves).to(what.dtype))
        move_feat = torch.cat(
            [at(moves[:, 1]), at(moves[:, 2]), what,
             self.global_to_move(pooled, move_pos, c)],
            dim=1,
        )
        logits = self.policy_mlp(move_feat).squeeze(1)
        value = self.value_mlp(pooled).squeeze(1)
        if aux:
            return logits, value, {"opp": self.aux_opp(pooled), "future": self.aux_future(pooled),
                                   "fog": self.aux_fog(x).flatten(2)}
        return logits, value

    @staticmethod
    def global_to_move(pooled: torch.Tensor, move_pos: torch.Tensor, c: int) -> torch.Tensor:
        return pooled[move_pos, :c]  # the board's mean features, per move


def load_partial(model: nn.Module, state: dict) -> list[str]:
    """Load `state` into `model` where shapes allow: equal tensors are copied; an input layer that grew (the stem and
    global_in, when inputs were added) gets the old weights in its first columns and zeros in the new ones. Returns
    the names left as they were (new outputs, for instance)."""
    own = model.state_dict()
    skipped = []
    for k, v in own.items():
        w = state.get(k)
        if w is None:
            skipped.append(k)
        elif w.shape == v.shape:
            own[k] = w
        elif w.dim() == v.dim() and w.shape[0] == v.shape[0] and all(a <= b for a, b in zip(w.shape, v.shape)):
            grown = torch.zeros_like(v)
            grown[tuple(slice(0, n) for n in w.shape)] = w
            own[k] = grown
        else:
            skipped.append(k)
    model.load_state_dict(own)
    return skipped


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
