"""Model features from the engine's view of the player to move.

The engine (`polytopia_sim.engine_fast`: `Batch.views` while playing, `replay_decisions` for recorded games) gives the
mover's fogged view as integers: `tiles` [B, 29, S*S] (planes named in `TILE_PLANES`, -1 where unknown), `scalars`
[B, 3] (viewer, turn, stars), `players` [B, 4, 4] (seat, tribe, relation, score; the mover first, then the players
it has met) and `tech` [B, W] (the mover's techs, -1 padded). Shards store exactly these, and `encode` turns them
into float features on the GPU, so the same code serves training, matches and self-play.

Everything is relative to the mover: owners become "mine" or "an opponent's", so one network plays every seat.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

TILE_PLANES = (
    "explored", "terrain", "climate", "resource", "improvement", "improvement_level", "owner", "capital_of",
    "ruling_city", "road", "route", "effects", "ruin_hint", "unit_kind", "unit_owner", "unit_health", "unit_veteran",
    "unit_effects", "unit_passenger", "unit_moved", "unit_attacked", "unit_kills", "unit_home", "city_population",
    "city_connected", "city_progress", "city_wall", "city_parks", "city_super_units",
)
P = {name: i for i, name in enumerate(TILE_PLANES)}

# one-hot vocabularies (values at or above the size share the last slot; -1, unknown, is all zeros)
TERRAIN, CLIMATE, RESOURCE, IMPROVEMENT, UNIT_KIND, PASSENGER = 7, 18, 10, 64, 64, 40
TRIBES, TECHS = 18, 64

TILE_CHANNELS = (1 + TERRAIN + CLIMATE + RESOURCE + IMPROVEMENT + 1 + 2 + 2 + 2 + 8 + 1 + UNIT_KIND + 2 + 1 + 1 + 9
                 + PASSENGER + 2 + 1 + 1 + 1 + 1 + 1 + 1 + 1 + 1)
GLOBAL_DIM = 3 + TRIBES + TRIBES + 1 + 3 + TECHS


def _one_hot(v: torch.Tensor, n: int) -> torch.Tensor:
    """[B, H*W] ints -> [B, n, H*W]; -1 gives all zeros, values >= n the last slot."""
    idx = (v.long() + 1).clamp(0, n)  # compared, not F.one_hot, which checks the range and so waits on the GPU
    return idx[:, None, :] == torch.arange(1, n + 1, device=v.device)[None, :, None]


def _bits(v: torch.Tensor, n: int) -> torch.Tensor:
    v = v.long().clamp(min=0)
    return torch.stack([(v >> k) & 1 for k in range(n)], dim=1)


def encode(tiles: torch.Tensor, scalars: torch.Tensor, players: torch.Tensor, tech: torch.Tensor,
           rating: torch.Tensor | None = None, dtype=torch.float32) -> tuple[torch.Tensor, torch.Tensor]:
    """Raw view tensors (on any device) -> (tile features [B, TILE_CHANNELS, S, S], globals [B, GLOBAL_DIM (+1)])."""
    b, _, cells = tiles.shape
    side = int(round(cells ** 0.5))
    t = tiles.long()
    me = scalars[:, 0].long()[:, None]  # [B, 1]

    def plane(name):
        return t[:, P[name]]

    def is_mine(v):
        return (v == me) & (v > 0)

    def is_theirs(v):
        return (v != me) & (v > 0)

    def num(v, scale):
        return v.clamp(min=0).float()[:, None] / scale

    owner, cap, unit_owner = plane("owner"), plane("capital_of"), plane("unit_owner")
    feats = [
        plane("explored").clamp(min=0)[:, None],
        _one_hot(plane("terrain"), TERRAIN),
        _one_hot(plane("climate"), CLIMATE),
        _one_hot(plane("resource"), RESOURCE),
        _one_hot(plane("improvement"), IMPROVEMENT),
        num(plane("improvement_level"), 5.0),
        is_mine(owner)[:, None], is_theirs(owner)[:, None],
        is_mine(cap)[:, None], is_theirs(cap)[:, None],
        (plane("road") > 0)[:, None], (plane("route") > 0)[:, None],
        _bits(plane("effects"), 8),
        plane("ruin_hint").clamp(min=0)[:, None],
        _one_hot(torch.where(plane("unit_owner") > 0, plane("unit_kind"), -1), UNIT_KIND),
        is_mine(unit_owner)[:, None], is_theirs(unit_owner)[:, None],
        num(plane("unit_health"), 10.0),
        (plane("unit_veteran") > 0)[:, None],
        _bits(plane("unit_effects"), 9),
        _one_hot(torch.where(plane("unit_passenger") > 0, plane("unit_passenger"), -1), PASSENGER),
        (plane("unit_moved") > 0)[:, None], (plane("unit_attacked") > 0)[:, None],
        num(plane("unit_kills"), 5.0),
        num(plane("city_population"), 5.0),
        (plane("city_connected") > 0)[:, None],
        plane("city_progress").float()[:, None] / 5.0,
        (plane("city_wall") > 0)[:, None],
        num(plane("city_parks"), 1.0),
        num(plane("city_super_units"), 1.0),
        torch.ones(b, 1, cells, device=tiles.device),  # on the board (the convolutions pad with zeros)
    ]
    x = torch.cat([f.to(dtype) for f in feats], dim=1).view(b, -1, side, side)

    turn = scalars[:, 1].float().clamp(min=0)
    stars = scalars[:, 2].float().clamp(min=0)
    pl = players.long()
    my_tribe, opp_tribe = pl[:, 0, 1], pl[:, 1, 1]
    met = (pl[:, 1, 0] > 0).float()
    my_score = pl[:, 0, 3].float().clamp(min=0) / 5000.0
    opp_score = pl[:, 1, 3].float().clamp(min=0) / 5000.0 * met
    known = torch.zeros(b, TECHS + 1, device=tiles.device)
    known.scatter_(1, (tech.long() + 1).clamp(0, TECHS), 1.0)
    g = [
        (turn / 30.0)[:, None], (stars / 20.0).clamp(max=5.0)[:, None], torch.log1p(stars)[:, None] / 4.0,
        _one_hot(my_tribe[:, None], TRIBES)[:, :, 0].float(),
        _one_hot(torch.where(met > 0, opp_tribe, -1)[:, None], TRIBES)[:, :, 0].float(),
        met[:, None], my_score[:, None], opp_score[:, None], (my_score - opp_score)[:, None],
        known[:, 1:],
    ]
    if rating is not None:
        g.append(rating.float()[:, None])
    return x, torch.cat([v.to(dtype) for v in g], dim=1)


def dims(extras: int = 0, rating: bool = False) -> tuple[int, int]:
    """(tile channels, global dim) of the network's input; `extras` is the version of the extra inputs (0 none, 1
    step 1, 2 steps 1 and 2)."""
    from polybot.extras import extra_dims

    et, eg = extra_dims(int(extras))
    return TILE_CHANNELS + et, GLOBAL_DIM + eg + int(rating)


def features(tiles, scalars, players, tech, rating=None, xg=None, xp=None, dtype=torch.float32, version: int = 1):
    """`encode`, plus the extra inputs of `version` (polybot.extras) when `xg` and `xp` are given."""
    x, g = encode(tiles, scalars, players, tech, rating, dtype)
    if xg is None:
        return x, g
    from polybot.extras import encode_extra

    ex, eg = encode_extra(xg, xp, dtype, int(version))
    return torch.cat([x, ex.to(x.dtype)], dim=1), torch.cat([g, eg.to(g.dtype)], dim=1)
