"""Step 1 of docs/mechanics_and_ideas.md on the Python side: features from the extra inputs, the losses of the
guessing outputs, and board rotations.

polybot_core computes the raw numbers (rust/src/extras.rs):
- inputs: `extra_globals` [B, 16] (map type; the mover's score at the start of each of its last 5 turns, newest first;
  the opponent's score at those times, -1 before the two met; the part of the opponent's score the mover cannot
  explain from its seen units, territory, cities and buildings, 0 before they met) and `extra_planes` [B, 3, S*S] (a village is possible
  here; the enemy capital is possible here; seen resources nearby with no city seen within 2 tiles of them);
- labels: `label_globals` [B, 7] (the opponent's techs, cities, city levels, units, army value, stars, score),
  `label_planes` [B, 3, S*S] (under the fog: city kind, terrain, resource; -1 on explored tiles), `future` [B, 3]
  (score gap, cities and income at the start of the mover's turn 5 turns on) and `turn_start` [B].
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from polybot.encoding import _one_hot

HISTORY = 5
MAP_TYPES = 7  # 0 none, 1 dryland, 2 lakes, 3 continents, 4 archipelago, 5 water world, 6 pangea
EXTRA_TILE_CHANNELS = 3
EXTRA_GLOBAL_DIM = MAP_TYPES + 4 * HISTORY + 3 * (HISTORY - 1)

# label scales: the guessing outputs predict label / scale
OPP_SCALE = torch.tensor([20.0, 10.0, 30.0, 15.0, 60.0, 30.0, 5000.0])
FUTURE_SCALE = torch.tensor([2000.0, 10.0, 30.0])
FOG_HEADS = (5, 7, 10)  # city kind (none, village, enemy city, enemy capital, other), terrain, resource


def encode_extra(xg: torch.Tensor, xp: torch.Tensor, dtype=torch.float32) -> tuple[torch.Tensor, torch.Tensor]:
    """Raw extra inputs -> (tile features [B, 3, S, S], global features [B, EXTRA_GLOBAL_DIM])."""
    b, _, cells = xp.shape
    side = int(round(cells ** 0.5))
    p = xp.float()
    tiles = torch.stack([p[:, 0], p[:, 1], (p[:, 2] / 3.0).clamp(max=2.0)], dim=1).view(b, 3, side, side)
    g = xg.long()
    maps = _one_hot(g[:, :1], MAP_TYPES)[:, :, 0].float()
    mine, theirs = g[:, 1:1 + HISTORY].float(), g[:, 1 + HISTORY:1 + 2 * HISTORY].float()
    have, known = mine >= 0, theirs >= 0
    d_mine = torch.where(have[:, :-1] & have[:, 1:], (mine[:, :-1] - mine[:, 1:]) / 500.0, 0.0)
    d_theirs = torch.where(known[:, :-1] & known[:, 1:], (theirs[:, :-1] - theirs[:, 1:]) / 500.0, 0.0)
    hidden = torch.where(known, g[:, 1 + 2 * HISTORY:1 + 3 * HISTORY].float(), 0.0)
    d_hidden = torch.where(known[:, :-1] & known[:, 1:], (hidden[:, :-1] - hidden[:, 1:]) / 500.0, 0.0)
    feats = [maps, mine.clamp(min=0) / 5000.0, theirs.clamp(min=0) / 5000.0, known.float(), d_mine, d_theirs,
             hidden / 2000.0, d_hidden]
    return tiles.to(dtype), torch.cat([f.to(dtype) for f in feats], dim=1)


def aux_losses(aux: dict, label_globals, label_planes, future) -> dict:
    """Losses of the guessing outputs: the opponent's hidden numbers, what is under the fog, the next 5 turns."""
    dev = label_globals.device
    opp = F.smooth_l1_loss(aux["opp"].float(), label_globals.float() / OPP_SCALE.to(dev))
    fut = F.smooth_l1_loss(aux["future"].float(), future.float() / FUTURE_SCALE.to(dev))
    return {"opp": opp, "future": fut} | fog_losses(aux["fog"], label_planes)


def fog_losses(fog: torch.Tensor, label_planes: torch.Tensor) -> dict:
    """Cross-entropy of the fog output [B, sum(FOG_HEADS), S*S] on the unexplored tiles."""
    fog = fog.float()
    lab = label_planes.long()
    out, start = {}, 0
    for name, n, plane in zip(("fog_city", "fog_terrain", "fog_resource"), FOG_HEADS, range(3)):
        target = torch.where(lab[:, plane] >= 0, lab[:, plane].clamp(max=n - 1), -1)
        if (target >= 0).any():
            out[name] = F.cross_entropy(fog[:, start:start + n], target, ignore_index=-1)
        else:
            out[name] = fog.sum() * 0.0
        start += n
    return out


def map_batches(seed: int, batch: int, workers: int = 0, prefetch: int = 4):
    """Endless batches of fresh maps with scout fog (polybot_core.Maps), made on a background thread, as dicts of
    tensors: tiles, scalars, players, tech, globals, planes, label_planes."""
    import queue
    import threading

    import polybot_core as core

    gen = core.Maps(seed=seed, workers=workers)
    q: queue.Queue = queue.Queue(maxsize=prefetch)
    keys = ("tiles", "scalars", "players", "tech", "globals", "planes", "label_planes")

    def work():
        while True:
            q.put({k: torch.from_numpy(v) for k, v in zip(keys, gen.batch(batch))})

    threading.Thread(target=work, daemon=True).start()
    while True:
        yield q.get()


def rotation_map(side: int, k: int, device) -> torch.Tensor:
    """Old tile index -> new tile index when the board is turned by k quarter turns (as torch.rot90 on [.., y, x])."""
    grid = torch.arange(side * side, device=device).view(side, side)
    turned = torch.rot90(grid, k, dims=(0, 1)).flatten()  # turned[new] = old
    inv = torch.empty_like(turned)
    inv[turned] = torch.arange(side * side, device=device)
    return inv


TILE_INDEX_PLANES = (8, 22)  # ruling_city and unit_home hold tile indices


def rotate(b, k: int):
    """The batch `b` (a shards.Batch on any device) with the board turned by k quarter turns."""
    if k % 4 == 0:
        return b
    import dataclasses

    n, planes, cells = b.tiles.shape
    side = int(round(cells ** 0.5))
    inv = rotation_map(side, k, b.tiles.device)

    def turn(x):  # [B, P, S*S]
        return torch.rot90(x.view(x.shape[0], x.shape[1], side, side), k, dims=(2, 3)).reshape(x.shape)

    tiles = turn(b.tiles).clone()
    for p in TILE_INDEX_PLANES:
        v = tiles[:, p].long()
        ok = (v >= 0) & (v < cells)
        tiles[:, p] = torch.where(ok, inv[v.clamp(0, cells - 1)], v).to(tiles.dtype)
    moves = b.moves.clone()
    for col in (1, 2):
        v = moves[:, col]
        ok = (v >= 0) & (v < cells)
        moves[:, col] = torch.where(ok, inv[v.clamp(0, cells - 1)], v)
    extra = None
    if b.extra is not None:
        extra = dict(b.extra)
        for key in ("planes", "label_planes"):
            extra[key] = turn(extra[key])
    return dataclasses.replace(b, tiles=tiles, moves=moves, extra=extra)
