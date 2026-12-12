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
# step 1 (version 1): the first STEP1_* raw values; step 2 (version 2) adds the rest (rust/src/extras.rs)
STEP1_GLOBALS, STEP1_PLANES = 1 + 3 * HISTORY, 3
STEP2_GLOBALS, STEP2_PLANES = 5, 13
EXTRA_TILE_CHANNELS = 3  # version 1
EXTRA_GLOBAL_DIM = MAP_TYPES + 4 * HISTORY + 3 * (HISTORY - 1)  # version 1
STEP2_GLOBAL_SCALE = (20.0, 30.0, 10.0, 15.0, 10.0)  # income, stars after income, cities, units, free unit slots
# population to level up, free unit slots, siege, my defence bonus, enemy defence bonus, attack, defence, movement,
# range, maximum health, enemies a turn ago, enemies two turns ago, 1 + travel cost from my nearest unit (0: none)
STEP2_PLANE_SCALE = (5.0, 3.0, 1.0, 10.0, 10.0, 25.0, 25.0, 3.0, 3.0, 200.0, 1.0, 1.0, 10.0)  # unit stats in tenths
# step 3 (version 3, rust/src/effects.rs): enemies that could hit the tile next turn, the strongest of them, my units
# that could hit it this turn, enemy zone of control, enemy sight, 1 + travel cost from the nearest enemy unit
STEP3_PLANES = 6
STEP3_PLANE_SCALE = (2.0, 25.0, 2.0, 1.0, 1.0, 10.0)
# move effects, as extra columns of each move after the first MOVE_FIELDS: change in stars, income, my score, the
# opponent's score; enemy units killed, my units lost; damage dealt and taken; tiles explored; change in my cities,
# their population, their levels; enemies that could hit the moved unit's tile next turn
MOVE_FIELDS, EFFECTS = 6, 13
EFFECT_SCALE = (10.0, 5.0, 100.0, 100.0, 1.0, 1.0, 50.0, 50.0, 5.0, 1.0, 2.0, 1.0, 2.0)


def extra_dims(version: int) -> tuple[int, int]:
    """(tile channels, global features) the extra inputs of `version` add (0: none, 1: step 1, 2: steps 1 and 2)."""
    if version <= 0:
        return 0, 0
    tiles, globals_ = EXTRA_TILE_CHANNELS, EXTRA_GLOBAL_DIM
    if version >= 2:
        tiles, globals_ = tiles + STEP2_PLANES, globals_ + STEP2_GLOBALS
    if version >= 3:
        tiles += STEP3_PLANES
    return tiles, globals_


def encode_effects(moves: torch.Tensor) -> torch.Tensor:
    """The move-effect columns of `moves` ([M, MOVE_FIELDS + EFFECTS]) as features [M, EFFECTS]."""
    if moves.shape[1] < MOVE_FIELDS + EFFECTS:
        raise ValueError("this network needs each move's effects: make the stream or pool with effects (step 3)")
    fx = moves[:, MOVE_FIELDS:MOVE_FIELDS + EFFECTS].float()
    return (fx / _const("effect", EFFECT_SCALE, moves.device)).clamp(-4.0, 4.0)

# label scales: the guessing outputs predict label / scale
_CONSTS: dict = {}


def _const(name: str, values, device) -> torch.Tensor:
    """A constant tensor, made once per device (making one from a list each call copies it to the GPU and waits)."""
    key = (name, str(device))
    if key not in _CONSTS:
        _CONSTS[key] = torch.tensor(values, device=device)
    return _CONSTS[key]


OPP_SCALE = torch.tensor([20.0, 10.0, 30.0, 15.0, 60.0, 30.0, 5000.0])
FUTURE_SCALE = torch.tensor([2000.0, 10.0, 30.0])
FOG_HEADS = (5, 7, 10)  # city kind (none, village, enemy city, enemy capital, other), terrain, resource


def encode_extra(xg: torch.Tensor, xp: torch.Tensor, dtype=torch.float32, version: int = 1
                 ) -> tuple[torch.Tensor, torch.Tensor]:
    """Raw extra inputs -> (tile features [B, C, S, S], global features [B, G]), (C, G) = extra_dims(version)."""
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
    if version >= 2:
        s2 = xg[:, STEP1_GLOBALS:STEP1_GLOBALS + STEP2_GLOBALS].float().clamp(min=0)
        feats.append(s2 / _const("step2_global", STEP2_GLOBAL_SCALE, xg.device))
        p2 = p[:, STEP1_PLANES:STEP1_PLANES + STEP2_PLANES].clamp(min=0)
        p2 = p2 / _const("step2_plane", STEP2_PLANE_SCALE, xp.device)[None, :, None]
        tiles = torch.cat([tiles, p2.view(b, STEP2_PLANES, side, side)], dim=1)
    if version >= 3:
        s = STEP1_PLANES + STEP2_PLANES
        p3 = p[:, s:s + STEP3_PLANES].clamp(min=0) / _const("step3_plane", STEP3_PLANE_SCALE, xp.device)[None, :, None]
        tiles = torch.cat([tiles, p3.view(b, STEP3_PLANES, side, side)], dim=1)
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


def rotate(b, k):
    """The batch `b` (a shards.Batch on any device) with the board turned by `k` quarter turns: one int for the whole
    batch, or one per position (a tensor [B]). Train with one per position: a batch turned as a whole has statistics
    that depend on the turn, so batch norm's running statistics, which playing uses, fit none of the four turns (the
    first step-1 run played far worse than it trained because of this)."""
    import dataclasses

    n, planes, cells = b.tiles.shape
    dev = b.tiles.device
    ks = (k.to(dev).long() if torch.is_tensor(k) else torch.full((n,), int(k), device=dev, dtype=torch.long)) % 4
    if not bool((ks != 0).any()):
        return b
    side = int(round(cells ** 0.5))
    inv = torch.stack([rotation_map(side, j, dev) for j in range(4)])  # [turn, old tile] -> new tile
    grid = torch.arange(cells, device=dev).view(side, side)
    src = torch.stack([torch.rot90(grid, j, dims=(0, 1)).flatten() for j in range(4)])[ks]  # [B, new tile] -> old

    def turn(x):  # [B, P, S*S], each position by its own turn (as torch.rot90 on [.., y, x])
        return torch.gather(x, 2, src[:, None, :].expand(-1, x.shape[1], -1))

    tiles = turn(b.tiles)
    for p in TILE_INDEX_PLANES:
        v = tiles[:, p].long()
        ok = (v >= 0) & (v < cells)
        tiles[:, p] = torch.where(ok, inv[ks[:, None].expand_as(v), v.clamp(0, cells - 1)], v).to(tiles.dtype)
    moves = b.moves.clone()
    km = ks[b.move_pos.long()]
    for col in (1, 2):
        v = moves[:, col]
        ok = (v >= 0) & (v < cells)
        moves[:, col] = torch.where(ok, inv[km, v.clamp(0, cells - 1)], v)
    extra = None
    if b.extra is not None:
        extra = dict(b.extra)
        for key in ("planes", "label_planes"):
            extra[key] = turn(extra[key])
    return dataclasses.replace(b, tiles=tiles, moves=moves, extra=extra)
