"""Training shards: one .npz file holds N decisions (positions) and their legal moves.

Arrays in a shard:
- tiles      float16 [N, C, S, S]  tile feature planes of the mover's fogged view (encoding: polybot/encoding.py)
- globals    float32 [N, G]        global features of the mover (stars, turn, techs, ...)
- rating     float32 [N]           the mover's player rating (Elo scale; 1500 for AI and unrated players)
- moves      int32   [M, 6]        every position's legal moves, concatenated: kind, source, target, option, opponent, price
- offsets    int64   [N + 1]       position i's moves are moves[offsets[i]:offsets[i + 1]]
- target     int32   [N]           index, within the position's own legal list, of the move that was played
- outcome    float32 [N]           1 if the mover won the game, 0 if they lost
- game       int64   [N]           row number of the game in data/labels/game_skill_tiers.csv
- turn       int16   [N]           game turn of the decision

Shards are streamed: a few at a time are loaded, shuffled together and cut into batches, so the whole dataset never
has to fit in memory.
"""
from __future__ import annotations

import glob
import random
from dataclasses import dataclass
from typing import Iterator

import numpy as np
import torch

RATING_MEAN, RATING_SCALE = 1500.0, 400.0
KEYS = ("tiles", "globals", "rating", "moves", "offsets", "target", "outcome", "game", "turn")


def save_shard(path: str, **arrays) -> None:
    missing = [k for k in KEYS if k not in arrays]
    if missing:
        raise ValueError(f"shard is missing {missing}")
    np.savez(path, **{k: arrays[k] for k in KEYS})


@dataclass
class Batch:
    tiles: torch.Tensor  # [B, C, S, S]
    globals_: torch.Tensor  # [B, G (+1 if rating-conditioned)]
    moves: torch.Tensor  # [M, 6]
    move_pos: torch.Tensor  # [M]
    target_flat: torch.Tensor  # [B] index into the flat move list
    outcome: torch.Tensor  # [B]

    def to(self, device) -> "Batch":
        return Batch(*(t.to(device, non_blocking=True) for t in
                       (self.tiles, self.globals_, self.moves, self.move_pos, self.target_flat, self.outcome)))


def _make_batch(sh: dict, idx: np.ndarray, rating_conditioned: bool) -> Batch:
    off = sh["offsets"]
    starts, ends = off[idx], off[idx + 1]
    counts = ends - starts
    move_rows = np.concatenate([np.arange(s, e) for s, e in zip(starts, ends)])
    move_pos = np.repeat(np.arange(len(idx)), counts)
    flat_start = np.concatenate([[0], np.cumsum(counts)[:-1]])
    target_flat = flat_start + sh["target"][idx]
    g = sh["globals"][idx].astype(np.float32)
    if rating_conditioned:
        r = (sh["rating"][idx].astype(np.float32) - RATING_MEAN) / RATING_SCALE
        g = np.concatenate([g, r[:, None]], axis=1)
    return Batch(
        tiles=torch.from_numpy(sh["tiles"][idx].astype(np.float32)),
        globals_=torch.from_numpy(g),
        moves=torch.from_numpy(sh["moves"][move_rows].astype(np.int64)),
        move_pos=torch.from_numpy(move_pos.astype(np.int64)),
        target_flat=torch.from_numpy(target_flat.astype(np.int64)),
        outcome=torch.from_numpy(sh["outcome"][idx].astype(np.float32)),
    )


def iterate(pattern: str | list[str], batch_size: int, rating_conditioned: bool, shuffle: bool = True,
            shards_at_once: int = 4, seed: int = 0) -> Iterator[Batch]:
    """One pass over the shards matching `pattern`, as batches."""
    paths = sorted(glob.glob(pattern)) if isinstance(pattern, str) else list(pattern)
    rng = random.Random(seed)
    if shuffle:
        rng.shuffle(paths)
    for i in range(0, len(paths), shards_at_once):
        loaded = [dict(np.load(p)) for p in paths[i:i + shards_at_once]]
        for sh in loaded:
            # check the shard's own consistency once
            assert sh["offsets"][-1] == len(sh["moves"]) and len(sh["offsets"]) == len(sh["target"]) + 1
        order = [(j, k) for j, sh in enumerate(loaded) for k in range(len(sh["target"]))]
        if shuffle:
            rng.shuffle(order)
        for b in range(0, len(order), batch_size):
            chunk = order[b:b + batch_size]
            # batches are built per shard (arrays differ in size), then concatenated
            parts = []
            for j in sorted({j for j, _ in chunk}):
                idx = np.array([k for jj, k in chunk if jj == j])
                parts.append(_make_batch(loaded[j], idx, rating_conditioned))
            yield _concat(parts)


def _concat(parts: list[Batch]) -> Batch:
    if len(parts) == 1:
        return parts[0]
    pos_base = np.cumsum([0] + [p.tiles.shape[0] for p in parts[:-1]])
    move_base = np.cumsum([0] + [p.moves.shape[0] for p in parts[:-1]])
    return Batch(
        tiles=torch.cat([p.tiles for p in parts]),
        globals_=torch.cat([p.globals_ for p in parts]),
        moves=torch.cat([p.moves for p in parts]),
        move_pos=torch.cat([p.move_pos + int(pb) for p, pb in zip(parts, pos_base)]),
        target_flat=torch.cat([p.target_flat + int(mb) for p, mb in zip(parts, move_base)]),
        outcome=torch.cat([p.outcome for p in parts]),
    )


def shard_shapes(pattern: str) -> tuple[int, int]:
    """(tile channels, global features) of the first shard, to size the model."""
    path = sorted(glob.glob(pattern))[0]
    with np.load(path) as sh:
        return int(sh["tiles"].shape[1]), int(sh["globals"].shape[1])
