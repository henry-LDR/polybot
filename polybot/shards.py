"""Training shards: one .npz file holds N decisions (positions) with the mover's raw view and the legal moves.

Arrays in a shard (the view arrays as the engine gives them; polybot/encoding.py turns them into features):
- tiles      int16   [N, 29, S*S]  tile planes of the mover's fogged view
- scalars    int32   [N, 3]        viewer, turn, stars
- players    int32   [N, 4, 4]     seat, tribe, relation, score: the mover, then the players it has met
- tech       int16   [N, W]        the mover's techs, -1 padded
- rating     float32 [N]           the mover's rating (Elo scale; 1500 for the built-in AI)
- moves      int16   [M, 6]        every position's legal moves, concatenated: kind, source, target, option, opponent, price
- offsets    int64   [N + 1]       position i's moves are moves[offsets[i]:offsets[i + 1]]
- target     int32   [N]           index, within the position's own legal list, of the move that was played
- outcome    float32 [N]           1 if the mover won the game, 0 if it lost, 0.5 if the game has no result
- game       int32   [N]           game number (row of data/labels/game_skill_tiers.csv; AI games count from 1,000,000)
- turn       int16   [N]           game turn of the decision

Shards are streamed: a few at a time are loaded, shuffled together and cut into batches by a background thread, so
the whole dataset never has to fit in memory and the GPU does not wait.
"""
from __future__ import annotations

import glob
import queue
import random
import threading
from dataclasses import dataclass
from typing import Iterator

import numpy as np
import torch

RATING_MEAN, RATING_SCALE = 1500.0, 400.0
KEYS = ("tiles", "scalars", "players", "tech", "rating", "moves", "offsets", "target", "outcome", "game", "turn")
DTYPES = dict(tiles=np.int16, scalars=np.int32, players=np.int32, tech=np.int16, rating=np.float32, moves=np.int16,
              offsets=np.int64, target=np.int32, outcome=np.float32, game=np.int32, turn=np.int16)


def save_shard(path: str, **arrays) -> None:
    missing = [k for k in KEYS if k not in arrays]
    if missing:
        raise ValueError(f"shard is missing {missing}")
    tmp = path + ".tmp.npz"
    np.savez(tmp, **{k: np.ascontiguousarray(arrays[k], dtype=DTYPES[k]) for k in KEYS})
    import os
    os.replace(tmp, path)


def concat_positions(parts: list[dict]) -> dict:
    """Join position dicts (shard layout) into one, fixing up the move offsets."""
    out = {k: np.concatenate([p[k] for p in parts]) for k in KEYS if k != "offsets"}
    base = 0
    offs = [np.zeros(1, np.int64)]
    for p in parts:
        offs.append(p["offsets"][1:] + base)
        base += int(p["offsets"][-1])
    out["offsets"] = np.concatenate(offs)
    return out


@dataclass
class Batch:
    tiles: torch.Tensor  # [B, 29, S*S] int16
    scalars: torch.Tensor  # [B, 3]
    players: torch.Tensor  # [B, 4, 4]
    tech: torch.Tensor  # [B, W]
    rating: torch.Tensor  # [B] normalised: (rating - 1500) / 400
    moves: torch.Tensor  # [M, 6]
    move_pos: torch.Tensor  # [M]
    target_flat: torch.Tensor  # [B] index into the flat move list
    outcome: torch.Tensor  # [B]
    extra: dict | None = None  # step-1 inputs and labels (polybot.extras), when the stream makes them

    FIELDS = ("tiles", "scalars", "players", "tech", "rating", "moves", "move_pos", "target_flat", "outcome")

    def to(self, device) -> "Batch":
        extra = None if self.extra is None else {k: v.to(device, non_blocking=True) for k, v in self.extra.items()}
        return Batch(*(getattr(self, f).to(device, non_blocking=True) for f in self.FIELDS), extra=extra)

    def pin(self) -> "Batch":
        extra = None if self.extra is None else {k: v.pin_memory() for k, v in self.extra.items()}
        return Batch(*(getattr(self, f).pin_memory() for f in self.FIELDS), extra=extra)

    pin_memory = pin  # what DataLoader(pin_memory=True) calls

    def __len__(self) -> int:
        return self.tiles.shape[0]


def make_batch(sh: dict, idx: np.ndarray) -> Batch:
    off = sh["offsets"]
    starts, ends = off[idx], off[idx + 1]
    counts = ends - starts
    total = int(counts.sum())
    # the rows of every chosen position, without a Python loop
    flat_start = np.concatenate([[0], np.cumsum(counts)[:-1]])
    move_rows = np.repeat(starts - flat_start, counts) + np.arange(total)
    move_pos = np.repeat(np.arange(len(idx)), counts)
    target_flat = flat_start + sh["target"][idx]
    rating = (sh["rating"][idx].astype(np.float32) - RATING_MEAN) / RATING_SCALE
    return Batch(
        tiles=torch.from_numpy(sh["tiles"][idx]),
        scalars=torch.from_numpy(sh["scalars"][idx].astype(np.int32)),
        players=torch.from_numpy(sh["players"][idx].astype(np.int32)),
        tech=torch.from_numpy(sh["tech"][idx]),
        rating=torch.from_numpy(rating),
        moves=torch.from_numpy(sh["moves"][move_rows].astype(np.int64)),
        move_pos=torch.from_numpy(move_pos.astype(np.int64)),
        target_flat=torch.from_numpy(target_flat.astype(np.int64)),
        outcome=torch.from_numpy(sh["outcome"][idx].astype(np.float32)),
    )


def expand(patterns: str | list[str]) -> list[str]:
    """Shard paths from globs; several globs may be joined with commas. A path may be given as `@listfile`."""
    if isinstance(patterns, str):
        patterns = [p for p in patterns.split(",") if p]
    paths: list[str] = []
    for p in patterns:
        if p.startswith("@"):
            paths += [line.strip() for line in open(p[1:]) if line.strip()]
        else:
            found = sorted(glob.glob(p))
            if not found:
                raise FileNotFoundError(f"no shards match {p}")
            paths += found
    return paths


def _batches(paths: list[str], batch_size: int, shuffle: bool, shards_at_once: int, seed: int) -> Iterator[Batch]:
    rng = random.Random(seed)
    nrng = np.random.default_rng(seed)
    paths = list(paths)
    if shuffle:
        rng.shuffle(paths)
    for i in range(0, len(paths), shards_at_once):
        group = [dict(np.load(p)) for p in paths[i:i + shards_at_once]]
        for sh in group:
            assert sh["offsets"][-1] == len(sh["moves"]) and len(sh["offsets"]) == len(sh["target"]) + 1
        # positions are drawn across the group's shards without joining them (joining doubled peak memory)
        sizes = np.array([len(sh["target"]) for sh in group])
        bounds = np.concatenate([[0], np.cumsum(sizes)])
        n = int(bounds[-1])
        order = nrng.permutation(n) if shuffle else np.arange(n)
        for b in range(0, n, batch_size):
            idx = np.sort(order[b:b + batch_size])
            if shuffle and len(idx) < batch_size // 2:
                continue  # drop a small remainder while training
            which = np.searchsorted(bounds, idx, side="right") - 1
            parts = [make_batch(group[j], idx[which == j] - bounds[j]) for j in np.unique(which)]
            yield parts[0] if len(parts) == 1 else merge_batches(parts)
        del group


def merge_batches(parts: list[Batch]) -> Batch:
    pos_base = np.cumsum([0] + [len(p) for p in parts[:-1]])
    move_base = np.cumsum([0] + [p.moves.shape[0] for p in parts[:-1]])
    cat = lambda f: torch.cat([getattr(p, f) for p in parts])  # noqa: E731
    return Batch(tiles=cat("tiles"), scalars=cat("scalars"), players=cat("players"), tech=cat("tech"),
                 rating=cat("rating"), moves=cat("moves"),
                 move_pos=torch.cat([p.move_pos + int(b) for p, b in zip(parts, pos_base)]),
                 target_flat=torch.cat([p.target_flat + int(b) for p, b in zip(parts, move_base)]),
                 outcome=cat("outcome"))


class _ShardStream(torch.utils.data.IterableDataset):
    """Shard groups dealt out to DataLoader worker processes; each worker shuffles within its own groups."""

    def __init__(self, paths, batch_size, shuffle, shards_at_once, seed):
        super().__init__()
        self.paths, self.batch_size, self.shuffle, self.k, self.seed = paths, batch_size, shuffle, shards_at_once, seed

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        wid, nw = (info.id, info.num_workers) if info else (0, 1)
        paths = list(self.paths)
        if self.shuffle:
            random.Random(self.seed).shuffle(paths)
        groups = [paths[i:i + self.k] for i in range(0, len(paths), self.k)]
        mine = [p for g in groups[wid::nw] for p in g]
        yield from _batches(mine, self.batch_size, False if not self.shuffle else True, self.k, self.seed * 1000 + wid)


def iterate(pattern: str | list[str], batch_size: int, shuffle: bool = True, shards_at_once: int = 4, seed: int = 0,
            prefetch: int = 6, pin: bool = False, workers: int = 0) -> Iterator[Batch]:
    """One pass over the shards matching `pattern`, as batches, built by a background thread or, with `workers`,
    by that many worker processes (the GIL then never slows the training loop)."""
    paths = expand(pattern)
    if workers > 0:
        dl = torch.utils.data.DataLoader(_ShardStream(paths, batch_size, shuffle, shards_at_once, seed),
                                         batch_size=None, num_workers=workers, pin_memory=pin,
                                         prefetch_factor=max(2, prefetch // workers))
        yield from dl
        return
    q: queue.Queue = queue.Queue(maxsize=prefetch)
    done = object()
    err: list[BaseException] = []

    def work():
        try:
            for bt in _batches(paths, batch_size, shuffle, shards_at_once, seed):
                q.put(bt.pin() if pin else bt)
        except BaseException as e:  # surfaced in the consumer
            err.append(e)
        finally:
            q.put(done)

    th = threading.Thread(target=work, daemon=True)
    th.start()
    while True:
        item = q.get()
        if item is done:
            break
        yield item
    if err:
        raise err[0]


def count_positions(pattern: str | list[str]) -> int:
    n = 0
    for p in expand(pattern):
        with np.load(p) as sh:
            n += len(sh["target"])
    return n
