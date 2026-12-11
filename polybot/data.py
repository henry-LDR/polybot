"""Training batches straight from games (polybot_core.Stream): recorded human games are replayed from their save files
and built-in-AI games are played from seeds, on Rust worker threads. No positions are stored on disk.

    from polybot import data
    games = data.human_games("es_train", "/content/work/polytopia-matches/games")
    for batch in data.iterate(human=games, batch_size=256, seed=0):   # polybot.shards.Batch
        ...

Groups of human games, chosen as the old exporter (polybot/export_human.py) chose them:
- es_train:   elite + strong games, training players
- rest_train: middle, low and unknown-skill games, training players
- es_val:     elite + strong games of the held-out players (validation)
Only Might games on 14 x 14 maps.
"""
from __future__ import annotations

import csv
import os
import queue
import random
import threading
from typing import Iterator

import numpy as np
import torch

from polybot.shards import RATING_MEAN, RATING_SCALE, Batch

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GROUPS = {
    "es_train": ({"elite", "strong"}, "train"),
    "rest_train": ({"middle", "low", "unknown skill"}, "train"),
    "es_val": ({"elite", "strong"}, "val"),
}
TRIBES = list(range(2, 18))
MAPS = [1, 2, 3, 4, 5, 6]
AI_GAME_BASE = 1_000_000


def human_games(group: str, games_dir: str, side: int = 14, labels: str | None = None) -> list[tuple]:
    """`(save path, rating of seat 1, rating of seat 2, game number)` for every game of `group`, in label order."""
    labels = labels or os.path.join(HERE, "data/labels")
    ratings = {r["game_id"]: (float(r["rating_p1"]), float(r["rating_p2"]))
               for r in csv.DictReader(open(os.path.join(labels, "mover_ratings.csv")))}
    split = {r["game_id"]: r["split"] for r in csv.DictReader(open(os.path.join(labels, "splits.csv")))}
    tiers, want = GROUPS[group]
    out = []
    for i, r in enumerate(csv.DictReader(open(os.path.join(labels, "game_skill_tiers.csv")))):
        gid = r["game_id"]
        if r["tier"] in tiers and split.get(gid) == want and r["map_w"] == str(side) and r["mode"] == "4":
            g = os.path.join(games_dir, gid[:2], gid)
            r1, r2 = ratings.get(gid, (1500.0, 1500.0))
            out.append((f"{g}/init.bin+{g}/cur.bin", r1, r2, i))
    return out


def ai_games(n: int, seed: int = 0, difficulties=("hard", "crazy")) -> list[tuple]:
    """`n` built-in-AI games `(seed, tribes, map, difficulty, game number)`: Might, two seats at the same difficulty,
    tribes and map drawn per game. Seeds start at 10,000,000 + 1,000,000 x `seed` (as polybot/gen_ai.py)."""
    rng = random.Random(f"ai-games-{seed}")
    base = 10_000_000 + 1_000_000 * seed
    return [(base + k, rng.sample(TRIBES, 2), rng.choice(MAPS), rng.choice(list(difficulties)),
             AI_GAME_BASE + 1_000_000 * seed + k) for k in range(n)]


EXTRA_KEYS = ("globals", "planes", "label_globals", "label_planes", "future", "turn_start")


def join_effects(parts):
    """A stream batch made with effects carries them last, one row per move: put them after the moves' own columns
    (polybot.extras.encode_effects reads them there)."""
    if len(parts) <= 10 + len(EXTRA_KEYS):
        return parts
    parts = list(parts)
    fx = parts.pop(10 + len(EXTRA_KEYS))
    parts[5] = np.concatenate([parts[5], fx.astype(parts[5].dtype)], axis=1)
    return parts


def to_batch(parts) -> Batch:
    parts = join_effects(parts)
    tiles, scalars, players, tech, rating, moves, move_pos, target, outcome, _game = parts[:10]
    t = torch.from_numpy
    extra = {k: t(v) for k, v in zip(EXTRA_KEYS, parts[10:])} if len(parts) > 10 else None
    return Batch(tiles=t(tiles), scalars=t(scalars), players=t(players), tech=t(tech),
                 rating=t((rating - RATING_MEAN) / RATING_SCALE), moves=t(moves), move_pos=t(move_pos),
                 target_flat=t(target), outcome=t(outcome), extra=extra)


def iterate(human=(), ai=(), batch_size: int = 256, shuffle: bool = True, seed: int = 0, buffer: int = 32768,
            workers: int = 0, prefetch: int = 4, pin: bool = False, side: int = 14, drop_last: bool | None = None,
            stats: dict | None = None, extras: bool = False, effects: bool = False) -> Iterator[Batch]:
    """One pass over the games as batches, made by a background thread (the Rust side releases the GIL, so the
    training loop keeps running). `stats`, if given, is filled with the stream's counts at the end. With `extras`,
    each batch also carries the step-1 inputs and labels (`Batch.extra`, keys `EXTRA_KEYS`); with `effects` (step 3,
    needs `extras`), each move also carries its effects as extra columns."""
    import polybot_core as core

    kw = {"extras": extras} if extras else {}  # True: every step's inputs; a number: that many steps (faster)
    if effects:
        kw["effects"] = True
    stream = core.Stream(human=list(human), ai=list(ai), side=side, buffer=buffer, shuffle=shuffle, seed=seed,
                         workers=workers, **kw)
    drop_last = shuffle if drop_last is None else drop_last
    q: queue.Queue = queue.Queue(maxsize=prefetch)
    done = object()
    err: list[BaseException] = []

    def work():
        try:
            while True:
                parts = stream.batch(batch_size)
                if parts is None:
                    break
                if drop_last and len(parts[0]) < batch_size // 2:
                    break
                b = to_batch(parts)
                q.put(b.pin() if pin else b)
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
    th.join()
    if stats is not None:
        stats.update(stream.counts())
    if err:
        raise err[0]


def positions(human=(), ai=(), side: int = 14, workers: int = 0, extras: bool = False, effects: bool = False) -> dict:
    """Every position of the given games, in order, as numpy arrays (for tests and small evaluations)."""
    import polybot_core as core

    kw = {"extras": extras} if extras else {}
    if effects:
        kw["effects"] = True
    s = core.Stream(human=list(human), ai=list(ai), side=side, buffer=1 << 30, shuffle=False, workers=workers, **kw)
    parts = s.batch(1 << 30)
    parts = join_effects(parts) if parts is not None else None
    keys = ("tiles", "scalars", "players", "tech", "rating", "moves", "move_pos", "target_flat", "outcome", "game")
    keys += tuple(f"extra_{k}" for k in EXTRA_KEYS) if extras else ()
    return {k: v for k, v in zip(keys, parts)} if parts is not None else {}


def batch_offsets(move_pos: np.ndarray, n: int) -> np.ndarray:
    return np.concatenate([[0], np.cumsum(np.bincount(move_pos, minlength=n))]).astype(np.int64)
