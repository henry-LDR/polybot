"""Built-in AI games as training shards (arms B and C): the engine's AI plays both seats.

    python -m polybot.gen_ai --out shards/ai --positions 3000000

Same setting as the human data (Might, 14 x 14, two players); tribes, map type and difficulty (hard or crazy, the
same for both seats) are drawn per game. Each command the AI plays that is one of the offered rows is a position,
in the same layout as the human shards.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time

import numpy as np

from polybot.shards import concat_positions, save_shard

TRIBES = list(range(2, 18))
MAPS = [1, 2, 3, 4, 5, 6]  # dryland, lakes, continents, archipelago, waterworld, pangea
MIGHT = 4
GAME_BASE = 1_000_000
PLAYING = 1
ENDED = 2


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--positions", type=int, default=3_000_000)
    ap.add_argument("--slots", type=int, default=96)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--side", type=int, default=14)
    ap.add_argument("--difficulties", default="hard,crazy")
    ap.add_argument("--shard-positions", type=int, default=20000)
    ap.add_argument("--action-limit", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=0, help="games use seeds from 10,000,000 + 1,000,000 x seed")
    args = ap.parse_args(argv)
    from polytopia_sim import engine_fast as ef

    os.makedirs(args.out, exist_ok=True)
    rng = random.Random(args.seed)
    diffs = args.difficulties.split(",")
    b = ef.Batch(args.slots, size=args.side, workers=args.workers)
    next_seed = 10_000_000 + 1_000_000 * args.seed
    game_no = GAME_BASE + 1_000_000 * args.seed
    slot_game = [0] * args.slots
    recs: list[list] = [[] for _ in range(args.slots)]
    stats = dict(games=0, ended=0, truncated=0, refused=0, positions=0, unrecorded=0, shards=0)

    def start(s: int):
        nonlocal next_seed, game_no
        while True:
            next_seed += 1
            tribes = rng.sample(TRIBES, 2)
            b.reset([s], [next_seed], tribes, map=rng.choice(MAPS), mode=MIGHT, action_limit=args.action_limit)
            if b.status()[s] == PLAYING:
                break
            stats["refused"] += 1
        d = rng.choice(diffs)
        b.set_ai([s], 1, d)
        b.set_ai([s], 2, d)
        game_no += 1
        slot_game[s] = game_no
        recs[s] = []

    for s in range(args.slots):
        start(s)
    pool, npool, shard_no, t0 = [], 0, 0, time.time()

    def flush():
        nonlocal pool, npool, shard_no
        save_shard(os.path.join(args.out, f"shard_{shard_no:04d}.npz"), **concat_positions(pool))
        shard_no += 1
        stats["shards"] = shard_no
        pool, npool = [], 0
        print(json.dumps(stats | {"secs": round(time.time() - t0)}), flush=True)

    while stats["positions"] < args.positions:
        status = b.status()
        live = np.flatnonzero(status == PLAYING)
        tiles, scalars, players, tech = b.views()
        offsets, rows = b.moves()
        picks = b.step_ai(live.tolist())
        for s in live:
            p = int(picks[s])
            if p < 0:
                stats["unrecorded"] += 1
                continue
            recs[s].append((tiles[s].copy(), scalars[s].copy(), players[s].copy(), tech[s].copy(),
                            rows[offsets[s]:offsets[s + 1]].copy(), p))
        status = b.status()
        winners = b.winner()
        for s in np.flatnonzero(status != PLAYING):
            st, w = int(status[s]), int(winners[s])
            stats["games"] += 1
            stats["ended" if st == ENDED else "truncated"] += 1
            r = recs[s]
            if r:
                n = len(r)
                mover = np.array([x[1][0] for x in r])
                outcome = (mover == w).astype(np.float32) if st == ENDED and w > 0 else np.full(n, 0.5, np.float32)
                counts = np.array([len(x[4]) for x in r])
                pos = dict(tiles=np.stack([x[0] for x in r]), scalars=np.stack([x[1] for x in r]),
                           players=np.stack([x[2] for x in r]).astype(np.int32), tech=np.stack([x[3] for x in r]),
                           rating=np.full(n, 1500.0, np.float32), moves=np.concatenate([x[4] for x in r]),
                           offsets=np.concatenate([[0], np.cumsum(counts)]).astype(np.int64),
                           target=np.array([x[5] for x in r], np.int32), outcome=outcome,
                           game=np.full(n, slot_game[s], np.int32),
                           turn=np.array([x[1][1] for x in r], np.int16))
                pool.append(pos)
                npool += n
                stats["positions"] += n
                if npool >= args.shard_positions:
                    flush()
            start(s)
    if pool:
        flush()
    json.dump(stats, open(os.path.join(args.out, "summary.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
