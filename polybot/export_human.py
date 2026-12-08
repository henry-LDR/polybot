"""Decision exporter: replay recorded human games in polytopia-sim and write training shards.

    python -m polybot.export_human --games ../polytopia-matches/games --out shards/human

Every command a human seat played becomes one position: the mover's fogged view, the legal moves the engine offers
(as `engine_fast.Batch` offers them while playing) and which one was played. Groups, each in its own folder:
- es_train:   elite + strong games, training players        (arms B, C (second stage), D; arm A)
- rest_train: middle, low and unknown-skill games, training players  (arm A only)
- es_val:     elite + strong games of the held-out players   (validation for every arm)
Only Might games on 14 x 14 maps (the bake-off's setting) are exported.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from polybot.shards import KEYS, concat_positions, save_shard

GROUPS = {
    "es_train": ({"elite", "strong"}, "train"),
    "rest_train": ({"middle", "low", "unknown skill"}, "train"),
    "es_val": ({"elite", "strong"}, "val"),
}
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def game_positions(ef, path: str, side: int, seat_rating: dict, game_no: int):
    d = ef.replay_decisions(path, side)
    n = len(d["target"])
    if n == 0:
        return None, d
    winners = set(d["winners"])
    mover = d["mover"].astype(np.int64)
    outcome = np.full(n, 0.5, np.float32) if not winners else np.isin(mover, list(winners)).astype(np.float32)
    rating = np.array([seat_rating.get(int(m), 1500.0) for m in mover], np.float32)
    pos = dict(tiles=d["tiles"], scalars=d["scalars"], players=d["players"].astype(np.int32), tech=d["tech"],
               rating=rating, moves=d["rows"], offsets=d["offsets"], target=d["target"], outcome=outcome,
               game=np.full(n, game_no, np.int32), turn=d["scalars"][:, 1].astype(np.int16))
    return pos, d


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", required=True, help="polytopia-matches/games")
    ap.add_argument("--ratings", default=os.path.join(HERE, "data/labels/mover_ratings.csv"),
                    help="per game, the rating of players 1 and 2 (analysis/make_mover_ratings.py)")
    ap.add_argument("--labels", default=os.path.join(HERE, "data/labels/game_skill_tiers.csv"))
    ap.add_argument("--splits", default=os.path.join(HERE, "data/labels/splits.csv"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--groups", default=",".join(GROUPS))
    ap.add_argument("--side", type=int, default=14)
    ap.add_argument("--shard-positions", type=int, default=20000)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0, help="games per group, for a quick test")
    args = ap.parse_args(argv)
    from polytopia_sim import engine_fast as ef

    ratings = {r["game_id"]: {1: float(r["rating_p1"]), 2: float(r["rating_p2"])}
               for r in csv.DictReader(open(args.ratings))}
    split = {r["game_id"]: r["split"] for r in csv.DictReader(open(args.splits))}
    labels = list(csv.DictReader(open(args.labels)))
    summary = {}
    for group in args.groups.split(","):
        tiers, want = GROUPS[group]
        games = [(i, r) for i, r in enumerate(labels) if r["tier"] in tiers and split.get(r["game_id"]) == want
                 and r["map_w"] == str(args.side) and r["mode"] == "4"]
        random.Random(f"export-{group}").shuffle(games)
        if args.limit:
            games = games[:args.limit]
        out = os.path.join(args.out, group)
        os.makedirs(out, exist_ok=True)
        t0, buf, nbuf, shard_no = time.time(), [], 0, 0
        stats = dict(games=0, failed=0, empty=0, positions=0, not_offered=0, skipped=0, moves=0)

        def job(item):
            i, r = item
            gid = r["game_id"]
            g = os.path.join(args.games, gid[:2], gid)
            try:
                return gid, game_positions(ef, f"{g}/init.bin+{g}/cur.bin", args.side, ratings.get(gid, {}), i)
            except ValueError as e:
                return gid, e

        def flush():
            nonlocal buf, nbuf, shard_no
            if buf:
                save_shard(os.path.join(out, f"shard_{shard_no:04d}.npz"), **concat_positions(buf))
                shard_no += 1
                buf, nbuf = [], 0

        def results():
            # submitted a window at a time: Executor.map would replay every game at once and hold all the results
            with ThreadPoolExecutor(args.threads) as pool:
                window = 2 * args.threads
                for k in range(0, len(games), window):
                    yield from pool.map(job, games[k:k + window])

        if True:
            for gid, res in results():
                if isinstance(res, Exception):
                    stats["failed"] += 1
                    continue
                pos, d = res
                stats["games"] += 1
                stats["not_offered"] += int(d["not_offered"])
                stats["skipped"] += int(d["skipped"])
                if pos is None:
                    stats["empty"] += 1
                    continue
                buf.append(pos)
                nbuf += len(pos["target"])
                stats["positions"] += len(pos["target"])
                stats["moves"] += len(pos["moves"])
                if nbuf >= args.shard_positions:
                    flush()
        flush()
        stats["shards"] = shard_no
        stats["secs"] = round(time.time() - t0, 1)
        summary[group] = stats
        print(json.dumps({group: stats}), flush=True)
    json.dump(summary, open(os.path.join(args.out, "summary.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
