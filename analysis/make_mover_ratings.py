"""Per game, the rating of player 1 and player 2 (data/labels/mover_ratings.csv), for the exporter's rating input.

    python analysis/make_mover_ratings.py WORK   (reads WORK/out/games.jsonl and WORK/out/ratings.json)
"""
import csv
import json
import os
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main(work):
    elo = json.load(open(os.path.join(work, "out/ratings.json")))["elo"]
    with open(os.path.join(HERE, "data/labels/mover_ratings.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["game_id", "rating_p1", "rating_p2"])
        for line in open(os.path.join(work, "out/games.jsonl")):
            g = json.loads(line)
            if "players" not in g:
                continue
            acct = {p["id"]: p.get("acct", "") for p in g["players"]}
            w.writerow([g["id"]] + [round(elo.get(acct.get(i, ""), 1500.0), 1) for i in (1, 2)])


if __name__ == "__main__":
    main(sys.argv[1])
