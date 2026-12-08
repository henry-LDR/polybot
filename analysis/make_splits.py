"""Hold out players, not games: ~10% of the accounts seen in elite/strong games are validation players, and every game
they played is kept out of training for every arm. Deterministic (by a hash of the hashed account id).

    python analysis/make_splits.py data/labels/game_skill_tiers.csv data/labels/splits.csv
"""
import collections
import csv
import hashlib
import sys

TRAINABLE = {"elite", "strong", "middle", "low", "unknown skill"}
HOLDOUT_EVERY = 10  # one account in ten


def held_out(acct: str) -> bool:
    return int(hashlib.sha256(acct.encode()).hexdigest(), 16) % HOLDOUT_EVERY == 0


def main(src, dst):
    rows = list(csv.DictReader(open(src, encoding="utf-8")))
    top_players = {r[k] for r in rows if r["tier"] in ("elite", "strong") for k in ("p1", "p2")}
    val_players = {a for a in top_players if held_out(a)}
    out = collections.Counter()
    with open(dst, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["game_id", "tier", "split"])
        for r in rows:
            if r["tier"] not in TRAINABLE:
                split = "excluded"
            elif r["p1"] in val_players or r["p2"] in val_players:
                split = "val"
            else:
                split = "train"
            w.writerow([r["game_id"], r["tier"], split])
            out[(split, r["tier"])] += 1
    print(f"validation players: {len(val_players)} of {len(top_players)} elite/strong players")
    for split in ("train", "val", "excluded"):
        print(split, {t: n for (s, t), n in sorted(out.items()) if s == split})


if __name__ == "__main__":
    main(*sys.argv[1:3])
