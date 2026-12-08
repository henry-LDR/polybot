"""End-to-end check of shards -> model -> imitation training on a synthetic task the network can learn.

The "expert" always plays the legal move whose source tile is brightest in plane 0, so a working pipeline must beat
chance by a wide margin. Run: python -m pytest tests  (or python tests/test_bc_smoke.py)
"""
import json
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from polybot import shards, train_bc  # noqa: E402


def make_shard(path, n, rng, size=8, channels=5, gdim=7):
    tiles = rng.normal(size=(n, channels, size, size)).astype(np.float16)
    moves, offsets, target = [], [0], []
    for i in range(n):
        k = int(rng.integers(3, 12))
        src = rng.choice(size * size, size=k, replace=False)
        rows = np.stack([rng.integers(0, 5, k), src, rng.integers(-1, size * size, k),
                         rng.integers(-1, 20, k), np.full(k, -1), rng.integers(0, 10, k)], axis=1)
        moves.append(rows)
        offsets.append(offsets[-1] + k)
        target.append(int(np.argmax(tiles[i, 0].reshape(-1)[src].astype(np.float32))))
    shards.save_shard(path, tiles=tiles, globals=rng.normal(size=(n, gdim)).astype(np.float32),
                      rating=rng.normal(1600, 200, n).astype(np.float32), moves=np.concatenate(moves).astype(np.int32),
                      offsets=np.array(offsets, np.int64), target=np.array(target, np.int32),
                      outcome=rng.integers(0, 2, n).astype(np.float32), game=np.arange(n, dtype=np.int64),
                      turn=np.zeros(n, np.int16))
    counts = np.diff(offsets)
    return float(np.mean(1 / counts)), float(np.mean(np.log(counts)))  # chance accuracy, chance policy loss


def test_bc_learns_synthetic_expert():
    rng = np.random.default_rng(0)
    with tempfile.TemporaryDirectory() as d:
        os.makedirs(f"{d}/train"); os.makedirs(f"{d}/val")
        for j in range(3):
            make_shard(f"{d}/train/s{j}.npz", 400, rng)
        chance_acc, chance_nll = make_shard(f"{d}/val/v0.npz", 300, rng)
        train_bc.main(["--train", f"{d}/train/*.npz", "--val", f"{d}/val/*.npz", "--out", f"{d}/run",
                       "--channels", "32", "--blocks", "2", "--batch", "64", "--lr", "2e-3", "--eval-every", "25",
                       "--max-steps", "600", "--max-epochs", "100", "--patience", "3", "--rating-conditioned"])
        recs = [json.loads(l) for l in open(f"{d}/run/metrics.jsonl")]
        assert os.path.exists(f"{d}/run/ckpt_best.pt")
        best = min(recs, key=lambda r: r["val_policy_nll"])
        print(f"chance acc {chance_acc:.2f}, chance loss {chance_nll:.2f}; best val acc {best['val_acc']:.2f}, "
              f"loss {best['val_policy_nll']:.3f} at step {best['step']}; stopped at step {recs[-1]['step']}")
        assert best["val_acc"] > chance_acc + 0.3
        assert best["val_policy_nll"] < 0.6 * chance_nll
        assert recs[-1]["step"] < 600, "early stopping should end the run once validation loss rises"


if __name__ == "__main__":
    test_bc_learns_synthetic_expert()
    print("ok")
