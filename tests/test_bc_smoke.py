"""End-to-end check of shards -> model -> imitation training on a synthetic task the network can learn.

Positions are random raw views (the engine's layout); the "expert" always plays the legal move whose source tile
holds the healthiest unit, so a working pipeline must beat chance by a wide margin. Run: python -m pytest tests  (or python tests/test_bc_smoke.py)
"""
import json
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from polybot import shards, train_bc  # noqa: E402


def make_shard(path, n, rng, size=8):
    cells = size * size
    tiles = rng.integers(-1, 3, size=(n, 29, cells)).astype(np.int16)
    tiles[:, 0] = 1  # explored
    tiles[:, 15] = rng.integers(0, 41, size=(n, cells))  # unit health
    moves, offsets, target = [], [0], []
    for i in range(n):
        k = int(rng.integers(3, 12))
        src = rng.choice(cells, size=k, replace=False)
        rows = np.stack([rng.integers(1, 16, k), src, rng.integers(-1, cells, k),
                         rng.integers(-1, 20, k), np.full(k, -1), rng.integers(0, 10, k)], axis=1)
        moves.append(rows)
        offsets.append(offsets[-1] + k)
        target.append(int(np.argmax(tiles[i, 15, src])))
    scalars = np.stack([np.ones(n), rng.integers(0, 30, n), rng.integers(0, 40, n)], axis=1)
    players = np.full((n, 4, 4), -1)
    players[:, 0] = [1, 3, 0, 500]
    shards.save_shard(path, tiles=tiles, scalars=scalars, players=players, tech=np.full((n, 51), -1),
                      rating=rng.normal(1600, 200, n), moves=np.concatenate(moves), offsets=np.array(offsets),
                      target=np.array(target), outcome=rng.integers(0, 2, n), game=np.arange(n),
                      turn=scalars[:, 1])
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
                       "--max-steps", "600", "--max-epochs", "100", "--patience", "3", "--rating-conditioned",
                       # the thread loader keeps the batch order fixed; tests/test_loader.py checks the worker loader
                       "--loader-workers", "0"])
        recs = [json.loads(l) for l in open(f"{d}/run/metrics.jsonl")]
        recs = [r for r in recs if not r.get("final")]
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
