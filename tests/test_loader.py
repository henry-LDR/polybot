"""The worker-process loader must hand out the same positions as the single-thread loader, each at most once."""
import collections
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from polybot import shards  # noqa: E402
from test_bc_smoke import make_shard  # noqa: E402


def position_keys(batches):
    keys = collections.Counter()
    for b in batches:
        assert len(b.move_pos) == len(b.moves) and int(b.move_pos.max()) == len(b) - 1
        played = b.moves[b.target_flat]
        assert bool((b.move_pos[b.target_flat] == np.arange(len(b))).all()), "a target points at another position"
        for i in range(len(b)):
            keys[(tuple(played[i].tolist()), int(b.tiles[i, 15].sum()), int(b.scalars[i, 1]))] += 1
    return keys


def test_worker_loader_matches_thread_loader():
    batch, at_once = 64, 2
    with tempfile.TemporaryDirectory() as d:
        rng = np.random.default_rng(1)
        for j in range(5):
            make_shard(f"{d}/s{j}.npz", 300 + 37 * j, rng)
        pattern = f"{d}/s*.npz"
        every = position_keys(shards.iterate(pattern, batch, shuffle=False))
        assert sum(every.values()) == shards.count_positions(pattern)
        for workers in (0, 2):
            got = position_keys(shards.iterate(pattern, batch, shuffle=True, shards_at_once=at_once, seed=3,
                                               workers=workers))
            assert not (got - every), f"workers={workers}: positions handed out twice or invented"
            groups = -(-5 // at_once)
            assert sum((every - got).values()) < groups * batch // 2, "only each group's small remainder is dropped"


if __name__ == "__main__":
    test_worker_loader_matches_thread_loader()
    print("ok")
