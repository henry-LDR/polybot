"""A running pool plays the games added to it after the first ones, numbered on from them."""
import numpy as np

import polybot_core as core


def play_out(pool, rng, steps=20000):
    seen = []
    for _ in range(steps):
        seen += [g["game"] for g in pool.finished()]
        if pool.pending() == 0:
            break
        for net in pool.waiting():
            ids, *_, offsets, rows = pool.observe(net)
            counts = np.diff(offsets)
            picks = [int(rng.integers(c)) for c in counts]
            pool.act(ids.tolist(), picks)
    return seen + [g["game"] for g in pool.finished()]


def test_added_games_are_played_after_the_first():
    games = [(500 + i, [2, 3], 1, ["net:0", "ai:easy"]) for i in range(3)]
    pool = core.Pool(games, slots=2, max_turns=4)
    assert pool.queued() == 1 and pool.pending() == 3
    pool.add([(600 + i, [4, 5], 2, ["ai:easy", "net:1"]) for i in range(4)])
    assert pool.queued() == 5 and pool.pending() == 7
    done = play_out(pool, np.random.default_rng(0))
    assert sorted(done) == list(range(7))
    assert pool.queued() == 0 and pool.pending() == 0
    pool.add([(700, [2, 3], 1, ["net:0", "net:0"])])  # a pool that ran out takes more
    assert play_out(pool, np.random.default_rng(1)) == [7]
