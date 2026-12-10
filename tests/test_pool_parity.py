"""The Rust pool (polybot_core.Pool) against the simulator's own batch (polytopia_sim.engine_fast.Batch).

1. Network seats: the same games, the same random picks; every view and move list must match, step by step.
2. Built-in AI seats: the same AI-against-AI games must end the same way (winner, turn, number of commands).

    python -m pytest tests/test_pool_parity.py -q
"""
from __future__ import annotations

import random

import numpy as np
import pytest

ef = pytest.importorskip("polytopia_sim.engine_fast")
core = pytest.importorskip("polybot_core")

MIGHT = 4
TRIBES = list(range(2, 18))


def specs(n: int, seed: int, seats):
    r = random.Random(seed)
    return [(seed * 1000 + i, r.sample(TRIBES, 2), r.choice([1, 2, 3, 4, 5, 6]), list(seats)) for i in range(n)]


def test_views_and_moves_match_the_batch():
    games = specs(12, 7, ["net:0", "net:0"])
    pool = core.Pool(games, slots=len(games), max_turns=12, action_limit=600, workers=4)
    batch = ef.Batch(len(games), size=14, workers=4)
    for i, (seed, tribes, mp, _) in enumerate(games):
        batch.reset([i], [seed], tribes, map=mp, mode=MIGHT, action_limit=600)
    rng = np.random.default_rng(0)
    steps = 0
    while pool.pending() > 0 and steps < 400:
        ids, tiles, scalars, players, tech, offsets, rows = pool.observe(0)
        if len(ids) == 0:
            break
        bt, bs, bp, bk = batch.views()
        boff, brows = batch.moves()
        for k, s in enumerate(ids):
            assert np.array_equal(tiles[k], bt[s]), f"tiles differ in game {s} at step {steps}"
            assert np.array_equal(scalars[k], bs[s])
            assert np.array_equal(players[k], bp[s])
            assert np.array_equal(tech[k], bk[s][: tech.shape[1]])
            assert np.array_equal(rows[offsets[k]:offsets[k + 1]], brows[boff[s]:boff[s + 1]])
        counts = np.diff(offsets)
        picks = np.array([rng.integers(0, c - 1) if c > 1 else 0 for c in counts])  # never the last row (Resign)
        pool.act(ids.tolist(), picks.tolist())
        full = np.full(len(games), -1, np.int64)
        full[ids] = picks
        batch.step(full.tolist())
        steps += 1
    assert steps > 50


def test_ai_games_end_the_same_way():
    games = specs(8, 11, ["ai:crazy", "ai:hard"])
    pool = core.Pool(games, slots=4, max_turns=40, action_limit=3000, workers=4)
    assert pool.pending() == 0  # AI-only games are played to the end inside Rust
    got = {g["game"]: g for g in pool.finished()}
    for i, (seed, tribes, mp, _) in enumerate(games):
        b = ef.Batch(1, size=14, workers=1)
        b.reset([0], [seed], tribes, map=mp, mode=MIGHT, action_limit=3000)
        b.set_ai([0], 1, "crazy")
        b.set_ai([0], 2, "hard")
        decisions = 0
        turn = 0
        while b.status()[0] == 1:
            turn = int(b.views()[1][0, 1])
            if turn >= 40:
                break
            b.step_ai([0])
            decisions += 1
        how = "turn limit" if turn >= 40 else ("ended" if b.status()[0] == 2 else "other")
        assert got[i]["how"] == how, (i, got[i]["how"], how)
        assert got[i]["winner"] == (int(b.winner()[0]) if how == "ended" else 0)
        assert got[i]["decisions"] == decisions
