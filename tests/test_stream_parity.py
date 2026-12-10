"""The Rust stream (polybot_core.Stream) against the old exporters.

1. Human games: the same positions as `engine_fast.replay_decisions` (what polybot/export_human.py wrote to shards).
2. Built-in-AI games: the same positions as an `engine_fast.Batch` driven by `step_ai` (what polybot/gen_ai.py wrote).

    POLYTOPIA_MATCHES=/path/to/polytopia-matches/games python -m pytest tests/test_stream_parity.py -q
"""
from __future__ import annotations

import os

import numpy as np
import pytest

ef = pytest.importorskip("polytopia_sim.engine_fast")
pytest.importorskip("polybot_core")
from polybot import data  # noqa: E402

GAMES = os.environ.get("POLYTOPIA_MATCHES", "")


@pytest.mark.skipif(not os.path.isdir(GAMES), reason="set POLYTOPIA_MATCHES to the recorded games")
def test_human_positions_match_replay_decisions():
    games = data.human_games("es_val", GAMES)[:6]
    for g in games:
        got = data.positions(human=[g])
        d = ef.replay_decisions(g[0], 14)
        n = len(d["target"])
        assert len(got["target_flat"]) == n
        assert np.array_equal(got["tiles"], d["tiles"])
        assert np.array_equal(got["scalars"], d["scalars"])
        assert np.array_equal(got["players"], d["players"])
        assert np.array_equal(got["tech"], d["tech"])
        assert np.array_equal(got["moves"], d["rows"])
        offsets = data.batch_offsets(got["move_pos"], n)
        assert np.array_equal(offsets, d["offsets"])
        assert np.array_equal(got["target_flat"] - offsets[:-1], d["target"])
        winners = set(d["winners"])
        want = np.full(n, 0.5) if not winners else np.isin(d["mover"], list(winners)).astype(float)
        assert np.array_equal(got["outcome"], want.astype(np.float32))
        assert np.allclose(got["rating"], np.where(d["mover"] == 1, g[1], g[2]))


def test_ai_positions_match_the_batch():
    for seed, tribes, mp, diff, _ in data.ai_games(3, seed=5):
        got = data.positions(ai=[(seed, tribes, mp, diff, 0)])
        b = ef.Batch(1, size=14, workers=1)
        b.reset([0], [seed], tribes, map=mp, mode=4, action_limit=3000)
        b.set_ai([0], 1, diff)
        b.set_ai([0], 2, diff)
        tiles, picks = [], []
        while b.status()[0] == 1:
            t = b.views()[0][0].copy()
            p = int(b.step_ai([0])[0])
            if p >= 0:
                tiles.append(t)
                picks.append(p)
        n = len(picks)
        assert len(got["target_flat"]) == n
        offsets = data.batch_offsets(got["move_pos"], n)
        assert np.array_equal(got["target_flat"] - offsets[:-1], np.array(picks))
        assert np.array_equal(got["tiles"], np.stack(tiles))
