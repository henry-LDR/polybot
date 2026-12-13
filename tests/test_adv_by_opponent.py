"""Advantages centred per kind of opponent: a value head that cannot tell Crazy from itself early on would otherwise
make every move against Crazy look good and every self-play move bad (self-play run 2 drifted away from its start
that way: approx_kl above 1 and 0.89 -> 0.75 against Crazy in 80 updates)."""
import numpy as np

from polybot.selfplay import center_by_opponent, opponent_kind


def test_each_kind_of_opponent_is_centred_on_its_own():
    tags = {10: (1, "ai:crazy"), 11: (2, "ai:crazy"), 12: (0, "self"), 13: (2, "snap_0050.pt"), 14: (1, "start")}
    games = np.array([10, 10, 11, 12, 12, 12, 13, 14, 14], np.int64)
    rng = np.random.default_rng(0)
    adv = rng.normal(size=len(games)).astype(np.float32)
    adv[games <= 11] += 0.3  # Crazy, which the learner mostly beats
    before = adv.copy()
    means = center_by_opponent(adv, games, tags)
    assert set(means) == {"ai", "pool", "self"}
    assert np.isclose(means["ai"], before[games <= 11].mean())
    for sel in (games <= 11, games == 12, games >= 13):
        assert abs(adv[sel].mean()) < 1e-6
        assert np.allclose(adv[sel] - adv[sel].mean(), before[sel] - before[sel].mean(), atol=1e-6)  # only shifted


def test_it_only_reports_when_turned_off_and_skips_missing_kinds():
    tags = {3: (0, "self"), 5: (1, "ai:hard")}
    games = np.array([5, 3, 5], np.int64)
    adv = np.array([1.0, -2.0, 3.0], np.float32)
    means = center_by_opponent(adv, games, tags, apply=False)
    assert means == {"ai": 2.0, "self": -2.0} and adv.tolist() == [1.0, -2.0, 3.0]
    assert center_by_opponent(np.zeros(0, np.float32), np.zeros(0, np.int64), {}) == {}
    assert [opponent_kind(t) for t in [(1, "ai:crazy"), (0, "self"), (2, "start")]] == ["ai", "self", "pool"]
