"""Step-1 inputs and labels (rust/src/extras.rs, polybot/extras.py): the map rules cover the hidden truth, rotations
keep every move on its tile, the pool and the stream agree on the inputs' shapes, and old checkpoints load into the
bigger network."""
import numpy as np
import pytest
import torch

core = pytest.importorskip("polybot_core")

from polybot import data, extras as ex  # noqa: E402
from polybot.encoding import dims, features  # noqa: E402
from polybot.model import ModelConfig, PolicyValueNet, load_partial  # noqa: E402


@pytest.fixture(scope="module")
def ai_positions():
    return data.positions(ai=data.ai_games(12, seed=3), workers=4, extras=True)


def test_rules_cover_hidden_villages_and_capitals(ai_positions):
    xp, lp = ai_positions["extra_planes"], ai_positions["extra_label_planes"]
    fog = lp[:, 0]
    village, capital = fog == 1, fog == 3
    assert village.any() and capital.any()
    assert (xp[:, 0][village] > 0).mean() > 0.85
    assert (xp[:, 1][capital] > 0).mean() == 1.0
    unexplored = fog >= 0
    assert (xp[:, 1][unexplored] > 0).mean() < 0.35  # the capital rule rules most of the fog out


def test_labels_and_history(ai_positions):
    P = ai_positions
    assert set(np.unique(P["extra_globals"][:, 0])) <= set(range(1, 7))
    assert (P["extra_label_planes"][:, 0] >= 0).any()
    assert P["extra_turn_start"].sum() > 0
    mine = P["extra_globals"][:, 1:1 + ex.HISTORY]
    assert (mine[:, 0] >= 0).all()  # the current turn's own score is always known
    assert (P["extra_label_globals"][:, 6] >= 0).all()


def test_rotations_keep_moves_on_their_tiles():
    b = next(data.iterate(ai=data.ai_games(1, seed=4), batch_size=128, shuffle=False, extras=True))
    cells = b.tiles.shape[-1]
    for k in (1, 2, 3):
        r = ex.rotate(b, k)
        for col, plane in ((1, 13), (2, 1)):
            v = b.moves[:, col]
            ok = (v >= 0) & (v < cells)
            pos = b.move_pos[ok]
            assert torch.equal(b.tiles[pos, plane, v[ok]], r.tiles[pos, plane, r.moves[ok, col]])
    r4 = b
    for _ in range(4):
        r4 = ex.rotate(r4, 1)
    assert torch.equal(r4.tiles, b.tiles) and torch.equal(r4.moves, b.moves)
    assert torch.equal(r4.extra["label_planes"], b.extra["label_planes"])


def test_pool_gives_the_same_inputs_shape():
    games = [(77, [2, 3], m, ["net:0", "ai:hard"]) for m in (1, 3)]
    pool = core.Pool(games, slots=2, extras=True)
    ids, tiles, *_ = pool.observe(0)
    xg, xp = pool.extras(0)
    assert xg.shape == (len(ids), core.EXTRA_GLOBALS)
    assert xp.shape == (len(ids), core.EXTRA_PLANES, tiles.shape[-1])
    assert sorted(xg[:, 0].tolist()) == [1, 3]
    with pytest.raises(ValueError):
        core.Pool(games, slots=2).extras(0)


def test_old_checkpoint_loads_into_the_bigger_network():
    old = PolicyValueNet(ModelConfig(*dims(), blocks=2))
    new = PolicyValueNet(ModelConfig(*dims(extras=True), blocks=2, extras=True))
    kept = load_partial(new, old.state_dict())
    assert kept and all(k.startswith("aux_") for k in kept)
    assert torch.equal(new.stem.weight[:, :old.stem.weight.shape[1]], old.stem.weight)
    assert new.stem.weight[:, old.stem.weight.shape[1]:].abs().sum() == 0
    b = next(data.iterate(ai=data.ai_games(1, seed=6), batch_size=16, shuffle=False, extras=True))
    old.eval(), new.eval()
    with torch.no_grad():
        x0, g0 = features(b.tiles, b.scalars, b.players, b.tech)
        x1, g1 = features(b.tiles, b.scalars, b.players, b.tech, None, b.extra["globals"], b.extra["planes"])
        l0, v0 = old(x0, g0, b.moves, b.move_pos)
        l1, v1, aux = new(x1, g1, b.moves, b.move_pos, aux=True)
    assert torch.allclose(l0, l1, atol=1e-5) and torch.allclose(v0, v1, atol=1e-5)  # new inputs start switched off
    assert aux["fog"].shape[-1] == b.tiles.shape[-1]


def test_generated_maps():
    gen = core.Maps(seed=2, workers=2)
    tiles, scalars, players, tech, xg, xp, lp = gen.batch(64)
    assert len(tiles) >= 60
    assert set(np.unique(xg[:, 0])) <= set(range(1, 7))
    explored = tiles[:, 0].mean(1)
    assert explored.min() > 0.05 and explored.max() < 1.0
    fog = lp[:, 0]
    assert ((fog >= 0) == (tiles[:, 0] == 0)).all()  # labels exactly on the unexplored tiles
    assert (xp[:, 1][fog == 3] > 0).all()
    again = core.Maps(seed=2, workers=4).batch(64)
    assert np.array_equal(again[0], tiles)  # the same seed gives the same maps, whatever the thread count


def test_score_bonus_cannot_change_the_best_strategy():
    from polybot.ppo_pool import gae

    rng = np.random.default_rng(0)
    n = 30
    players = np.full((n, 4, 4), -1, np.int64)
    players[:, 0, 0], players[:, 1, 0] = 1, 2
    players[:, 0, 3] = rng.integers(0, 3000, n)
    players[:, 1, 3] = rng.integers(0, 3000, n)
    ro = {"pick": np.zeros(n, np.int64), "game": np.zeros(n, np.int64), "seat": np.ones(n, np.int64),
          "order": np.arange(n), "value": rng.random(n).astype(np.float32), "players": players}
    plain_adv, plain_ret = gae(ro, {(0, 1): 1.0}, lam=1.0)
    adv, ret = gae(ro, {(0, 1): 1.0}, lam=1.0, score_coef=0.1)
    lead0 = (players[0, 0, 3] - players[0, 1, 3]) / 1000.0
    assert np.isclose(adv[0] - plain_adv[0], -0.1 * lead0, atol=1e-5)  # the bonuses telescope
    assert np.array_equal(ret, plain_ret)  # the value's targets are unchanged
