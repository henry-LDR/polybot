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


def test_a_turn_per_position_equals_turning_each_alone():
    b = next(data.iterate(ai=data.ai_games(2, seed=5), batch_size=96, shuffle=False, extras=True))
    ks = torch.randint(4, (b.tiles.shape[0],), generator=torch.Generator().manual_seed(1))
    assert len(set(ks.tolist())) == 4
    mixed = ex.rotate(b, ks)
    for k in range(4):
        whole = ex.rotate(b, k)
        pos = (ks == k).nonzero().flatten()
        assert torch.equal(mixed.tiles[pos], whole.tiles[pos])
        for key in ("planes", "label_planes"):
            assert torch.equal(mixed.extra[key][pos], whole.extra[key][pos])
        rows = (ks[b.move_pos.long()] == k)
        assert torch.equal(mixed.moves[rows], whole.moves[rows])


def test_fewer_steps_give_the_same_first_steps():
    games = data.ai_games(2, seed=6)
    full = data.positions(ai=games, extras=True)
    cells = full["tiles"].shape[-1]
    g1 = ex.STEP1_GLOBALS
    p1, p2 = ex.STEP1_PLANES * cells, (ex.STEP1_PLANES + ex.STEP2_PLANES) * cells
    for steps in (1, 2):
        part = data.positions(ai=games, extras=steps)
        xg = part["extra_globals"]
        xp = part["extra_planes"].reshape(len(xg), -1)
        fg = full["extra_globals"]
        fp = full["extra_planes"].reshape(len(fg), -1)
        upto_g, upto_p = (g1, p1) if steps == 1 else (fg.shape[1], p2)
        assert np.array_equal(xg[:, :upto_g], fg[:, :upto_g]) and (xg[:, upto_g:] == 0).all()
        assert np.array_equal(xp[:, :upto_p], fp[:, :upto_p]) and (xp[:, upto_p:] == 0).all()
        assert np.array_equal(part["extra_label_planes"], full["extra_label_planes"])
    assert np.array_equal(data.positions(ai=games, extras=3)["extra_planes"], full["extra_planes"])
    with pytest.raises(ValueError):
        core.Stream(ai=games, extras=1, effects=True)
    with pytest.raises(ValueError):
        core.Stream(ai=games, extras=4)
    pool = core.Pool([(77, [2, 3], 1, ["net:0", "ai:hard"])], slots=1, extras=1)
    xg, xp = pool.extras(0)
    assert (xg[:, g1:] == 0).all() and (xp.reshape(len(xg), -1)[:, p1:] == 0).all()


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


def test_step2_inputs(ai_positions):
    xg, xp, tiles = ai_positions["extra_globals"], ai_positions["extra_planes"], ai_positions["tiles"]
    assert xg.shape[1] == ex.STEP1_GLOBALS + ex.STEP2_GLOBALS
    assert xp.shape[1] == ex.STEP1_PLANES + ex.STEP2_PLANES + ex.STEP3_PLANES == core.EXTRA_PLANES
    g2, p2 = xg[:, ex.STEP1_GLOBALS:], xp[:, ex.STEP1_PLANES:ex.STEP1_PLANES + ex.STEP2_PLANES]
    assert (g2[:, 1] >= g2[:, 0]).all() and (g2[:, 2] >= 1).all()  # stars after income; the mover has a city
    explored = tiles[:, 0] > 0
    assert np.isin(p2[:, 3][explored], (10, 15, 40)).all() and (p2[:, 3][~explored] == 0).all()
    assert ((p2[:, 9] > 0) == (tiles[:, 14] > 0)).all()  # unit stats exactly where a unit is visible
    assert p2[:, 10].any() and set(np.unique(p2[:, 10:12])) <= {0, 1}  # enemy memory
    travel = p2[:, 12]
    mine = (tiles[:, 14] > 0) & (travel == 1)  # cost 0 where my own units stand
    assert mine.any() and travel.max() <= 30 and (travel > 0).mean() > 0.5
    # version 1 reads only the step-1 part, so step-1 networks see the same inputs as before
    x1, g1 = ex.encode_extra(torch.from_numpy(xg[:8]), torch.from_numpy(xp[:8]), version=1)
    x2, g2t = ex.encode_extra(torch.from_numpy(xg[:8]), torch.from_numpy(xp[:8]), version=2)
    assert (x1.shape[1], g1.shape[1]) == ex.extra_dims(1) and (x2.shape[1], g2t.shape[1]) == ex.extra_dims(2)
    assert torch.equal(x2[:, :x1.shape[1]], x1) and torch.equal(g2t[:, :g1.shape[1]], g1)


def test_step1_network_grows_into_step2():
    old = PolicyValueNet(ModelConfig(*dims(extras=1), blocks=2, extras=1))
    new = PolicyValueNet(ModelConfig(*dims(extras=2), blocks=2, extras=2))
    kept = load_partial(new, old.state_dict())
    assert kept == ["price_fc.weight", "price_fc.bias"] or set(kept) == {"price_fc.weight", "price_fc.bias"}
    b = next(data.iterate(ai=data.ai_games(1, seed=6), batch_size=16, shuffle=False, extras=True))
    old.eval(), new.eval()
    xg, xp = b.extra["globals"], b.extra["planes"]
    with torch.no_grad():
        l1, v1, _ = old(*features(b.tiles, b.scalars, b.players, b.tech, None, xg, xp, version=1), b.moves,
                        b.move_pos, aux=True)
        l2, v2, _ = new(*features(b.tiles, b.scalars, b.players, b.tech, None, xg, xp, version=2), b.moves,
                        b.move_pos, aux=True)
    assert torch.allclose(l1, l2, atol=1e-5) and torch.allclose(v1, v2, atol=1e-5)


def test_move_effects():
    P = data.positions(ai=data.ai_games(6, seed=5), workers=4, extras=True, effects=True)
    moves = P["moves"]
    assert moves.shape[1] == 6 + core.EFFECTS
    kind, price, fx = moves[:, 0], moves[:, 5], moves[:, 6:]
    stars, dealt, explored = fx[:, 0], fx[:, 6], fx[:, 8]
    for k in (5, 8):  # train and research cost exactly their price
        rows = kind == k
        assert rows.any() and (stars[rows] == -price[rows]).all()
    attack = kind == 2
    # a badly hurt attacker can round its damage down to 0 (and die to the counter-attack, unless it shoots from range)
    assert attack.any() and (dealt[attack] > 0).mean() > 0.9
    move = kind == 6
    assert (stars[move] == 0).all() and (explored[move] >= 0).all() and explored[move].any()
    for k in (14, core.RESIGN):  # ruins (random) and resigning get no preview
        assert (fx[kind == k] == 0).all()
    planes = P["extra_planes"][:, ex.STEP1_PLANES + ex.STEP2_PLANES:]
    assert planes.shape[1] == ex.STEP3_PLANES and planes[:, 0].any() and planes[:, 2].any()


def test_pool_effects_line_up_with_rows():
    games = [(91, [2, 3], 1, ["net:0", "ai:hard"])]
    pool = core.Pool(games, slots=1, extras=True)
    ids, tiles, scalars, players, tech, offsets, rows = pool.observe(0)
    fx = pool.effects(0)
    assert fx.shape == (len(rows), core.EFFECTS)
    train = rows[:, 0] == 5
    assert (fx[train, 0] == -rows[train, 5]).all()


def test_step2_network_grows_into_step3():
    old = PolicyValueNet(ModelConfig(*dims(extras=2), blocks=2, extras=2))
    new = PolicyValueNet(ModelConfig(*dims(extras=3), blocks=2, extras=3))
    kept = load_partial(new, old.state_dict())
    assert set(kept) == {"effect_fc.weight", "effect_fc.bias"}
    b = next(data.iterate(ai=data.ai_games(1, seed=6), batch_size=16, shuffle=False, extras=True, effects=True))
    old.eval(), new.eval()
    xg, xp = b.extra["globals"], b.extra["planes"]
    with torch.no_grad():
        l2, v2, _ = old(*features(b.tiles, b.scalars, b.players, b.tech, None, xg, xp, version=2), b.moves,
                        b.move_pos, aux=True)
        l3, v3, _ = new(*features(b.tiles, b.scalars, b.players, b.tech, None, xg, xp, version=3), b.moves,
                        b.move_pos, aux=True)
    assert torch.allclose(l2, l3, atol=1e-5) and torch.allclose(v2, v3, atol=1e-5)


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


def test_raw_forward_equals_forward_on_the_encoded_inputs():
    net = PolicyValueNet(ModelConfig(*dims(extras=2), blocks=2, attention=1, extras=2)).eval()
    torch.manual_seed(0)
    with torch.no_grad():
        for p in net.parameters():
            p.add_(torch.randn_like(p) * 0.05)  # the zero-initialised layers too
    b = next(data.iterate(ai=data.ai_games(1, seed=6), batch_size=16, shuffle=False, extras=True))
    xg, xp = b.extra["globals"], b.extra["planes"]
    with torch.no_grad():
        l1, v1 = net(*features(b.tiles, b.scalars, b.players, b.tech, None, xg, xp, version=2), b.moves, b.move_pos)
        l2, v2 = net.raw_forward((b.tiles, b.scalars, b.players, b.tech, None, xg, xp), b.moves, b.move_pos)
    assert torch.equal(l1, l2) and torch.equal(v1, v2)
