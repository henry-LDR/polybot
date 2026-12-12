"""The learning step on positions played by an older policy. Decoupled PPO (is_trunc) is plain PPO when the positions
are fresh, and stays bounded when they are stale; plain PPO against a stale playing policy is what blew up the 1M-game
self-play run."""
import types

import numpy as np
import torch

import polybot_core as core
from polybot.agent import RESIGN, raw_batch
from polybot.encoding import dims
from polybot.model import ModelConfig, PolicyValueNet, segment_log_softmax
from polybot.ppo_pool import update
from polybot.selfplay import join


def rollout(games=64, steps=40):
    """Positions of random self-play, in the pool's layout, with the picked rows."""
    pool = core.Pool([(800 + i, [2, 3], i % 3, ["net:0", "net:0"]) for i in range(games)], slots=games, max_turns=10)
    rng, parts = np.random.default_rng(0), []
    for _ in range(steps):
        pool.finished()
        for net in pool.waiting():
            ids, tiles, scalars, players, tech, offsets, rows = pool.observe(net)
            picks = rng.integers(0, np.diff(offsets))
            parts.append({"tiles": tiles, "scalars": scalars, "players": players, "tech": tech, "offsets": offsets,
                          "rows": rows, "pick": picks.astype(np.int64)})
            pool.act(ids.tolist(), picks.tolist())
    return join(parts)


def learner(seed=0):
    torch.manual_seed(seed)
    net = PolicyValueNet(ModelConfig(*dims(), channels=16, blocks=1)).eval()
    with torch.no_grad():
        for p in net.parameters():
            p.add_(torch.randn_like(p) * 0.05)
    opt = torch.optim.SGD(net.parameters(), lr=1e-3)
    return types.SimpleNamespace(model=net, device=torch.device("cpu"), dtype=None, opt=opt,
                                 scaler=torch.amp.GradScaler("cuda", enabled=False), clone=None)


def logp_of_picks(net, ro):
    n = len(ro["pick"])
    t, s, p, te, moves, move_pos, c, flat_start = raw_batch(
        (ro["tiles"], ro["scalars"], ro["players"], ro["tech"]), ro["offsets"], ro["rows"], np.arange(n), torch.device("cpu"))
    with torch.no_grad():
        logits, _ = net.raw_forward((t, s, p, te, None, None, None), moves, move_pos)
    logits = logits.float().masked_fill(moves[:, 0] == RESIGN, -1e4)  # as the learning step does
    return segment_log_softmax(logits, move_pos, n)[torch.as_tensor(flat_start + ro["pick"])].numpy()


def args(is_trunc, n):
    return types.SimpleNamespace(epochs=1, minibatch=n, clip=0.2, value_coef=0.5, ent_coef=0.0, kl_coef=0.0,
                                 is_trunc=is_trunc)


def test_decoupled_ppo_is_plain_ppo_on_fresh_positions_and_bounded_on_stale_ones():
    ro = rollout()
    n = len(ro["pick"])
    assert n > 50
    rng = np.random.default_rng(1)
    adv = rng.normal(size=n).astype(np.float32)
    ret = rng.uniform(size=n).astype(np.float32)
    ro["logp"] = logp_of_picks(learner().model, ro)  # played by the current policy
    plain, dec = update(learner(), ro, adv, ret, args(0, n)), update(learner(), ro, adv, ret, args(1.0, n))
    assert abs(plain["pg"] - dec["pg"]) < 1e-5 and dec["is_w"] > 0.999
    ro["logp"] = ro["logp"] - rng.exponential(3.0, size=n).astype(np.float32)  # played by a policy far from it
    plain, dec = update(learner(), ro, adv, ret, args(0, n)), update(learner(), ro, adv, ret, args(1.0, n))
    assert np.isfinite(dec["pg"]) and dec["is_w"] <= 1.0
    assert abs(dec["pg"]) <= np.abs((adv - adv.mean()) / adv.std()).mean() + 1e-4
    assert abs(plain["pg"]) > 5 * abs(dec["pg"])  # ratios of exp(3) and more against the playing policy
