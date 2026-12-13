"""A NaN can neither reach the weights through a learning step nor crash play: self-play run 2 died at update 60 on a
device-side assert, sampling from a network whose scores were NaN."""
import numpy as np
import pytest
import torch

import polybot_core as core
from polybot.ppo_pool import BadPolicy, policy_finish, policy_launch, update
from tests.test_update_stale import args, learner, logp_of_picks, rollout


def finite(net) -> bool:
    return all(bool(torch.isfinite(p).all()) for p in net.state_dict().values() if torch.is_floating_point(p))


@pytest.mark.parametrize("prox", [True, False])
def test_a_minibatch_with_a_nan_is_stepped_with_a_zero_gradient(prox):
    ro = rollout()
    n = len(ro["pick"])
    rng = np.random.default_rng(3)
    adv, ret = rng.normal(size=n).astype(np.float32), rng.uniform(size=n).astype(np.float32)
    ro["logp"] = logp_of_picks(learner().model, ro)
    ro["logp"][5] = np.nan  # one bad position: its minibatch's loss and gradient are NaN
    l = learner(prox=prox)
    before = {k: v.clone() for k, v in l.model.state_dict().items()}
    mb = next(m for m in range(n // 4, 0, -1) if n % m == 0)  # no short minibatch left out: position 5 is trained
    assert mb >= 8
    stats = update(l, ro, adv, ret, args(1.0, n, minibatch=mb))
    assert finite(l.model)
    assert stats["skipped"] == 1
    assert all(np.isfinite(v) for v in stats.values())
    assert any(not torch.equal(before[k], v) for k, v in l.model.state_dict().items())  # the other minibatches stepped


def test_play_reports_a_nan_network_instead_of_a_device_assert():
    pool = core.Pool([(900 + i, [2, 3], i % 3, ["net:0", "net:0"]) for i in range(8)], slots=8, max_turns=10)
    pool.finished()
    net = pool.waiting()[0]
    ids, tiles, scalars, players, tech, offsets, rows = pool.observe(net)
    model = learner().model
    views = (tiles, scalars, players, tech)
    pick, logp, value = policy_finish(policy_launch(model, views, offsets, rows, torch.device("cpu"), None))
    assert len(pick) == len(ids) and np.isfinite(logp).all() and (pick < np.diff(offsets)).all()
    with torch.no_grad():
        next(model.parameters()).fill_(float("nan"))
    with pytest.raises(BadPolicy) as e:  # an index past the end before: on a GPU, an assert that ends the process
        policy_finish(policy_launch(model, views, offsets, rows, torch.device("cpu"), None))
    assert e.value.bad.all()
