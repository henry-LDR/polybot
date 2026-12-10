"""Search inside the turn (rust/src/search.rs, polybot/search.py): lines never show the mover anything new, the pool
is left as it was, and a searching agent plays whole games."""
import numpy as np
import pytest
import torch

core = pytest.importorskip("polybot_core")

from polybot.agent import Agent  # noqa: E402
from polybot.encoding import dims  # noqa: E402
from polybot.model import ModelConfig, PolicyValueNet  # noqa: E402
from polybot.play import play  # noqa: E402
from polybot.search import Searcher  # noqa: E402


def advance(pool, turns: int):
    """Play the network seats by always taking the first row, until every game reaches `turns` decisions."""
    for _ in range(turns):
        ids, *_ , offsets, rows = pool.observe(0)
        if len(ids) == 0:
            break
        pool.act(ids.tolist(), [0] * len(ids))


def test_lines_show_nothing_new_and_leave_the_pool_alone():
    games = [(500 + k, [2 + k, 9], 1 + k % 6, ["net:0", "ai:hard"]) for k in range(4)]
    pool = core.Pool(games, slots=4, extras=True)
    advance(pool, 40)
    ids, tiles, scalars, players, tech, offsets, rows = pool.observe(0)
    n = len(ids)
    firsts = [list(range(min(5, offsets[i + 1] - offsets[i]))) for i in range(n)]
    lines = pool.fork(0, firsts, max_steps=6)
    rng = np.random.default_rng(0)
    while lines.live() > 0:
        lids, _, _, _, _, loff, lrows = lines.observe()
        picks = [int(rng.integers(loff[i + 1] - loff[i])) for i in range(len(lids))]
        lines.act(lids.tolist(), picks)
    status, steps = (np.array(list(a)) for a in lines.status())
    assert len(status) == sum(len(f) for f in firsts) and (status != core.LINE_LIVE).all()
    roots = np.array(lines.roots())
    _, ftiles, *_ = lines.final_views()
    explored_root = tiles[:, 0] > 0
    explored_line = ftiles[:, 0] > 0
    assert (explored_line == explored_root[roots]).all()  # no line explored a tile
    assert (status == core.LINE_REVEAL).any() and steps.max() > 1
    xg, xp = lines.final_extras()
    assert xg.shape == (len(status), core.EXTRA_GLOBALS)
    again = pool.observe(0)
    assert np.array_equal(again[1], tiles) and np.array_equal(again[6], rows)  # the pool did not change


def test_searching_agent_plays_games():
    torch.manual_seed(0)
    model = PolicyValueNet(ModelConfig(*dims(), blocks=1, channels=16)).eval()
    agent = Searcher(Agent(None, torch.device("cpu"), model=model, name="tiny"), width=3, depth=3)
    games = [(700 + k, [3, 5], 1, ["net:0", "ai:easy"]) for k in range(2)]
    results = play(games, [agent], max_turns=6)
    assert len(results) == 2 and agent.stats["decisions"] > 0 and agent.stats["lines"] >= agent.stats["decisions"]
