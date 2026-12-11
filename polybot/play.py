"""Play games on the Rust pool (polybot_core.Pool): Rust plays the built-in AI and keeps every slot busy; Python only
runs the networks, one batched forward pass per network per round.

    from polybot.play import play
    results = play(games, agents)   # games: [(seed, tribes, map, ["net:0", "ai:crazy"])], agents: [Agent, ...]
"""
from __future__ import annotations

import time

import numpy as np


def play(games, agents, slots: int = 512, max_turns: int = 60, action_limit: int = 3000, workers: int = 0,
         record: bool = False, side: int = 14, mode: int = 4, progress: float | None = None) -> list[dict]:
    """Play `games` to the end with `agents[k]` as "net:k"; returns one dict per game, in the order of `games`."""
    import polybot_core as core

    steps = max((int(getattr(a, "extras", 0) or 0) for a in agents), default=0)  # extra inputs' steps (0 for none)
    kw = {"extras": steps} if steps else {}
    pool = core.Pool(games, slots=slots, side=side, mode=mode, max_turns=max_turns, action_limit=action_limit,
                     workers=workers, record=record, **kw)
    out: list[dict] = list(pool.finished())
    t0 = last = time.time()
    while pool.pending() > 0:
        nets = pool.waiting()
        if not nets:
            raise RuntimeError("games are pending but no network has a position waiting")
        for k in nets:
            ids, tiles, scalars, players, tech, offsets, rows = pool.observe(k)
            if len(ids) == 0:
                continue
            views = (tiles, scalars, players, tech)
            if getattr(agents[k], "extras", False):
                views += pool.extras(k)
            if getattr(agents[k], "extras", 0) >= 3:  # each move's effects, as extra columns (polybot.extras)
                rows = np.concatenate([rows, pool.effects(k).astype(rows.dtype)], axis=1)
            if hasattr(agents[k], "act_pool"):  # searches on copies of the pool's games (polybot.search)
                pick, value = agents[k].act_pool(pool, k, views, offsets, rows, len(ids))
            else:
                pick, value = agents[k].act(views, offsets, rows, np.arange(len(ids)))
            pool.act(ids.tolist(), pick.tolist(), None, value.astype(np.float32).tolist() if record else None)
        out.extend(pool.finished())
        if progress and time.time() - last > progress:
            last = time.time()
            print(f"{len(out)}/{len(games)} games, {last - t0:.0f}s", flush=True)
    out.sort(key=lambda g: g["game"])
    return out
