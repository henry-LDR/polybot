"""Search inside the turn (item 28 of docs/mechanics_and_ideas.md), kept honest (rust/src/search.rs).

Before each move, the policy's `width` best moves are tried on copies of the game. Each copy is played on with the
policy's own best moves until the line stops: the mover ends its turn, `depth` moves have been played, or the next
move would show something the mover does not know yet (a new tile, an enemy unit coming into view, a tribe met, or
the random reward of ruins). The value scores where each line stops, and the first move of the best line is played.
A first move that itself would reveal something cannot be scored that way, so it gets the value of the position as
it is now. The policy's own choice is kept unless another line scores at least `margin` higher.

    from polybot.search import Searcher
    agent = Searcher(Agent(path, device), width=6, depth=8)   # plays through polybot.play like an Agent
"""
from __future__ import annotations

import numpy as np
import torch


class Searcher:
    def __init__(self, agent, width: int = 6, depth: int = 8, margin: float = 0.01):
        self.agent, self.width, self.depth, self.margin = agent, width, depth, margin
        self.model, self.name, self.extras = agent.model, f"{agent.name}+search", agent.extras
        self.stats = {"decisions": 0, "changed": 0, "lines": 0, "steps": 0}

    def _views(self, lines, final: bool):
        if final:
            ids, t, s, p, te = lines.final_views()
            return ids, (t, s, p, te) + (lines.final_extras() if self.extras else ())
        ids, t, s, p, te, offsets, rows = lines.observe()
        views = (t, s, p, te) + (lines.extras() if self.extras else ())
        if self.extras >= 3:
            rows = np.concatenate([rows, lines.effects().astype(rows.dtype)], axis=1)
        return ids, views, offsets, rows

    @torch.no_grad()
    def act_pool(self, pool, net: int, views, offsets, rows, n: int):
        """Row index for each of the `n` positions waiting on `net` (as `pool.observe(net)` gave them), and the
        value of each as it is now."""
        import polybot_core as core

        slots = np.arange(n)
        logits, move_pos, flat_start, root_v = self.agent.scores(views, offsets, rows, slots)
        logits, move_pos, root_v = logits.cpu().numpy(), move_pos.cpu().numpy(), root_v.cpu().numpy()
        firsts = []
        for i in range(n):
            lo, hi = offsets[i], offsets[i + 1]
            order = np.argsort(-logits[lo:hi], kind="stable")
            order = [int(j) for j in order if logits[lo + j] > -1e3][:self.width]  # never Resign
            firsts.append(order or [int(np.argmax(logits[lo:hi]))])
        lines = pool.fork(net, firsts, max_steps=self.depth)
        while lines.live() > 0:
            ids, lviews, loffsets, lrows = self._views(lines, final=False)
            pick, _ = self.agent.act(lviews, loffsets, lrows, np.arange(len(ids)))
            lines.act(ids.tolist(), pick.tolist())
        status, steps = (np.array(list(a), np.int64) for a in lines.status())  # Rust's Vec<u8> arrives as bytes
        roots = np.asarray(lines.roots())
        ids, fviews = self._views(lines, final=True)
        value = self.agent.values(fviews, np.arange(len(ids)))
        value[status == core.LINE_WON] = 1.0
        value[status == core.LINE_LOST] = 0.0
        blind = (steps == 0) & np.isin(status, [core.LINE_REVEAL, core.LINE_FAILED])
        value[blind] = root_v[roots[blind]]
        picks = np.zeros(n, np.int64)
        k = 0
        for i in range(n):
            cand = firsts[i]
            v = value[k:k + len(cand)]
            best = int(np.argmax(v))
            choice = cand[best] if v[best] > v[0] + self.margin else cand[0]
            picks[i] = choice
            self.stats["changed"] += int(choice != cand[0])
            k += len(cand)
        self.stats["decisions"] += n
        self.stats["lines"] += len(status)
        self.stats["steps"] += int(steps.sum())
        return picks, root_v

    def act(self, views, offsets, rows, slots, rng=None):
        """Without a pool to copy games from, play as the network alone."""
        return self.agent.act(views, offsets, rows, slots, rng)
