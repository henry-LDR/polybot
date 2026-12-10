"""Benchmarks on the Rust pool: networks against the built-in AI, and against each other.

    from polybot.bench import vs_ai, round_robin
    vs_ai({"original": agent0, "deeper": agent1}, seeds=24)       # every network plays the same games

Each seed is played twice with the seats swapped (seeds 900,000 + k: the arena's games, never used in training;
tribes and map type from polybot.arena.setup), Might on 14 x 14 maps. A game still going at `max_turns` is a draw.
Score = (wins + draws / 2) / games, from the network's side. Several networks share one pool, so the built-in AI's
moves and every network's forward passes are batched together.
"""
from __future__ import annotations

import itertools
import math
import random

import torch

from polybot.play import play

SEED_BASE = 900_000
TRIBES = list(range(2, 18))
MAPS = [1, 2, 3, 4, 5, 6]


def setup(seed: int) -> tuple[list[int], int]:
    """Tribes and map type of an arena seed (as polybot.arena.setup)."""
    r = random.Random(f"arena-{seed}")
    return r.sample(TRIBES, 2), r.choice(MAPS)


def _tally(results, who) -> dict:
    out = {}
    for name in who:
        w = l = d = 0
        for g, seat in who[name]:
            win = results[g]["winner"]
            if win == 0:
                d += 1
            elif win == seat:
                w += 1
            else:
                l += 1
        n = w + l + d
        s = (w + d / 2) / max(n, 1)
        out[name] = {"score": round(s, 4), "won": w, "lost": l, "drawn": d, "games": n,
                     "stderr": round(math.sqrt(max(s * (1 - s), 1e-9) / max(n, 1)), 4)}
    return out


def _with_eval(agents: dict, fn):
    """Run `fn` with every network in eval mode (batch norm on running statistics), then restore its mode."""
    modes = {k: a.model.training for k, a in agents.items()}
    for a in agents.values():
        a.model.eval()
    try:
        with torch.no_grad():
            return fn()
    finally:
        for k, a in agents.items():
            a.model.train(modes[k])


def vs_ai(agents: dict, seeds: int = 24, ai: str = "crazy", seed_base: int = SEED_BASE, max_turns: int = 60,
          workers: int = 0, slots: int = 512) -> dict:
    """Every agent plays `seeds` seeds x both seats against the built-in AI; per agent its score and W-L-D."""
    names = list(agents)
    games, who = [], {n: [] for n in names}
    for k, name in enumerate(names):
        for s in range(seed_base, seed_base + seeds):
            tribes, mp = setup(s)
            for seat in (1, 2):
                seats = [f"net:{k}", f"ai:{ai}"] if seat == 1 else [f"ai:{ai}", f"net:{k}"]
                who[name].append((len(games), seat))
                games.append((s, tribes, mp, seats))
    results = _with_eval(agents, lambda: play(games, [agents[n] for n in names], slots=slots, max_turns=max_turns,
                                              workers=workers))
    return _tally(results, who)


def round_robin(agents: dict, seeds: int = 50, seed_base: int = SEED_BASE, max_turns: int = 60, workers: int = 0,
                slots: int = 512) -> dict:
    """Every pair of agents plays `seeds` seeds x both seats; `{"a vs b": score of a, ...}`."""
    names = list(agents)
    games, who = [], {}
    for i, j in itertools.combinations(range(len(names)), 2):
        key = f"{names[i]} vs {names[j]}"
        who[key] = []
        for s in range(seed_base, seed_base + seeds):
            tribes, mp = setup(s)
            for seat in (1, 2):
                seats = [f"net:{i}", f"net:{j}"] if seat == 1 else [f"net:{j}", f"net:{i}"]
                who[key].append((len(games), seat))
                games.append((s, tribes, mp, seats))
    results = _with_eval(agents, lambda: play(games, [agents[n] for n in names], slots=slots, max_turns=max_turns,
                                              workers=workers))
    return _tally(results, who)
