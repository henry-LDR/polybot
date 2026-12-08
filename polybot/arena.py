"""Matches between trained models and against the built-in AI.

    python -m polybot.arena --models A=runs/A/ckpt_best.pt,B=runs/B/ckpt_best.pt --round-robin --vs crazy \
        --seeds 200 --out results/raw_clones.json

Each pairing plays every seed twice with the seats swapped (seed range 900000+, never used in training), Might on
14 x 14 maps, tribes and map type drawn from the seed. Models play their top move unless --temperature is set. A game
still going at --max-turns is scored a draw (counted apart), as is one cut off by the engine's action limit.

Each pairing also reports opening numbers per side, read from the positions the games pass through (no extra
games): income at turn 8 (stars gained at the start of the turn), tiles explored at turn 6, and at turn 10 the
cities, sum of city levels, score and the units on the board by type.
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import random
import time

import numpy as np
import torch

from polybot.agent import Agent

MIGHT, PLAYING, ENDED = 4, 1, 2
TRIBES = list(range(2, 18))
MAPS = [1, 2, 3, 4, 5, 6]
CITY = 1  # improvement id of a city
UNIT_NAMES = {1: "scout", 2: "warrior", 3: "rider", 4: "knight", 5: "defender", 8: "catapult", 9: "archer",
              10: "mindbender", 11: "swordsman", 12: "giant", 13: "bunny", 15: "polytaur", 17: "dragonegg",
              18: "babydragon", 19: "firedragon", 20: "amphibian", 21: "tridention", 22: "mooni", 23: "battlesled",
              24: "icefortress", 25: "icearcher", 26: "crab", 27: "gaami", 28: "hexapod", 29: "doomux", 30: "phychi",
              31: "kiton", 32: "exida", 33: "centipede", 34: "segment", 35: "raychi", 36: "shaman", 37: "dagger",
              38: "cloak", 39: "cloak_boat", 40: "pirate", 41: "bombership", 42: "scoutship", 43: "transportship",
              44: "rammership", 45: "juggernaut", 46: "mermaidwarrior", 47: "mermaidarcher", 48: "mermaidswordsman",
              49: "mermaiddefender", 50: "mermaidcloak", 51: "mermaiddagger", 52: "jelly", 53: "shark", 54: "siren",
              55: "aquapult", 56: "boomchi", 57: "island", 58: "ciru", 59: "mantis", 60: "bugegg", 61: "moth",
              62: "larva"}


def setup(seed: int, maps=MAPS) -> tuple[list[int], int]:
    r = random.Random(f"arena-{seed}")
    return r.sample(TRIBES, 2), r.choice(maps)


def run_games(games: list[dict], side: int = 14, workers: int = 16, max_turns: int = 60,
              action_limit: int = 3000) -> list[dict]:
    """Play `games` ({seed, seats: [controller of player 1, of player 2]}; a controller is an Agent or a built-in AI
    difficulty name) to the end; returns per game the winning seat (0: none), turns and how it ended."""
    from polytopia_sim import engine_fast as ef

    n = len(games)
    b = ef.Batch(n, size=side, workers=workers)
    for i, g in enumerate(games):
        tribes, mp = g.get("tribes"), g.get("map")
        if tribes is None:
            tribes, mp = setup(g["seed"])
        b.reset([i], [g["seed"]], tribes, map=mp, mode=MIGHT, action_limit=action_limit)
        for seat, c in enumerate(g["seats"], 1):
            if isinstance(c, str):
                b.set_ai([i], seat, c)
    stopped = np.zeros(n, bool)  # reached the turn limit
    last_turn = np.zeros(n, np.int64)
    seen_turn = np.full((n, 3), -1, np.int64)  # [game, seat]: turn and stars at that seat's latest decision
    seen_stars = np.zeros((n, 3), np.int64)
    stats: list[dict] = [{1: {}, 2: {}} for _ in range(n)]
    while True:
        status = b.status()
        views = b.views()
        scalars = views[1]
        live = np.flatnonzero((status == PLAYING) & ~stopped)
        last_turn[live] = scalars[live, 1]
        opening_stats(views, live, seen_turn, seen_stars, stats)
        over = live[scalars[live, 1] >= max_turns]
        stopped[over] = True
        live = live[scalars[live, 1] < max_turns]
        if len(live) == 0:
            break
        offsets, rows = b.moves()
        picks = np.full(n, -1, np.int64)
        ai_slots: list[int] = []
        by_agent: dict[int, tuple[Agent, list[int]]] = {}
        for s in live:
            c = games[s]["seats"][int(scalars[s, 0]) - 1]
            if isinstance(c, str):
                ai_slots.append(int(s))
            else:
                by_agent.setdefault(id(c), (c, []))[1].append(int(s))
        for agent, slots in by_agent.values():
            sl = np.array(slots)
            picks[sl] = agent.act(views, offsets, rows, sl)[0]
        if (picks >= 0).any():
            b.step(picks.tolist())
        if ai_slots:
            b.step_ai(ai_slots)
    status, winner = b.status(), b.winner()
    out = []
    for i in range(n):
        if stopped[i]:
            how, w = "turn limit", 0
        elif status[i] == ENDED:
            how, w = "ended", int(winner[i])
        else:
            how, w = ef.STATUS[int(status[i])], 0
        out.append({"seed": games[i]["seed"], "winner": w, "turns": int(last_turn[i]), "how": how, "stats": stats[i]})
    return out


def opening_stats(views, live: np.ndarray, seen_turn: np.ndarray, seen_stars: np.ndarray, stats: list[dict]) -> None:
    """At each seat's first decision of turns 6, 8 and 10, note the numbers in the module docstring."""
    tiles, scalars, players = views[0], views[1], views[2]
    seat, turn, stars = scalars[live, 0].astype(np.int64), scalars[live, 1].astype(np.int64), scalars[live, 2]
    prev = seen_turn[live, seat]
    first = turn != prev
    for k in np.flatnonzero(first & np.isin(turn, (6, 8, 10))):
        s, me, t = int(live[k]), int(seat[k]), int(turn[k])
        st = stats[s][me]
        if t == 6:
            st["explored6"] = int((tiles[s, 0] > 0).sum())
        elif t == 8 and prev[k] == 7:
            st["income8"] = int(stars[k] - seen_stars[s, me])
        elif t == 10:
            mine = tiles[s, 14] == me
            kinds, counts = np.unique(tiles[s, 13][mine & (tiles[s, 13] > 0)], return_counts=True)
            st["units10"] = {UNIT_NAMES.get(int(u), str(int(u))): int(c) for u, c in zip(kinds, counts)}
            city = (tiles[s, 4] == CITY) & (tiles[s, 6] == me)
            st["cities10"] = int(city.sum())
            st["city_levels10"] = int(tiles[s, 5][city].clip(min=0).sum())
            st["score10"] = int(players[s, 0, 3])
    seen_turn[live, seat] = turn
    seen_stars[live, seat] = stars


def summarize_stats(per_game: list[dict]) -> dict:
    """Means over the games that reached each turn; unit counts are per game that reached turn 10."""
    out: dict = {}
    for key in ("income8", "explored6", "cities10", "city_levels10", "score10"):
        vals = [g[key] for g in per_game if key in g]
        if vals:
            out[key] = round(float(np.mean(vals)), 2)
    with_units = [g["units10"] for g in per_game if "units10" in g]
    if with_units:
        total: dict[str, int] = {}
        for u in with_units:
            for name, c in u.items():
                total[name] = total.get(name, 0) + c
        out["units10"] = {name: round(c / len(with_units), 2) for name, c in sorted(total.items(), key=lambda x: -x[1])}
        out["units10_total"] = round(sum(total.values()) / len(with_units), 2)
    out["games_reaching_turn10"] = len(with_units)
    return out


def match(a, b, seeds: list[int], **kw) -> dict:
    """`a` against `b` (Agents or AI difficulty names), each seed twice with seats swapped; scores from a's side."""
    games = [{"seed": s, "seats": [a, b]} for s in seeds] + [{"seed": s, "seats": [b, a]} for s in seeds]
    res = run_games(games, **kw)
    w = l = d = 0
    hows: dict[str, int] = {}
    turns = []
    side_stats: dict[str, list] = {"a": [], "b": []}
    for g, r in zip(games, res):
        hows[r["how"]] = hows.get(r["how"], 0) + 1
        turns.append(r["turns"])
        a_seat = 1 if g["seats"][0] is a else 2
        side_stats["a"].append(r["stats"][a_seat])
        side_stats["b"].append(r["stats"][3 - a_seat])
        if r["winner"] == 0:
            d += 1
        elif r["winner"] == a_seat:
            w += 1
        else:
            l += 1
    n = w + l + d
    score = (w + 0.5 * d) / n
    se = math.sqrt(max(score * (1 - score), 1e-9) / n)
    return {"games": n, "wins": w, "losses": l, "draws": d, "score": round(score, 4), "se": round(se, 4),
            "how": hows, "mean_turns": round(float(np.mean(turns)), 1),
            "opening": {"a": summarize_stats(side_stats["a"]), "b": summarize_stats(side_stats["b"])}}


def name_of(x) -> str:
    return x if isinstance(x, str) else x.name


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", required=True, help="NAME=checkpoint,...")
    ap.add_argument("--round-robin", action="store_true")
    ap.add_argument("--vs", default="", help="built-in AI difficulties to play, e.g. crazy,hard")
    ap.add_argument("--seeds", type=int, default=200)
    ap.add_argument("--seed-start", type=int, default=900000)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max-turns", type=int, default=60)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--out", required=True)
    ap.add_argument("--skip-existing", action="store_true",
                    help="skip pairings already in --out with the same number of games (same seeds and settings)")
    args = ap.parse_args(argv)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    agents = []
    for spec in args.models.split(","):
        name, path = spec.split("=", 1)
        agents.append(Agent(path, device, temperature=args.temperature, name=name))
    seeds = list(range(args.seed_start, args.seed_start + args.seeds))
    results = json.load(open(args.out)) if os.path.exists(args.out) else {}
    pairings = []
    if args.round_robin:
        pairings += list(itertools.combinations(agents, 2))
    for diff in [d for d in args.vs.split(",") if d]:
        pairings += [(a, diff) for a in agents]
    for a, b in pairings:
        key = f"{name_of(a)} vs {name_of(b)}"
        done = results.get(key)
        if args.skip_existing and done and done.get("games") == 2 * len(seeds) and "opening" in done:
            print(json.dumps({key: "already in " + args.out}), flush=True)
            continue
        t0 = time.time()
        r = match(a, b, seeds, max_turns=args.max_turns, workers=args.workers)
        r["secs"] = round(time.time() - t0, 1)
        results[key] = r
        print(json.dumps({key: r}), flush=True)
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        json.dump(results, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
