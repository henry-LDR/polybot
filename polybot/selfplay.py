"""Self-play at scale for one network: thousands of games at once, learning as games finish.

    python -m polybot.selfplay --init runs/step2/ppo/attention/ckpt_final.pt --out runs/selfplay --games 1000000

polybot/ppo_pool.py plays a round of 64 games per network, waits for every one of them to end, then learns; each
network call then sees a few dozen positions and the machine mostly waits. Here one network keeps `--concurrent` games
going at all times (a new game starts as soon as one ends), and each time `--games-per-update` games have ended it
learns from them while the other games carry on with the updated network: their earlier moves keep the
log-probabilities they were played with, and PPO's clipped ratio accounts for the difference.

Games: Might, 14 x 14, tribes and map drawn per game. An `--ai-frac` share is against a built-in AI (one of
`--ai-levels`, in a random seat; its moves are made in Rust). Of the rest, a `--pool-frac` share is against a frozen
opponent (the starting network, plus a snapshot every `--snapshot-every` updates, the latest `--max-opponents` of them;
one of them per batch of games, so that it too plays in large batches); in both, only the learner's seat is training
data. The rest is self-play with both seats as training data. A `--train-frac` share of the learner's positions is kept for training
(every position still counts for the advantages), which saves memory and time per game. Reward: 1 for a win, 0 for a
loss, `--draw-reward` for each side when the game reaches `--max-turns` or the action limit (0.5 by default; with 0,
running out the clock is a loss for both, so a side that is behind gains nothing by stalling and the side ahead has
to finish the game, as the benchmark against Crazy asks). With `--adv-by-opponent` (the default), each update's
advantages are centred per kind of opponent (built-in AI, frozen network, self): the value head cannot tell early on
which it faces, so it guesses between them, and every move against the opponent it beats most often (Crazy) would
otherwise look good and every self-play move bad, whatever the move; the opponent is fixed before any move, so this
is an unbiased baseline. The means before centring go to metrics.jsonl as adv_ai, adv_pool, adv_self. Loss as in
ppo_pool: clipped PPO (decoupled, with
`--is-trunc`: the ratio against the policy as the update starts, as a game spans many updates and its first moves
were played by a policy many updates old; dual-clip, `--dual-clip`), BCE of the value
against the lambda-return, an entropy bonus, and KL(learner || starting network) over each position's legal moves (the
starting network's log-probs are computed in the update).

Play keeps the CPU and the GPU busy at once: the games are split into `--pools` batches, and while the GPU works out
the learner's moves for one batch, the CPU steps the others. With `--overlap` (the default on one machine) the update
on one round's games is not run on its own but a minibatch at a time between the play steps of the next round, paced
to finish by 80% of it, so the GPU is not left idle during either; play then uses weights at most one update behind
(PPO's clipped ratio, against the log-probs recorded in play, accounts for that). It is all one thread: nothing in the
update waits for the GPU, so a step only queues its work there.

Every `--bench-every` updates the network plays `--bench-seeds` x 2 games against Crazy (seeds from
`--bench-seed-base`, apart from the arena's); a new best score saves ckpt_best.pt. It stops after `--games` games,
`--hours` hours, or (with --patience) that many benchmarks in a row without a new best, and finishes with the best
weights as ckpt_final.pt and a benchmark on the arena's seeds.

Several machines (Colab runtimes, say) can train one network together: give each its own --out, the same --sync-dir
(a shared Drive folder) and its own --machine number, 0 for the lead. Each plays its own games and learns from them;
every --sync-every updates it writes its weights and game count to --sync-dir and replaces its weights with the average
of its own and the newest weights of every other machine heard from in the last --sync-stale minutes (without
waiting: a machine that is slow or gone is simply left out, and machines can join or leave at any time). A machine
starting from scratch first takes the average of the others, so a late joiner does not pull the network back to its
start. The lead runs the benchmarks, keeps the best, can stop on --total-games (summed over every machine), and when
it stops it writes STOP to --sync-dir, which stops the others. --games counts each machine's own games.

Writes to --out: metrics.jsonl (one line per update), ckpt_last.pt (every update: model, optimiser, progress),
snap_NNNN.pt, ckpt_best.pt, ckpt_final.pt, progress.json, DONE. Run the same command again after an interruption and
it resumes after the last update (games that were still being played are dropped).
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import time

import numpy as np
import torch

from polybot import bench
from polybot.agent import Agent, amp_dtype, load_model
from polybot.imitate import atomic_save, write_json
from polybot.ppo_pool import (MAPS, TRIBES, BadPolicy, _logp, cpu_steps, gae, policy_finish, policy_launch,
                              update_steps)

RAGGED = ("offsets", "rows")


def subset(part: dict, k: np.ndarray) -> dict:
    """Positions `k` of a part: its per-position arrays, plus its move rows and offsets when it has them."""
    out = {key: v[k] for key, v in part.items() if key not in RAGGED}
    if "offsets" in part:
        off = part["offsets"]
        starts, counts = off[k], off[k + 1] - off[k]
        total = int(counts.sum())
        first = np.repeat(np.cumsum(counts) - counts, counts)
        out["rows"] = part["rows"][np.repeat(starts, counts) + np.arange(total) - first]
        out["offsets"] = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
    return out


def join(parts: list[dict]) -> dict:
    """One part from several (offsets renumbered)."""
    if not parts:
        return {}
    out = {key: np.concatenate([p[key] for p in parts]) for key in parts[0] if key not in RAGGED}
    if "offsets" in parts[0]:
        out["rows"] = np.concatenate([p["rows"] for p in parts])
        counts = np.concatenate([np.diff(p["offsets"]) for p in parts])
        out["offsets"] = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
    return out


def opponent_kind(tag: tuple) -> str:
    """"ai", "pool" or "self", from a game's tag (learner seat or 0, opponent name)."""
    return "ai" if str(tag[1]).startswith("ai:") else "self" if tag[0] == 0 else "pool"


def center_by_opponent(adv: np.ndarray, games: np.ndarray, tags: dict, apply: bool = True) -> dict[str, float]:
    """Each kind of opponent's mean advantage over the positions of `games` (their games' numbers; `tags`: game ->
    tag), subtracted from `adv` in place when `apply`."""
    if len(games) == 0:
        return {}
    gids = np.array(sorted(tags), np.int64)
    kind = np.array([opponent_kind(tags[g]) for g in gids])[np.searchsorted(gids, games)]
    means = {}
    for k in ("ai", "pool", "self"):
        sel = kind == k
        if sel.any():
            means[k] = float(adv[sel].mean())
            if apply:
                adv[sel] -= means[k]
    return means


class Store:
    """Positions of games still being played, in the order they were played, until their games end.

    A part whose games end only in part keeps its arrays, with the positions still to come marked; it is copied down to
    those only once fewer than half are left, so each position is copied about once rather than at every update."""

    def __init__(self):
        self.parts: list[list] = []  # [part, positions not yet taken (None: all)]

    def add(self, part: dict):
        if len(part["game"]):
            self.parts.append([part, None])

    def __len__(self):
        return sum(len(p["game"]) if left is None else int(left.sum()) for p, left in self.parts)

    def take(self, games: np.ndarray) -> dict:
        """Remove and return (joined) the positions of `games`."""
        got, keep = [], []
        for p, left in self.parts:
            hit = np.isin(p["game"], games)
            if left is not None:
                hit &= left
            if hit.all():
                got.append(p)
                continue
            if hit.any():
                got.append(subset(p, np.flatnonzero(hit)))
                left = ~hit if left is None else left & ~hit
            if left is not None and not left.any():
                continue
            if left is not None and 2 * int(left.sum()) < len(left):
                p, left = subset(p, np.flatnonzero(left)), None
            keep.append([p, left])
        self.parts = keep
        return join(got)


class Learner:
    """The network being trained, the frozen starting network (for the KL term), the optimiser and progress."""

    def __init__(self, args, device, dtype):
        self.name, self.device, self.dtype, self.dir = "learner", device, dtype, args.out
        self.model, ck = load_model(args.init, device)
        self.clone, _ = load_model(args.init, device)
        self.clone.eval()
        if args.is_trunc > 0:  # the policy as each update starts (ppo_pool.update_steps copies it in)
            self.prox, _ = load_model(args.init, device)
            self.prox.eval()
        self.config = ck["config"]
        self.ck_args = dict(ck.get("args", {})) | {"selfplay": vars(args)}
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=args.lr, weight_decay=0.0)
        self.scaler = torch.amp.GradScaler("cuda", enabled=dtype == torch.float16)
        self.state = {"update": 0, "games": 0, "games_started": 0, "positions": 0, "trained": 0, "snapshots": [],
                      "secs": 0.0}
        last = os.path.join(self.dir, "ckpt_last.pt")
        if os.path.exists(last):
            ck = torch.load(last, map_location=device, weights_only=False)
            self.model.load_state_dict(ck["model"])
            self.opt.load_state_dict(ck["opt"])
            cpu_steps(self.opt)
            self.scaler.load_state_dict(ck["scaler"])
            self.state = ck["state"]
        self.model.eval()

    def save(self, which: str):
        weights = [v for v in self.model.state_dict().values() if torch.is_floating_point(v)]
        if not bool(torch.stack([torch.isfinite(v).all() for v in weights]).all()):  # one wait on the GPU
            raise RuntimeError(f"not saving {which}: the network has NaN or infinite weights (it resumes from the last)")
        atomic_save({"model": self.model.state_dict(), "opt": self.opt.state_dict(), "scaler": self.scaler.state_dict(),
                     "state": self.state, "config": self.config, "args": self.ck_args},
                    os.path.join(self.dir, f"{which}.pt"))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", required=True, help="checkpoint to start from (and to stay close to, with --kl-coef)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--games", type=int, default=1_000_000, help="stop after this many finished games")
    ap.add_argument("--hours", type=float, default=0.0, help="also stop after this many hours of this run (0: no limit)")
    ap.add_argument("--concurrent", type=int, default=2048, help="games played at once")
    ap.add_argument("--pools", type=int, default=2,
                    help="batches of games played in turn, so the CPU steps one while the GPU works on another")
    ap.add_argument("--chunk", type=int, default=8,
                    help="top-ups of a batch (each its share of --concurrent games) between changes of its opponent")
    ap.add_argument("--games-per-update", type=int, default=512)
    ap.add_argument("--overlap", type=int, default=1,
                    help="1: learn from each round between the play steps of the next (one machine only); 0: in turn")
    ap.add_argument("--train-frac", type=float, default=0.25, help="share of the learner's positions trained on")
    ap.add_argument("--ai-frac", type=float, default=0.0, help="share of games against a built-in AI")
    ap.add_argument("--ai-levels", default="crazy",
                    help="the built-in AIs for --ai-frac, comma-separated (easy, normal, hard, crazy), one per game")
    ap.add_argument("--adv-by-opponent", type=int, default=1,
                    help="1: centre each update's advantages per kind of opponent (built-in AI, frozen network, self)")
    ap.add_argument("--pool-frac", type=float, default=0.5,
                    help="share of the games not against a built-in AI that are against a frozen opponent")
    ap.add_argument("--snapshot-every", type=int, default=50, help="updates between snapshots added as opponents")
    ap.add_argument("--max-opponents", type=int, default=4, help="latest snapshots kept as opponents, besides the start")
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--minibatch", type=int, default=1024)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--is-trunc", type=float, default=1.0,
                    help="decoupled PPO: the ratio against the policy as the update starts, the loss weighted by "
                         "min(this, that policy's probability / the playing policy's); 0: plain PPO against the "
                         "playing policy")
    ap.add_argument("--dual-clip", type=float, default=3.0,
                    help="with --is-trunc: a negative advantage's objective held at this x the advantage (0: off)")
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--value-coef", type=float, default=0.5)
    ap.add_argument("--ent-coef", type=float, default=0.005)
    ap.add_argument("--kl-coef", type=float, default=0.02,
                    help="weight of KL(learner || starting network); 0 also skips running the starting network")
    ap.add_argument("--compile", type=int, default=-1,
                    help="compile the learner's trunk (polybot.model.PolicyValueNet.fast): 1 yes, 0 no, -1 on Linux GPUs")
    ap.add_argument("--max-turns", type=int, default=50)
    ap.add_argument("--draw-reward", type=float, default=0.5,
                    help="each side's reward for a game stopped at --max-turns or the action limit")
    ap.add_argument("--action-limit", type=int, default=3000)
    ap.add_argument("--bench-every", type=int, default=20, help="updates between benchmarks against Crazy")
    ap.add_argument("--bench-seeds", type=int, default=100)
    ap.add_argument("--bench-seed-base", type=int, default=950_000)
    ap.add_argument("--final-bench-seeds", type=int, default=100, help="x2 games on the arena's seeds at the end")
    ap.add_argument("--patience", type=int, default=0,
                    help="stop after this many benchmarks in a row without a new best (0: never)")
    ap.add_argument("--min-games", type=int, default=0, help="games played before --patience can stop the run")
    ap.add_argument("--workers", type=int, default=0, help="Rust threads (0: every core)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seed-base", type=int, default=40_000_000, help="first game seed (apart from other stages')")
    ap.add_argument("--sync-dir", default="", help="folder shared by the machines training this network together")
    ap.add_argument("--machine", type=int, default=0,
                    help="this machine's number with --sync-dir: 0 for the lead, any other for the rest")
    ap.add_argument("--sync-every", type=int, default=4, help="updates between averaging with the other machines")
    ap.add_argument("--sync-stale", type=float, default=30.0,
                    help="minutes without news after which a machine's weights are left out of the average")
    ap.add_argument("--total-games", type=int, default=0,
                    help="the lead stops once every machine's games add up to this many (0: no limit)")
    args = ap.parse_args(argv)

    import polybot_core as core

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True
    dtype = amp_dtype(device)
    os.makedirs(args.out, exist_ok=True)
    l = Learner(args, device, dtype)
    st = l.state
    compiled = args.compile == 1 or (args.compile == -1 and device.type == "cuda" and os.name == "posix")
    if compiled:
        l.model.fast()
        if args.kl_coef:
            l.clone.fast()
        if args.is_trunc > 0:
            l.prox.fast()
    together = bool(args.sync_dir)
    overlap = bool(args.overlap) and not together
    progress_path = os.path.join(args.out, "progress.json")
    progress = json.load(open(progress_path)) if os.path.exists(progress_path) else {}
    log = open(os.path.join(args.out, "metrics.jsonl"), "a")
    steps = int(l.model.cfg.extras or 0)
    kw = {"extras": steps} if steps else {}
    print(json.dumps({"device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
                      "precision": str(dtype or "fp32"), "cpus": os.cpu_count(), "resume_from_update": st["update"],
                      "games_done": st["games"]}), flush=True)

    def benchmark(seeds: int, seed_base: int) -> dict:
        return bench.vs_ai({"learner": Agent(None, device, model=l.model, name="learner")}, seeds=seeds,
                           seed_base=seed_base, workers=args.workers)["learner"]

    if together:
        os.makedirs(args.sync_dir, exist_ok=True)
        if args.machine != 0:
            args.bench_seeds = args.final_bench_seeds = 0  # machine 0 benchmarks for everyone
    stop_file = os.path.join(args.sync_dir, "STOP") if together else ""
    if together and args.machine == 0 and os.path.exists(stop_file):
        os.remove(stop_file)  # left by an earlier run on this folder

    def others_newest() -> list[dict]:
        """The newest weights of every other machine heard from in the last --sync-stale minutes."""
        files: dict[int, list] = {}
        now = time.time()
        for f in os.listdir(args.sync_dir):
            m = re.fullmatch(r"m(\d+)_u(\d+)\.pt", f)
            if not m or int(m[1]) == args.machine:
                continue
            path = os.path.join(args.sync_dir, f)
            try:
                if now - os.path.getmtime(path) <= args.sync_stale * 60:
                    files.setdefault(int(m[1]), []).append((int(m[2]), path))
            except OSError:  # removed meanwhile
                continue
        found = []
        for k, mine in files.items():
            for _, path in sorted(mine, reverse=True):
                try:
                    found.append(torch.load(path, map_location="cpu", weights_only=True))
                    break
                except Exception:  # still being copied in: that machine's previous file
                    continue
        return found

    def average(own: dict, others: list[dict], with_own: bool = True) -> dict:
        """Floating tensors averaged (own included when `with_own`); the rest (counters) kept as `own` has them."""
        n = len(others) + int(with_own)
        return {k: ((v.float() * int(with_own) + sum(o[k].float() for o in others)) / n).to(v.dtype)
                if v.is_floating_point() else v for k, v in own.items()}

    def sync(u: int) -> int:
        """Write this machine's weights and game count, keep its two newest weight files, and average in the newest
        weights of the others; returns how many others were averaged in."""
        own = {k: v.detach().cpu() for k, v in l.model.state_dict().items()}
        atomic_save(own, os.path.join(args.sync_dir, f"m{args.machine}_u{u:06d}.pt"))
        write_json({"games": st["games"], "update": u, "time": time.time()},
                   os.path.join(args.sync_dir, f"m{args.machine}.json"))
        mine = sorted(f for f in os.listdir(args.sync_dir) if re.fullmatch(rf"m{args.machine}_u\d+\.pt", f))
        for f in mine[:-2]:
            try:
                os.remove(os.path.join(args.sync_dir, f))
            except OSError:
                pass
        others = others_newest()
        if others:
            l.model.load_state_dict(average(own, others))
        return len(others)

    def total_games() -> int:
        """Games finished by every machine, as each last reported them (this one's counted now)."""
        total = st["games"]
        for f in os.listdir(args.sync_dir):
            m = re.fullmatch(r"m(\d+)\.json", f)
            if m and int(m[1]) != args.machine:
                try:
                    total += int(json.load(open(os.path.join(args.sync_dir, f)))["games"])
                except Exception:
                    pass
        return total

    if together and st["update"] == 0:  # join the others where they are rather than from the start
        others = others_newest()
        if others:
            own = {k: v.detach().cpu() for k, v in l.model.state_dict().items()}
            l.model.load_state_dict(average(own, others, with_own=False))
            print(json.dumps({"joined": len(others)}), flush=True)

    def note_best(after: int, score: float) -> bool:
        """Keep the best benchmark's weights; True when --patience says to stop."""
        best = st.get("best")
        if best is None or score > best["score"]:
            st["best"], st["since_best"] = {"update": after, "score": score}, 0
            l.save("ckpt_best")
            return False
        st["since_best"] = st.get("since_best", 0) + 1
        return bool(args.patience) and st["since_best"] >= args.patience and st["games"] >= args.min_games

    if st["update"] == 0 and args.bench_seeds and "start_bench" not in progress:
        progress["start_bench"] = benchmark(args.bench_seeds, args.bench_seed_base)
        note_best(0, progress["start_bench"]["score"])
        print(json.dumps({"update": 0, "vs_crazy": progress["start_bench"]}), flush=True)
        write_json(progress, progress_path)

    cache: dict[str, Agent] = {}

    def opponents() -> list[Agent]:
        """The starting network and the latest snapshots, loaded once each."""
        snaps = st["snapshots"][-args.max_opponents:] if args.max_opponents else []
        want = {"start": args.init} | {s: os.path.join(args.out, s) for s in snaps}
        for name in [n for n in cache if n not in want]:
            del cache[name]
        for name, path in want.items():
            if name not in cache:
                cache[name] = Agent(path, device, temperature=1.0, name=name)
                if compiled:  # the same compiled code as the learner's (only the weights differ)
                    cache[name].model.fast()
        return [cache[n] for n in want]

    per_pool = max(1, args.concurrent // args.pools)
    ai_levels = [s.strip() for s in args.ai_levels.split(",") if s.strip()]

    class Games:
        """One of --pools batches of games, played in turn so that the CPU steps one while the GPU works on another.

        It is kept topped up: whenever fewer than half its slots' worth of games are left to start, another slots'
        worth is queued, so its slots never run down to the last long games of a fixed list (which played the
        turn-limit games last and left the GPU half idle). Holds the Rust pool; per game in it, its global number, its
        tag (learner seat or 0, opponent) and its opponent (-1 in self-play); the opponents (one at a time, changed
        every --chunk top-ups and let go once their games are over), and the batches still on the GPU."""

        def __init__(self):
            self.pending, self.opps, self.tags, self.opp_of, self.left = [], [], [], [], []
            self.gid = np.zeros(0, np.int64)
            self.pool, self.added = None, 0
            self.top_up()

        def top_up(self):
            if args.pool_frac > 0 and self.added % args.chunk == 0:  # a new opponent, drawn from the pool
                pick = random.Random(f"selfplay-opp-{args.seed}-{args.machine}-{st['games_started']}")
                self.opps.append(pick.choice(opponents()))
                self.left.append(0)
            j = len(self.opps) - 1
            base, games = st["games_started"], []
            for i in range(per_pool):
                r = random.Random(f"selfplay-{args.seed}-{args.machine}-{base + i}")
                tribes, mp = r.sample(TRIBES, 2), r.choice(MAPS)
                if args.ai_frac > 0 and r.random() < args.ai_frac:
                    ai, me = f"ai:{r.choice(ai_levels)}", r.choice((1, 2))
                    seats = ["net:0", ai] if me == 1 else [ai, "net:0"]
                    self.tags.append((me, ai))
                    self.opp_of.append(-1)
                elif self.opps and r.random() < args.pool_frac:
                    me = r.choice((1, 2))
                    seats = ["net:0", f"net:{j + 1}"] if me == 1 else [f"net:{j + 1}", "net:0"]
                    self.tags.append((me, self.opps[j].name))
                    self.opp_of.append(j)
                    self.left[j] += 1
                else:
                    seats = ["net:0", "net:0"]
                    self.tags.append((0, "self"))
                    self.opp_of.append(-1)
                games.append((args.seed_base + 100_000_000 * args.machine + base + i, tribes, mp, seats))
            st["games_started"] = base + len(games)
            self.gid = np.concatenate([self.gid, base + np.arange(len(games), dtype=np.int64)])
            self.added += 1
            if self.pool is None:
                self.pool = core.Pool(games, slots=per_pool, max_turns=args.max_turns,
                                      action_limit=args.action_limit, workers=args.workers, **kw)
            else:
                self.pool.add(games)

        def ended(self, k: int):
            """Game `k` of the pool is over: let its opponent go once none of its games are left."""
            j = self.opp_of[k]
            if j >= 0:
                self.left[j] -= 1
                if self.left[j] == 0 and j != len(self.opps) - 1:
                    self.opps[j] = None

    def launch(gs: Games, secs: dict):
        """Send every waiting network's batch of `gs` to the GPU; `finish` plays the moves."""
        waiting = gs.pool.waiting()
        if not waiting:
            raise RuntimeError("games are pending but no network has a position waiting")
        for net in waiting:
            ta = time.time()
            ids, tiles, scalars, players, tech, offsets, rows = gs.pool.observe(net)
            n = len(ids)
            if n == 0:
                continue
            views = (tiles, scalars, players, tech) + (gs.pool.extras(net) if steps else ())
            tb = time.time()
            secs["pool"] += tb - ta
            if net == 0:
                game = gs.gid[np.asarray(gs.pool.games_of(ids.tolist()), np.int64)]
                gs.pending.append((0, ids, game, views, offsets, rows,
                                   policy_launch(l.model, views, offsets, rows, device, dtype)))
                secs["net"] += time.time() - tb
            else:  # sampled at temperature 1, as Agent(temperature=1.0) would
                gs.pending.append((net, ids, None, views, offsets, rows,
                                   policy_launch(gs.opps[net - 1].model, views, offsets, rows, device, dtype)))
                secs["opp"] += time.time() - tb

    def finish(gs: Games, secs: dict):
        """Collect the moves of `gs` from the GPU, keep the learner's positions, and play the moves."""
        todo, gs.pending = gs.pending, []
        for net, ids, game, views, offsets, rows, handle in todo:
            ta = time.time()
            try:
                pick, logp, value = policy_finish(handle)
            except BadPolicy as e:
                report_bad(gs, net, views, offsets, rows, e)
                raise
            tb = time.time()
            secs["net" if net == 0 else "opp"] += tb - ta
            if net == 0:
                keep(ids, game, views, offsets, rows, pick, logp, value)
            tc = time.time()
            gs.pool.act(ids.tolist(), pick.tolist())
            secs["pool"] += time.time() - tc

    def report_bad(gs: Games, net: int, views, offsets, rows, e: BadPolicy):
        """Before the run stops (the watchdog resumes it from ckpt_last): which network gave NaN, whether its weights
        are numbers, whether the same batch is fine uncompiled, and the batch itself (bad_batch_uNNNN.pt)."""
        model = l.model if net == 0 else gs.opps[net - 1].model
        params = {k: v for k, v in model.state_dict().items() if torch.is_floating_point(v)}
        nan_params = [k for k, v in params.items() if not bool(torch.isfinite(v).all())]
        counts = np.diff(offsets)
        info = {"update": st["update"], "net": "learner" if net == 0 else gs.opps[net - 1].name,
                "positions": len(e.bad), "bad": int(e.bad.sum()), "bad_without_moves": int((e.bad & (counts == 0)).sum()),
                "nan_params": nan_params[:10], "n_nan_params": len(nan_params)}
        if not nan_params and getattr(model, "_fast_raw", None) is not None:
            fast, model._fast_raw = model._fast_raw, None
            try:
                lp = _logp(model, views, offsets, rows, device, dtype)[0]
                info["eager_finite"] = bool(torch.isfinite(lp).all())
            finally:
                model._fast_raw = fast
        print(json.dumps({"bad_policy": info}), flush=True)
        torch.save({"info": info, "views": views, "offsets": offsets, "rows": rows, "bad": e.bad},
                   os.path.join(args.out, f"bad_batch_u{st['update']:04d}.pt"))

    def keep(ids, game, views, offsets, rows, pick, logp, value):
        """Store the learner's positions: all of them for the advantages, a --train-frac share for training."""
        nonlocal order
        n = len(ids)
        tiles, scalars, players, tech = views[:4]
        pos = np.arange(order, order + n, dtype=np.int64)
        order += n
        meta.add({"game": game, "seat": scalars[:, 0].astype(np.int64), "order": pos, "value": value})
        part = {"game": game, "order": pos, "tiles": tiles, "scalars": scalars, "players": players.astype(np.int32),
                "tech": tech, "pick": pick, "logp": logp, "offsets": offsets, "rows": rows}
        if steps:
            part["xg"], part["xp"] = views[4], views[5]
        if args.train_frac < 1:
            part = subset(part, np.flatnonzero(rng.random(n) < args.train_frac))
        obs.add(part)

    meta, obs = Store(), Store()
    rng = np.random.default_rng(args.seed * 1_000_003 + st["update"])
    order = 0  # running position number (sorts positions within a game)
    ended: dict[int, tuple] = {}  # global game -> (winner, how, turns, tag), not yet learnt from
    t_start, t_last, play_secs = time.time(), time.time(), 0.0
    batches = [Games() for _ in range(args.pools)]

    class Learning:
        """The update on one round's positions (`rnd` describes the round), run a minibatch at a time."""

        def __init__(self, o: dict, adv, ret, rnd: dict):
            n, mb = len(adv), args.minibatch
            self.rnd, self.secs, self.done = rnd, 0.0, 0
            self.total = args.epochs * sum(1 for k in range(0, n, mb) if min(mb, n - k) >= mb // 4)
            self.steps = update_steps(l, o, adv, ret, args) if self.total else None
            self.stats = None if self.total else {}

        def step(self):
            if self.stats is not None:
                return
            t1 = time.time()
            try:
                next(self.steps)
                self.done += 1
            except StopIteration as end:
                self.stats = end.value
            self.secs += time.time() - t1

        def due(self, frac: float) -> bool:
            """Whether to take a step now, `frac` of the way through the round being played."""
            return self.stats is None and self.done < self.total * min(1.0, frac / 0.8) + 1

        def finish(self) -> dict:
            t1 = time.time()
            while self.stats is None:
                self.step()
            return {"stats": self.stats, "secs": self.secs, "wait": time.time() - t1}

    def updated(rnd: dict, out: dict):
        """After the learning on round `rnd`: count it, benchmark, snapshot, save; returns why to stop, or None."""
        nonlocal t_last
        ended, m, at, ret_all, secs = rnd["ended"], rnd["m"], rnd["at"], rnd["ret_all"], rnd["secs"]
        stop = None
        u = st["update"] = st["update"] + 1
        vs = [v for v in ended.values() if v[3][0] != 0 and not v[3][1].startswith("ai:")]
        won = sum(1 for v in vs if v[0] == v[3][0])
        lost = sum(1 for v in vs if v[0] not in (0, v[3][0]))
        vs_ai = [v for v in ended.values() if v[3][1].startswith("ai:")]
        st["games"] += len(ended)
        st["positions"] += len(m["order"])
        st["trained"] += len(at)
        now = time.time()
        st["secs"] += now - t_last
        rec = {"update": u, "games": st["games"], "positions": len(m["order"]), "trained": len(at),
               "play_secs": round(rnd["play"], 1), "learn_secs": round(out["secs"], 1),
               "net_secs": round(secs["net"], 1), "opp_secs": round(secs["opp"], 1), "pool_secs": round(secs["pool"], 1),
               "games_per_s": round(len(ended) / (now - t_last), 2), "in_flight": len(meta),
               "vs_pool_won": won, "vs_pool_lost": lost, "vs_pool_games": len(vs),
               "vs_ai_won": sum(1 for v in vs_ai if v[0] == v[3][0]),
               "vs_ai_lost": sum(1 for v in vs_ai if v[0] not in (0, v[3][0])), "vs_ai_games": len(vs_ai),
               "turn_limit": sum(v[1] == "turn limit" for v in ended.values()),
               "mean_turns": round(float(np.mean([v[2] for v in ended.values()])), 1),
               "mean_return": round(float(np.mean(ret_all)), 3)} | out["stats"]
        rec |= {f"adv_{k}": round(v, 4) for k, v in rnd.get("adv_mean", {}).items()}
        if overlap:
            rec["wait_secs"] = round(out.get("wait", 0.0), 1)  # play done, still waiting for the learning
        if together and u % args.sync_every == 0:
            rec["synced_with"] = sync(u)
            rec["total_games"] = total_games()
        if args.bench_every and u % args.bench_every == 0 and args.bench_seeds:
            t2 = time.time()
            rec["vs_crazy"] = benchmark(args.bench_seeds, args.bench_seed_base)
            rec["bench_secs"] = round(time.time() - t2, 1)
            if note_best(u, rec["vs_crazy"]["score"]):
                stop = f"no new best in {args.patience} benchmarks"
        if "best" in st:
            rec["best_update"], rec["best_score"] = st["best"]["update"], st["best"]["score"]
        if args.snapshot_every and u % args.snapshot_every == 0:
            path = f"snap_{u:04d}.pt"
            l.save(path[:-3])
            st["snapshots"].append(path)
        if together and args.machine != 0 and os.path.exists(stop_file):
            stop = "the lead stopped"
        elif args.total_games and rec.get("total_games", st["games"]) >= args.total_games:
            stop = f"{rec.get('total_games', st['games'])} games on every machine together"
        elif st["games"] >= args.games:
            stop = f"{st['games']} games"
        elif args.hours and time.time() - t_start >= args.hours * 3600:
            stop = f"{args.hours} hours"
        t_last = time.time()
        l.save("ckpt_last")
        print(json.dumps(rec), file=log, flush=True)
        print(json.dumps(rec), flush=True)
        progress["latest"] = rec
        write_json(progress, progress_path)
        return stop

    job = None  # with --overlap: the update on the last round, still being run between play steps
    stop = None
    while stop is None:
        t0 = time.time()
        secs = {"net": 0.0, "opp": 0.0, "pool": 0.0}  # where play time goes: learner, opponents, Rust and copies
        while len(ended) < args.games_per_update:
            for gs in batches:
                if gs.pending:
                    finish(gs, secs)
                for g in gs.pool.finished():
                    ended[int(gs.gid[g["game"]])] = (g["winner"], g["how"], g["turns"], gs.tags[g["game"]])
                    gs.ended(g["game"])
                if gs.pool.queued() < per_pool // 2:
                    gs.top_up()
                if gs.pool.pending() == 0:
                    continue
                launch(gs, secs)
                if job is not None and job.due(len(ended) / args.games_per_update):
                    job.step()  # queued on the GPU behind this batch; the CPU goes on to the other batch
        for gs in batches:  # every position played so far is stored before learning
            if gs.pending:
                finish(gs, secs)
        play = time.time() - t0
        play_secs += play

        # learn from the games that ended
        done = np.array(sorted(ended), np.int64)
        m, o = meta.take(done), obs.take(done)
        result = {}
        for gid, (winner, *_rest) in ended.items():
            for s in (1, 2):
                result[(gid, s)] = args.draw_reward if winner == 0 else float(winner == s)
        adv_all, ret_all = gae({"pick": m["order"], "game": m["game"], "seat": m["seat"], "order": m["order"],
                                "value": m["value"]}, result, args.lam)
        adv_mean = center_by_opponent(adv_all, m["game"], {g: v[3] for g, v in ended.items()},
                                      apply=bool(args.adv_by_opponent))
        at = np.searchsorted(m["order"], o["order"]) if o else np.zeros(0, np.int64)
        rnd = {"ended": ended, "m": m, "at": at, "ret_all": ret_all, "play": play, "secs": secs, "adv_mean": adv_mean}
        ended = {}
        if not overlap:
            stop = updated(rnd, Learning(o, adv_all[at], ret_all[at], rnd).finish())
            continue
        if job is not None:  # the previous round's update: finish it, count it, save
            stop = updated(job.rnd, job.finish())
            job = None
        if stop is None:  # this round's games are dropped when stopping, as an interrupted run drops its games
            job = Learning(o, adv_all[at], ret_all[at], rnd)

    if together and args.machine == 0:
        open(stop_file, "w").write(f"{stop}\n")
    best = os.path.join(args.out, "ckpt_best.pt")
    if os.path.exists(best):  # finish with the best weights, not the last
        l.model.load_state_dict(torch.load(best, map_location=device, weights_only=False)["model"])
        st["final"] = f"best, after update {st['best']['update']}"
    l.save("ckpt_final")
    progress["stopped"] = stop
    if args.final_bench_seeds and "final_bench" not in progress:
        progress["final_bench"] = benchmark(args.final_bench_seeds, bench.SEED_BASE)
        print(json.dumps({"final": True, "vs_crazy": progress["final_bench"]}), flush=True)
    write_json(progress, progress_path)
    open(os.path.join(args.out, "DONE"), "w").write(time.strftime("%Y-%m-%d %H:%M:%S"))


if __name__ == "__main__":
    main()
