"""PPO for several networks at once on the Rust pool, with a benchmark against the built-in Crazy AI as it goes.

    python -m polybot.ppo_pool --nets original,deeper,attention --init runs/cmp/human --out runs/cmp/ppo --updates 30

The same method as polybot/ppo.py (which drove `engine_fast.Batch` from Python), now with every game of every
network in one pool, so Rust plays the games and Python only runs the networks. Each update, every network plays
`--games` complete games (Might, 14 x 14, tribes and map drawn per game):
- half self-play (both seats are training data);
- half against a frozen opponent from its own pool (its clone at the start, then a snapshot every
  `--snapshot-every` updates); only its own seat is training data.
With `--patience`, self-play is cut short per network: every benchmark against Crazy (on seeds from
`--bench-seed-base`, apart from the arena's) that beats the network's best score so far saves those weights as
ckpt_best.pt; after `--patience` benchmarks in a row without a new best (and not before `--min-updates`), that network
stops playing and updating while the others go on, and every network finishes with its best weights as ckpt_final.pt.
Learners sample their moves (temperature 1). Reward: 1 for a win, 0 for a loss, 0.5 when the game reaches
`--max-turns` or the action limit; gamma 1, GAE lambda per seat, the value head as P(win). Loss: clipped PPO, BCE of
the value against the lambda-return, an entropy bonus, and KL(learner || clone) over each position's legal moves.
Batch norm stays in eval mode (the policy being updated must be the one that played). Resign is never played.

Writes to --out/<name>/: metrics.jsonl (one line per update; `vs_crazy` every `--bench-every` updates),
ckpt_last.pt (every update: model, optimiser and progress, to resume), snap_NNN.pt, ckpt_final.pt; --out/progress.json
and --out/DONE. Run the same command again after an interruption and it resumes after the last finished update.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn.functional as F

from polybot import bench
from polybot.agent import RESIGN, Agent, amp_dtype, load_model, raw_batch, raw_extras, to_device
from polybot.imitate import atomic_save, write_json
from polybot.model import segment_log_softmax

MAPS = [1, 2, 3, 4, 5, 6]
TRIBES = list(range(2, 18))


def seg_sum(x, pos, n):
    return torch.zeros(n, device=x.device, dtype=x.dtype).index_add(0, pos, x)


@torch.no_grad()
def policy(model, views, offsets, rows, device, dtype, sample: bool):
    """For every position of `views`: (pick, log-prob of the pick, value) when `sample`, else the log-probs of every
    row (flat, in `rows` order)."""
    if sample:
        return policy_finish(policy_launch(model, views, offsets, rows, device, dtype))
    return _logp(model, views, offsets, rows, device, dtype)[0].cpu().numpy().astype(np.float32)


class BadPolicy(RuntimeError):
    """A network gave NaN (or infinite) scores or values for some positions, or a position had no move."""

    def __init__(self, bad: np.ndarray, n: int):
        self.bad = bad
        super().__init__(f"{int(bad.sum())} of {n} positions without a finite move score or value")


def policy_finish(handle) -> tuple:
    """(pick, log-prob of the pick, value) as arrays, from `policy_launch` (waits for the GPU). Raises `BadPolicy`
    when a position has no move whose score is a number, or its value is not one: a network gone NaN would otherwise
    play an arbitrary move or poison the advantages."""
    first, flat_start, logp, value, total = handle
    first, logp, value = first.cpu().numpy(), logp.cpu().numpy(), value.cpu().numpy()
    bad = (first >= total) | ~np.isfinite(logp) | ~np.isfinite(value)
    if bad.any():
        raise BadPolicy(bad, len(bad))
    return (first - flat_start).astype(np.int64), logp, value


@torch.no_grad()
def policy_launch(model, views, offsets, rows, device, dtype):
    """Sample a move for every position of `views` without waiting for the GPU; `policy_finish` collects them."""
    logp, value, move_pos, flat_start, n = _logp(model, views, offsets, rows, device, dtype)
    score = logp - torch.log(-torch.log(torch.rand_like(logp).clamp(1e-9, 1 - 1e-9)))
    best = torch.full((n,), float("-inf"), device=device).scatter_reduce(0, move_pos, score, reduce="amax",
                                                                          include_self=True)
    ar = torch.arange(len(score), device=device)
    cand = torch.where(score >= best[move_pos], ar, len(score))  # no boolean indexing: nothing waits on the GPU
    first = torch.full((n,), len(score), device=device, dtype=torch.long).scatter_reduce(
        0, move_pos, cand, reduce="amin", include_self=True)
    # A position whose scores are all NaN (or that has no move) has no candidate: its `first` stays len(score).
    # Indexing logp with it would be a device-side assert, which takes the whole process down with no trace of the
    # cause; it reads a NaN put there instead, and policy_finish reports the position.
    picked = torch.cat([logp, logp.new_full((1,), float("nan"))])[first]
    return first, flat_start, picked, torch.sigmoid(value.float()), len(score)


def _logp(model, views, offsets, rows, device, dtype):
    """Log-probs of every move row (Resign excluded) and the value logits, on the GPU."""
    n = len(views[0])
    idx = np.arange(n)
    tiles, scalars, players, tech, moves, move_pos, counts, flat_start = raw_batch(views, offsets, rows, idx, device)
    xg, xp = raw_extras(views, idx, device) if model.cfg.extras else (None, None)
    with torch.autocast(device.type, enabled=dtype is not None, dtype=dtype or torch.float32):
        logits, value = model.raw_forward((tiles, scalars, players, tech, None, xg, xp), moves, move_pos)
    logits = logits.float().masked_fill(moves[:, 0] == RESIGN, -1e4)
    return segment_log_softmax(logits, move_pos, n), value, move_pos, flat_start, n


class Chunks:
    """A learner's positions from one round, kept as the arrays the pool gave (joined once at the end)."""

    def __init__(self):
        self.parts: list[dict] = []

    def add(self, **kw):
        self.parts.append(kw)

    def join(self) -> dict:
        p = self.parts
        keys = ("tiles", "scalars", "players", "tech", "rows", "clone", "pick", "logp", "value", "game", "seat")
        keys += ("xg", "xp") if "xg" in p[0] else ()
        out = {k: np.concatenate([x[k] for x in p]) for k in keys}
        counts = np.concatenate([np.diff(x["offsets"]) for x in p])
        out["offsets"] = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
        out["order"] = np.arange(len(out["pick"]))
        return out


class Learner:
    def __init__(self, name: str, args, device, dtype):
        self.name, self.device, self.dtype = name, device, dtype
        self.dir = os.path.join(args.out, name)
        os.makedirs(self.dir, exist_ok=True)
        init = os.path.join(args.init, name, f"ckpt_{args.init_which}.pt")
        self.model, ck = load_model(init, device)
        self.clone, _ = load_model(init, device)
        self.config = ck["config"]
        self.ck_args = dict(ck.get("args", {})) | {"ppo": vars(args)}
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=args.lr, weight_decay=0.0)
        self.scaler = torch.amp.GradScaler("cuda", enabled=dtype == torch.float16)
        self.state = {"update": 0, "snapshots": [], "secs": 0.0}
        last = os.path.join(self.dir, "ckpt_last.pt")
        if os.path.exists(last):
            ck = torch.load(last, map_location=device, weights_only=False)
            self.model.load_state_dict(ck["model"])
            self.opt.load_state_dict(ck["opt"])
            cpu_steps(self.opt)
            self.scaler.load_state_dict(ck["scaler"])
            self.state = ck["state"]
        self.opponents = [Agent(init, device, temperature=1.0, name="clone")]
        for path in self.state["snapshots"]:
            self.opponents.append(Agent(os.path.join(self.dir, path), device, temperature=1.0, name=path))
        self.log = open(os.path.join(self.dir, "metrics.jsonl"), "a")
        self.model.eval()

    def save(self, which: str):
        atomic_save({"model": self.model.state_dict(), "opt": self.opt.state_dict(), "scaler": self.scaler.state_dict(),
                     "state": self.state, "config": self.config, "args": self.ck_args},
                    os.path.join(self.dir, f"{which}.pt"))


def play_round(learners, args, device, rng: random.Random, seed_base: int):
    """Every learner plays its games; returns per learner (positions, results by (game, seat), game summaries)."""
    nets: list = []  # pool network id -> ("L", k) or ("O", k, j)
    lid = {}
    for k, l in enumerate(learners):
        lid[k] = len(nets)
        nets.append(("L", k))
    games, owner = [], []
    for k, l in enumerate(learners):
        for i in range(args.games):
            tribes, mp = rng.sample(TRIBES, 2), rng.choice(MAPS)
            if i % 2 == 0:
                seats = [f"net:{lid[k]}", f"net:{lid[k]}"]
                tag = ("self",)
            else:
                j = rng.randrange(len(l.opponents))
                if ("O", k, j) not in nets:
                    nets.append(("O", k, j))
                oid = nets.index(("O", k, j))
                me = 1 if rng.random() < 0.5 else 2
                seats = [f"net:{lid[k]}", f"net:{oid}"] if me == 1 else [f"net:{oid}", f"net:{lid[k]}"]
                tag = ("pool", me, l.opponents[j].name)
            games.append((seed_base + len(games), tribes, mp, seats))
            owner.append((k, tag))
    import polybot_core as core

    steps = max(int(l.model.cfg.extras) for l in learners)  # extra inputs' steps (0 for none); opponents are snapshots
    extras, effects = steps > 0, steps >= 3
    kw = {"extras": steps} if steps else {}
    pool = core.Pool(games, slots=len(games), max_turns=args.max_turns, action_limit=args.action_limit,
                     workers=args.workers, **kw)
    chunks = [Chunks() for _ in learners]
    finished = list(pool.finished())
    while pool.pending() > 0:
        waiting = pool.waiting()
        if not waiting:
            raise RuntimeError("games are pending but no network has a position waiting")
        for net in waiting:
            ids, tiles, scalars, players, tech, offsets, rows = pool.observe(net)
            if len(ids) == 0:
                continue
            views = (tiles, scalars, players, tech)
            if extras:
                views += pool.extras(net)
            if effects:  # each move's effects, as extra columns (polybot.extras); older networks ignore them
                rows = np.concatenate([rows, pool.effects(net).astype(rows.dtype)], axis=1)
            kind = nets[net]
            if kind[0] == "L":
                l = learners[kind[1]]
                pick, logp, value = policy(l.model, views, offsets, rows, device, l.dtype, sample=True)
                clone = policy(l.clone, views, offsets, rows, device, l.dtype, sample=False)
                more = {"xg": views[4], "xp": views[5]} if extras else {}
                chunks[kind[1]].add(tiles=tiles, scalars=scalars, players=players.astype(np.int32), tech=tech,
                                    rows=rows, offsets=offsets, clone=clone, pick=pick, logp=logp, value=value,
                                    game=np.array(pool.games_of(ids.tolist()), np.int64),
                                    seat=scalars[:, 0].astype(np.int64), **more)
            else:
                opp = learners[kind[1]].opponents[kind[2]]
                pick, _ = opp.act(views, offsets, rows, np.arange(len(ids)))
            pool.act(ids.tolist(), pick.tolist())
        finished.extend(pool.finished())
    by_game = {g["game"]: g for g in finished}
    out = []
    for k, l in enumerate(learners):
        result, summary = {}, []
        for gi, (owner_k, tag) in enumerate(owner):
            if owner_k != k:
                continue
            g = by_game[gi]
            for seat in (1, 2):
                result[(gi, seat)] = 0.5 if g["winner"] == 0 else float(g["winner"] == seat)
            summary.append({"tag": tag, "winner": g["winner"], "how": g["how"], "turns": g["turns"]})
        out.append((chunks[k].join(), result, summary))
    return out


def score_potential(players: np.ndarray) -> np.ndarray:
    """The mover's score lead as it sees it, in thousands of points (its own score while the opponent is unmet)."""
    p = players.astype(np.float32)
    met = players[:, 1, 0] > 0
    return (p[:, 0, 3].clip(min=0) - np.where(met, p[:, 1, 3].clip(min=0), 0.0)) / 1000.0


def gae(ro: dict, result: dict, lam: float, score_coef: float = 0.0):
    """Advantages and lambda-returns per position along each (game, seat) trajectory; gamma 1, reward at the end.

    With `score_coef`, the advantages also get a potential-based bonus for widening the score lead (item 4):
    score_coef x (lead after - lead before) per step, with the lead counted as 0 once the game is over. Over a whole
    game the bonuses add up to -score_coef x the lead at its start, so they cannot change which strategy is best, only
    how soon a good move is credited. The value's targets (the returns) stay the plain game result."""
    n = len(ro["pick"])
    adv = np.zeros(n, np.float32)
    ret = np.zeros(n, np.float32)
    phi = score_potential(ro["players"]) if score_coef else np.zeros(n, np.float32)
    key = ro["game"] * 4 + ro["seat"]
    order = np.lexsort((ro["order"], key))
    value = ro["value"]
    i = 0
    while i < n:
        j = i
        while j < n and key[order[j]] == key[order[i]]:
            j += 1
        idx = order[i:j]
        z = result[(int(ro["game"][idx[0]]), int(ro["seat"][idx[0]]))]
        last, shaped = 0.0, 0.0
        for t in range(len(idx) - 1, -1, -1):
            end = t == len(idx) - 1
            v_next = z if end else value[idx[t + 1]]
            delta = v_next - value[idx[t]]
            last = delta + lam * last
            bonus = score_coef * ((0.0 if end else phi[idx[t + 1]]) - phi[idx[t]])
            shaped = delta + bonus + lam * shaped
            adv[idx[t]] = shaped
            ret[idx[t]] = last + value[idx[t]]
        i = j
    return adv, np.clip(ret, 0.0, 1.0)


def track_best(l: Learner, after: int, score: float, args) -> None:
    """With --patience: `score` is the benchmark of the weights after `after` updates (benchmarks run before the
    round's update). Keep the best of them as ckpt_best.pt, and mark the network stopped after `args.patience`
    benchmarks in a row without a new best, once it has had `args.min_updates` updates."""
    best = l.state.get("best")
    if best is None or score > best["score"]:
        l.state["best"] = {"update": after, "score": score}
        l.state["since_best"] = 0
        l.save("ckpt_best")
        return
    l.state["since_best"] = l.state.get("since_best", 0) + 1
    if l.state["since_best"] >= args.patience and after >= args.min_updates:
        l.state["stopped"] = after


def cpu_steps(opt: torch.optim.Optimizer) -> None:
    """Keep Adam's step counts on the CPU, where a fresh optimiser has them (a checkpoint loaded onto the GPU moves them
    there, and reading them then waits for the GPU at every step)."""
    for s in opt.state.values():
        if isinstance(s.get("step"), torch.Tensor) and s["step"].device.type != "cpu" and not any(
                g.get("fused") or g.get("capturable") for g in opt.param_groups):
            s["step"] = s["step"].cpu()


def update(l: Learner, ro: dict, adv, ret, args) -> dict:
    """One pass of PPO over the positions `ro`. Nothing here waits for the GPU (copies go through pinned memory and the
    statistics stay on the GPU until the end), so the CPU prepares the next minibatch while the GPU works."""
    steps = update_steps(l, ro, adv, ret, args)
    while True:
        try:
            next(steps)
        except StopIteration as done:
            return done.value


def update_steps(l: Learner, ro: dict, adv, ret, args):
    """`update` one minibatch at a time: yields after each optimiser step and returns the statistics at the end, so
    the caller can run other work (play) between the steps.

    With `args.is_trunc` > 0 (polybot.selfplay, whose games span many updates), the PPO ratio is taken against the
    policy as it was when this update started, not against the policy that played the move, and the loss is weighted
    by min(is_trunc, that policy's probability / the playing policy's): decoupled PPO with truncated importance
    weights. The update-start policy is `l.prox`, a copy of the network made here (one more forward pass, without
    gradients, per minibatch); without one, each position's log-prob when the update first reaches it stands in, which
    with one epoch leaves the clip nothing to hold. Plain PPO against a policy many updates old lets a stale position's
    ratio grow without bound where its advantage is negative, and the 1M-game run blew up that way (approx_kl from
    0.01 to 17 in 15 updates). With `args.dual_clip` > 1, a negative advantage's objective is also held at
    dual_clip x the advantage (dual-clip PPO). approx_kl stays the gap between the playing and the current policy.

    A minibatch whose loss or gradient is not finite is stepped with a zero gradient, so it cannot turn the weights
    into NaN (in bfloat16 there is no GradScaler to skip it, and one such step made a self-play run's network NaN and
    crashed it); `skipped` counts those steps, and the other statistics leave them out. The check runs on the GPU,
    without waiting for it."""
    model, device = l.model, l.device
    model.eval()
    n = len(ro["pick"])
    views = (ro["tiles"], ro["scalars"], ro["players"], ro["tech"])
    if "xg" in ro:
        views += (ro["xg"], ro["xp"])
    stats = {"pg": 0.0, "v": 0.0, "ent": 0.0, "kl_clone": 0.0, "clipfrac": 0.0, "approx_kl": 0.0, "n": 0, "skipped": 0}
    trunc = float(getattr(args, "is_trunc", 0.0) or 0.0)
    dual = float(getattr(args, "dual_clip", 0.0) or 0.0)
    prox_net = getattr(l, "prox", None) if trunc > 0 else None
    if trunc > 0:
        stats["is_w"] = 0.0
        if prox_net is not None:
            prox_net.load_state_dict(model.state_dict())  # the policy as this update starts
            prox_net.eval()
        else:
            prox_all = torch.full((n,), float("nan"), device=device)
    adv_t = (adv - adv.mean()) / (adv.std() + 1e-8)
    for _ in range(args.epochs):
        perm = np.random.permutation(n)
        for k in range(0, n, args.minibatch):
            idx = np.sort(perm[k:k + args.minibatch])
            if len(idx) < args.minibatch // 4:
                continue
            t, s, p, te, moves, move_pos, c, flat_start = raw_batch(views, ro["offsets"], ro["rows"], idx, device)
            m = len(idx)
            if "clone" in ro:  # the starting network's log-probs, recorded during play
                move_rows = np.repeat(ro["offsets"][idx] - flat_start, c) + np.arange(int(c.sum()))
                clone_lp = to_device(ro["clone"][move_rows], device).clamp(min=-1e4)
            xg, xp = raw_extras(views, idx, device) if model.cfg.extras else (None, None)
            with torch.autocast(device.type, enabled=l.dtype is not None, dtype=l.dtype or torch.float32):
                raw = (t, s, p, te, None, xg, xp)
                logits, value = model.raw_forward(raw, moves, move_pos)
                if "clone" not in ro and args.kl_coef:  # else computed here, on the same batch (polybot.selfplay)
                    with torch.no_grad():
                        clone_logits, _ = l.clone.raw_forward(raw, moves, move_pos)
                if prox_net is not None:
                    with torch.no_grad():
                        prox_logits, _ = prox_net.raw_forward(raw, moves, move_pos)
            if "clone" not in ro and args.kl_coef:
                clone_lp = segment_log_softmax(clone_logits.float().masked_fill(moves[:, 0] == RESIGN, -1e4),
                                               move_pos, m).clamp(min=-1e4)
            logits = logits.float().masked_fill(moves[:, 0] == RESIGN, -1e4)
            logp = segment_log_softmax(logits, move_pos, m)
            picked = to_device(flat_start + ro["pick"][idx], device)
            new = logp[picked]
            old = to_device(ro["logp"][idx], device)
            a = to_device(adv_t[idx], device)
            if trunc > 0:
                if prox_net is not None:
                    prox = segment_log_softmax(prox_logits.float().masked_fill(moves[:, 0] == RESIGN, -1e4),
                                               move_pos, m)[picked]
                else:
                    at = to_device(idx, device)
                    seen = prox_all[at]
                    prox = torch.where(torch.isnan(seen), new.detach(), seen)
                    prox_all[at] = prox
                w = torch.exp(prox - old).clamp(max=trunc)
                ratio = torch.exp(new - prox)
                surr = torch.min(ratio * a, ratio.clamp(1 - args.clip, 1 + args.clip) * a)
                if dual > 1:
                    surr = torch.where(a < 0, torch.maximum(surr, dual * a), surr)
                pg = -(w * surr).mean()
            else:
                ratio = torch.exp(new - old)
                pg = -torch.min(ratio * a, ratio.clamp(1 - args.clip, 1 + args.clip) * a).mean()
            prob = logp.exp()
            finite = torch.isfinite(logp)
            ent = -seg_sum(torch.where(finite, prob * logp, torch.zeros_like(logp)), move_pos, m).mean()
            if "clone" in ro or args.kl_coef:
                kl = seg_sum(torch.where(finite & torch.isfinite(clone_lp), prob * (logp - clone_lp),
                                         torch.zeros_like(logp)), move_pos, m).mean()
            else:  # no KL term: the starting network is not run at all
                kl = torch.zeros((), device=device)
            v = F.binary_cross_entropy_with_logits(value.float(), to_device(ret[idx], device))
            loss = pg + args.value_coef * v - args.ent_coef * ent + args.kl_coef * kl
            l.opt.zero_grad(set_to_none=True)
            l.scaler.scale(loss).backward()
            l.scaler.unscale_(l.opt)
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            ok = torch.isfinite(norm) & torch.isfinite(loss.detach())
            for prm in model.parameters():  # a NaN or inf step becomes a zero-gradient one (no wait on the GPU)
                if prm.grad is not None:
                    prm.grad.masked_fill_(~ok, 0.0)
            l.scaler.step(l.opt)
            l.scaler.update()
            with torch.no_grad():
                def add(key, x):
                    stats[key] += torch.where(ok, x.detach().float(), torch.zeros((), device=device))

                add("pg", pg); add("v", v); add("ent", ent); add("kl_clone", kl)
                add("clipfrac", ((ratio - 1).abs() > args.clip).float().mean())
                add("approx_kl", (old - new).mean())
                if trunc > 0:
                    add("is_w", w.mean())
                stats["n"] += ok.float()
                stats["skipped"] += (~ok).float()
            yield
    skipped = int(float(stats.pop("skipped")))
    k = max(float(stats.pop("n")), 1.0)
    return {key: round(float(val) / k, 4) for key, val in stats.items()} | {"skipped": skipped}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--nets", default="original,deeper,attention")
    ap.add_argument("--init", required=True, help="the imitation stage's --out (one folder per network)")
    ap.add_argument("--init-which", default="best", choices=["best", "last"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--updates", type=int, default=30)
    ap.add_argument("--games", type=int, default=64, help="games per network per update (half self-play)")
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--minibatch", type=int, default=256)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--value-coef", type=float, default=0.5)
    ap.add_argument("--ent-coef", type=float, default=0.005)
    ap.add_argument("--kl-coef", type=float, default=0.02)
    ap.add_argument("--snapshot-every", type=int, default=10)
    ap.add_argument("--max-turns", type=int, default=50)
    ap.add_argument("--action-limit", type=int, default=3000)
    ap.add_argument("--bench-every", type=int, default=5, help="updates between benchmarks against Crazy")
    ap.add_argument("--bench-seeds", type=int, default=24)
    ap.add_argument("--final-bench-seeds", type=int, default=100)
    ap.add_argument("--bench-seed-base", type=int, default=bench.SEED_BASE,
                    help="first seed of the benchmarks during training (the final benchmark uses the arena's seeds)")
    ap.add_argument("--patience", type=int, default=0,
                    help="stop a network after this many benchmarks in a row without a new best score against Crazy, "
                         "and finish with its best weights (0: always play --updates and finish with the last)")
    ap.add_argument("--min-updates", type=int, default=0, help="with --patience: no network stops before this update")
    ap.add_argument("--workers", type=int, default=0, help="Rust threads (0: every core)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--score-coef", type=float, default=0.0,
                    help="weight of the score-lead bonus in the advantages (item 4), fading to 0 over --score-fade")
    ap.add_argument("--score-fade", type=int, default=20, help="updates over which the score bonus fades out")
    args = ap.parse_args(argv)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True
    dtype = amp_dtype(device)
    os.makedirs(args.out, exist_ok=True)
    learners = [Learner(name, args, device, dtype) for name in args.nets.split(",")]
    progress_path = os.path.join(args.out, "progress.json")
    progress = json.load(open(progress_path)) if os.path.exists(progress_path) else {}
    running = [l for l in learners if not l.state.get("stopped")]
    start = min((l.state["update"] for l in running), default=args.updates)
    if any(l.state["update"] != start for l in running):
        raise RuntimeError("networks are at different updates; resume each from its own last checkpoint")
    print(json.dumps({"device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
                      "precision": str(dtype or "fp32"), "cpus": os.cpu_count(), "resume_from_update": start}),
          flush=True)

    def benchmark(ls, seeds: int, seed_base: int = args.bench_seed_base) -> dict:
        agents = {l.name: Agent(None, device, model=l.model, name=l.name) for l in ls}
        return bench.vs_ai(agents, seeds=seeds, seed_base=seed_base, workers=args.workers)

    if start == 0 and args.bench_seeds > 0 and "start_bench" not in progress:
        progress["start_bench"] = benchmark(learners, args.bench_seeds)
        print(json.dumps({"update": 0, "vs_crazy": progress["start_bench"]}), flush=True)
        write_json(progress, progress_path)
    if args.patience:  # the imitation clone is the first best
        for l in learners:
            if l.state["update"] == 0 and "best" not in l.state and l.name in progress.get("start_bench", {}):
                track_best(l, 0, progress["start_bench"][l.name]["score"], args)
    for u in range(start + 1, args.updates + 1):
        active = [l for l in learners if not l.state.get("stopped")]
        if not active:
            break
        rng = random.Random(f"ppo-{args.seed}-{u}")
        np.random.seed(args.seed * 100_000 + u)
        torch.manual_seed(args.seed * 100_000 + u)
        t1 = time.time()
        rounds = play_round(active, args, device, rng, seed_base=20_000_000 + 10_000 * u + 1_000_000 * args.seed)
        t2 = time.time()
        bm = benchmark(active, args.bench_seeds) if args.bench_every and u % args.bench_every == 0 else {}
        t3 = time.time()
        for l, (ro, result, summary) in zip(active, rounds):
            if args.patience and l.name in bm:
                track_best(l, u - 1, bm[l.name]["score"], args)
                if l.state.get("stopped"):
                    rec = {"update": u - 1, "vs_crazy": bm[l.name], "stopped": True,
                           "best_update": l.state["best"]["update"], "best_score": l.state["best"]["score"]}
                    l.save("ckpt_last")
                    print(json.dumps(rec), file=l.log, flush=True)
                    print(json.dumps({"net": l.name} | rec), flush=True)
                    progress.setdefault("latest", {})[l.name] = rec
                    continue
            t_u = time.time()
            coef = args.score_coef * max(0.0, 1.0 - l.state["update"] / max(args.score_fade, 1))
            adv, ret = gae(ro, result, args.lam, coef)
            st = update(l, ro, adv, ret, args)
            vs = [g for g in summary if g["tag"][0] == "pool"]
            won = sum(1 for g in vs if g["winner"] == g["tag"][1])
            lost = sum(1 for g in vs if g["winner"] not in (0, g["tag"][1]))
            l.state["update"] = u
            l.state["secs"] += (t2 - t1) / len(learners) + (time.time() - t_u)
            rec = {"update": u, "positions": len(ro["pick"]), "play_secs": round(t2 - t1, 1),
                   "update_secs": round(time.time() - t_u, 1), "vs_pool_won": won, "vs_pool_lost": lost,
                   "vs_pool_games": len(vs), "turn_limit": sum(g["how"] == "turn limit" for g in summary),
                   "mean_turns": round(float(np.mean([g["turns"] for g in summary])), 1),
                   "mean_return": round(float(np.mean(ret)), 3)} | st
            if args.score_coef:
                rec["score_coef"] = round(coef, 4)
            if l.name in bm:
                rec["vs_crazy"] = bm[l.name]
                rec["bench_secs"] = round(t3 - t2, 1)
            if args.patience and "best" in l.state:
                rec["best_update"] = l.state["best"]["update"]
                rec["best_score"] = l.state["best"]["score"]
            if u % args.snapshot_every == 0 and u < args.updates:
                path = f"snap_{u:03d}"
                l.save(path)
                l.state["snapshots"].append(path + ".pt")
                l.opponents.append(Agent(os.path.join(l.dir, path + ".pt"), device, temperature=1.0, name=path))
            l.save("ckpt_last")
            print(json.dumps(rec), file=l.log, flush=True)
            print(json.dumps({"net": l.name} | rec), flush=True)
            progress.setdefault("latest", {})[l.name] = rec
        del rounds
        progress["update"] = u
        write_json(progress, progress_path)
    for l in learners:
        best = os.path.join(l.dir, "ckpt_best.pt")
        if args.patience and args.bench_every and os.path.exists(best):  # finish with the best weights, not the last
            l.model.load_state_dict(torch.load(best, map_location=device, weights_only=False)["model"])
            l.state["final"] = f"best, after update {l.state['best']['update']}"
        l.save("ckpt_final")
    if args.final_bench_seeds > 0 and "final_bench" not in progress:
        progress["final_bench"] = benchmark(learners, args.final_bench_seeds, seed_base=bench.SEED_BASE)
        print(json.dumps({"final": True, "vs_crazy": progress["final_bench"]}), flush=True)
    write_json(progress, progress_path)
    open(os.path.join(args.out, "DONE"), "w").write(time.strftime("%Y-%m-%d %H:%M:%S"))


if __name__ == "__main__":
    main()
