"""One PPO round from an imitation checkpoint: self-play plus a pool of frozen opponents, KL anchor to the clone.

    python -m polybot.ppo --init runs/D/ckpt_best.pt --out runs/D_ppo --updates 30

Each update plays `--games` complete games (Might, 14 x 14, tribes and map drawn per game) in parallel:
- half are self-play (the learner plays both seats, both seats' decisions are training data);
- half are against a frozen opponent from the pool (the clone at the start, then a snapshot every
  `--snapshot-every` updates); only the learner's seat is training data.
The learner samples its moves (temperature 1). Reward: 1 for a win, 0 for a loss, 0.5 when the game reaches
`--max-turns` or the engine's action limit; gamma 1, GAE lambda 0.95 per seat, with the value head as P(win). Loss: the
clipped PPO objective, BCE of the value against the lambda-return, an entropy bonus, and KL(learner || clone) over
each position's legal moves. Resign is never played.
"""
from __future__ import annotations

import argparse
import copy
import dataclasses
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn.functional as F

from polybot.agent import RESIGN, Agent, load_model, raw_batch
from polybot.arena import MAPS, MIGHT, PLAYING, TRIBES
from polybot.encoding import encode
from polybot.model import segment_log_softmax


def seg_sum(x, pos, n):
    return torch.zeros(n, device=x.device, dtype=x.dtype).index_add(0, pos, x)


class Rollout:
    """Positions the learner played, with what PPO needs."""

    def __init__(self):
        self.tiles, self.scalars, self.players, self.tech, self.rows = [], [], [], [], []
        self.pick, self.logp, self.value, self.clone_logp = [], [], [], []
        self.slot, self.seat, self.step = [], [], []


def policy_eval(model, views, offsets, rows, slots, device, dtype, temperature: float | None, rating):
    """Forward pass for `slots`: (picks, log-prob of each pick, value, full log-probs per row (flat), counts)."""
    tiles, scalars, players, tech, moves, move_pos, counts, flat_start = raw_batch(views, offsets, rows, slots, device)
    r = torch.full((len(slots),), rating, device=device) if rating is not None else None
    with torch.no_grad(), torch.autocast(device.type, enabled=dtype is not None, dtype=dtype or torch.float32):
        x, g = encode(tiles, scalars, players, tech, r)
        logits, value = model(x, g, moves, move_pos)
    logits = logits.float().masked_fill(moves[:, 0] == RESIGN, -1e4)
    n = len(slots)
    logp = segment_log_softmax(logits, move_pos, n)
    pick = None
    if temperature is not None:
        score = logp / max(temperature, 1e-6)
        if temperature > 0:
            score = score - torch.log(-torch.log(torch.rand_like(score).clamp(1e-9, 1 - 1e-9)))
        best = torch.full((n,), float("-inf"), device=device).scatter_reduce(0, move_pos, score, reduce="amax",
                                                                              include_self=True)
        idx = torch.arange(len(score), device=device)
        hit = score >= best[move_pos]
        first = torch.full((n,), len(score), device=device, dtype=torch.long).scatter_reduce(
            0, move_pos[hit], idx[hit], reduce="amin", include_self=True)
        pick = first.cpu().numpy() - flat_start
        pick_logp = logp[first].cpu().numpy()
    else:
        pick_logp = None
    return pick, pick_logp, torch.sigmoid(value.float()).cpu().numpy(), logp.cpu().numpy(), counts


def play_round(learner, clone, opponents, args, device, dtype, rng: random.Random, rating, seed_base: int):
    """Play `args.games` games to the end; returns the learner's positions (Rollout) and per-game results."""
    from polytopia_sim import engine_fast as ef

    n = args.games
    b = ef.Batch(n, size=14, workers=args.workers)
    seats = []  # per game: (controller of seat 1, of seat 2); "L" = learner, else an opponent index
    for i in range(n):
        tribes, mp = rng.sample(TRIBES, 2), rng.choice(MAPS)
        b.reset([i], [seed_base + i], tribes, map=mp, mode=MIGHT, action_limit=args.action_limit)
        if i % 2 == 0:
            seats.append(("L", "L"))
        else:
            o = rng.randrange(len(opponents))
            seats.append(("L", o) if rng.random() < 0.5 else (o, "L"))
    ro = Rollout()
    stopped = np.zeros(n, bool)
    step = 0
    learner.eval()
    while True:
        status = b.status()
        views = b.views()
        sc = views[1]
        live = np.flatnonzero((status == PLAYING) & ~stopped)
        over = live[sc[live, 1] >= args.max_turns]
        stopped[over] = True
        live = live[sc[live, 1] < args.max_turns]
        if len(live) == 0:
            break
        offsets, rows = b.moves()
        picks = np.full(n, -1, np.int64)
        groups: dict = {}
        for s in live:
            c = seats[s][int(sc[s, 0]) - 1]
            groups.setdefault(c, []).append(int(s))
        for c, sl in groups.items():
            sl = np.array(sl)
            if c == "L":
                pick, plogp, value, _, counts = policy_eval(learner, views, offsets, rows, sl, device, dtype, 1.0,
                                                            rating)
                _, _, _, clogp, _ = policy_eval(clone, views, offsets, rows, sl, device, dtype, None, rating)
                cstart = np.concatenate([[0], np.cumsum(counts)])
                for k, s in enumerate(sl):
                    ro.tiles.append(views[0][s].copy()); ro.scalars.append(views[1][s].copy())
                    ro.players.append(views[2][s].astype(np.int32)); ro.tech.append(views[3][s].copy())
                    ro.rows.append(rows[offsets[s]:offsets[s + 1]].copy())
                    ro.clone_logp.append(clogp[cstart[k]:cstart[k + 1]].astype(np.float32))
                    ro.pick.append(int(pick[k])); ro.logp.append(float(plogp[k])); ro.value.append(float(value[k]))
                    ro.slot.append(int(s)); ro.seat.append(int(sc[s, 0])); ro.step.append(step)
                picks[sl] = pick
            else:
                picks[sl] = opponents[c].act(views, offsets, rows, sl)[0]
        b.step(picks.tolist())
        step += 1
    status, winner = b.status(), b.winner()
    result = np.full((n, 3), 0.5, np.float32)  # [game, seat] -> reward of that seat
    games = []
    for i in range(n):
        if not stopped[i] and status[i] == 2 and winner[i] > 0:
            result[i, 1] = float(winner[i] == 1)
            result[i, 2] = float(winner[i] == 2)
        games.append({"seats": seats[i], "winner": 0 if stopped[i] else int(winner[i]),
                      "how": "turn limit" if stopped[i] else ef.STATUS[int(status[i])]})
    return ro, result, games


def gae(ro: Rollout, result, lam: float):
    """Advantages and lambda-returns per position, per (game, seat) trajectory; gamma 1, reward only at the end."""
    n = len(ro.pick)
    adv = np.zeros(n, np.float32)
    ret = np.zeros(n, np.float32)
    traj: dict = {}
    for i in range(n):
        traj.setdefault((ro.slot[i], ro.seat[i]), []).append(i)
    for (slot, seat), idx in traj.items():
        z = result[slot, seat]
        last = 0.0
        for j in reversed(range(len(idx))):
            i = idx[j]
            v_next = z if j == len(idx) - 1 else ro.value[idx[j + 1]]
            delta = v_next - ro.value[i]  # reward 0 until the end, folded into v_next at the last step
            last = delta + lam * last
            adv[i] = last
            ret[i] = last + ro.value[i]
    return adv, np.clip(ret, 0.0, 1.0)


def update(model, opt, scaler, ro: Rollout, adv, ret, args, device, dtype, rating) -> dict:
    # Batch norm stays in eval mode (running statistics, not updated): the games were played in eval mode, so the
    # policy being updated must be the one that played, and the clone's log-probs were computed the same way.
    # In train mode the first minibatch's ratios were already far from 1 (39% clipped) before any step.
    model.eval()
    n = len(ro.pick)
    counts = np.array([len(r) for r in ro.rows])
    offsets = np.concatenate([[0], np.cumsum(counts)])
    rows_all = np.concatenate(ro.rows)
    clone_all = np.concatenate(ro.clone_logp)
    tiles = np.stack(ro.tiles); scalars = np.stack(ro.scalars); players = np.stack(ro.players); tech = np.stack(ro.tech)
    old_logp = np.array(ro.logp, np.float32)
    picks = np.array(ro.pick)
    stats = {"pg": 0.0, "v": 0.0, "ent": 0.0, "kl_clone": 0.0, "clipfrac": 0.0, "approx_kl": 0.0, "n": 0}
    adv_t = (adv - adv.mean()) / (adv.std() + 1e-8)
    for _ in range(args.epochs):
        order = np.random.permutation(n)
        for k in range(0, n, args.minibatch):
            idx = np.sort(order[k:k + args.minibatch])
            if len(idx) < args.minibatch // 4:
                continue
            views = (tiles, scalars, players, tech)
            t, s, p, te, moves, move_pos, c, flat_start = raw_batch(views, offsets, rows_all, idx, device)
            starts = offsets[idx]
            move_rows = np.repeat(starts - flat_start, c) + np.arange(int(c.sum()))
            clone_lp = torch.from_numpy(clone_all[move_rows]).to(device).clamp(min=-1e4)
            m = len(idx)
            r = torch.full((m,), rating, device=device) if rating is not None else None
            with torch.autocast(device.type, enabled=dtype is not None, dtype=dtype or torch.float32):
                x, g = encode(t, s, p, te, r)
                logits, value = model(x, g, moves, move_pos)
            logits = logits.float().masked_fill(moves[:, 0] == RESIGN, -1e4)
            logp = segment_log_softmax(logits, move_pos, m)
            target_flat = torch.from_numpy(flat_start + picks[idx]).to(device)
            new = logp[target_flat]
            old = torch.from_numpy(old_logp[idx]).to(device)
            a = torch.from_numpy(adv_t[idx]).to(device)
            ratio = torch.exp(new - old)
            pg = -torch.min(ratio * a, ratio.clamp(1 - args.clip, 1 + args.clip) * a).mean()
            prob = logp.exp()
            finite = torch.isfinite(logp)
            plogp = torch.where(finite, prob * logp, torch.zeros_like(logp))
            ent = -seg_sum(plogp, move_pos, m).mean()
            kl_terms = torch.where(finite & torch.isfinite(clone_lp), prob * (logp - clone_lp), torch.zeros_like(logp))
            kl = seg_sum(kl_terms, move_pos, m).mean()
            v = F.binary_cross_entropy_with_logits(value.float(), torch.from_numpy(ret[idx]).to(device))
            loss = pg + args.value_coef * v - args.ent_coef * ent + args.kl_coef * kl
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            with torch.no_grad():
                stats["pg"] += pg.item(); stats["v"] += v.item(); stats["ent"] += ent.item()
                stats["kl_clone"] += kl.item()
                stats["clipfrac"] += ((ratio - 1).abs() > args.clip).float().mean().item()
                stats["approx_kl"] += (old - new).mean().item()
                stats["n"] += 1
    k = max(stats.pop("n"), 1)
    return {key: round(val / k, 4) for key, val in stats.items()}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", required=True, help="imitation checkpoint (the clone)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--updates", type=int, default=30)
    ap.add_argument("--games", type=int, default=64, help="games per update (half self-play)")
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
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--play-rating", type=float, default=2000.0)
    args = ap.parse_args(argv)

    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = (torch.bfloat16 if torch.cuda.get_device_capability(device) >= (8, 0) else torch.float16) \
        if device.type == "cuda" else None
    os.makedirs(args.out, exist_ok=True)
    model, ck = load_model(args.init, device)
    clone, _ = load_model(args.init, device)
    rc = bool(ck["args"].get("rating_conditioned", False))
    rating = (args.play_rating - 1500.0) / 400.0 if rc else None
    opponents = [Agent(args.init, device, temperature=1.0, rating=args.play_rating, name="clone")]
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
    scaler = torch.amp.GradScaler("cuda", enabled=dtype == torch.float16)
    log = open(os.path.join(args.out, "metrics.jsonl"), "a")
    ckpt_args = dict(ck["args"]) | {"ppo": vars(args)}

    def save(path):
        torch.save({"model": model.state_dict(), "config": ck["config"], "args": ckpt_args}, path + ".tmp")
        os.replace(path + ".tmp", path)

    t0 = time.time()
    for u in range(1, args.updates + 1):
        t1 = time.time()
        ro, result, games = play_round(model, clone, opponents, args, device, dtype, rng, rating,
                                       seed_base=20_000_000 + 1000 * u + 100_000 * args.seed)
        t2 = time.time()
        adv, ret = gae(ro, result, args.lam)
        st = update(model, opt, scaler, ro, adv, ret, args, device, dtype, rating)
        vs = [g for g in games if "L" in g["seats"] and g["seats"] != ("L", "L")]
        won = sum(1 for g in vs if g["winner"] and g["seats"][g["winner"] - 1] == "L")
        lost = sum(1 for g in vs if g["winner"] and g["seats"][g["winner"] - 1] != "L")
        rec = {"update": u, "positions": len(ro.pick), "play_secs": round(t2 - t1, 1),
               "update_secs": round(time.time() - t2, 1), "vs_pool_won": won, "vs_pool_lost": lost,
               "vs_pool_games": len(vs), "turn_limit": sum(g["how"] == "turn limit" for g in games),
               "mean_return": round(float(np.mean(ret)), 3)} | st
        print(json.dumps(rec), file=log, flush=True)
        print(json.dumps(rec), flush=True)
        save(os.path.join(args.out, "ckpt_last.pt"))
        if u % args.snapshot_every == 0 and u < args.updates:
            path = os.path.join(args.out, f"snap_{u:03d}.pt")
            save(path)
            opponents.append(Agent(path, device, temperature=1.0, rating=args.play_rating, name=f"snap{u}"))
    save(os.path.join(args.out, "ckpt_final.pt"))
    print(json.dumps({"finished": True, "secs": round(time.time() - t0)}), file=log, flush=True)


if __name__ == "__main__":
    main()
