"""Imitation for several networks at once, on batches streamed from games (polybot.data), with a benchmark against
the built-in Crazy AI at every evaluation.

    python -m polybot.imitate --nets original:6:0,deeper:9:0,attention:9:3 --ai-games 4500 --val-ai 40 \\
        --games-dir work/polytopia-matches/games --out runs/cmp/ai

Every network sees the same batches in the same order (one stream feeds them all), so the comparison is fair and the
games are replayed once. `--nets` lists name:blocks:attention-layers (96 channels each). Data: recorded human games
of the groups in `--human` (polybot.data.GROUPS), and/or `--ai-games` fresh built-in-AI games per epoch.

Writes to --out/<name>/: metrics.jsonl (one line per evaluation), ckpt_best.pt (lowest validation policy loss),
ckpt_last.pt; --out/progress.json (the latest evaluation of every network) and --out/DONE when finished. Run the same
command again after an interruption and it resumes from the last checkpoints (the interrupted epoch restarts with a
fresh shuffle). Each network stops on its own after `--patience` evaluations without a better validation loss.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import time

import torch

from polybot import bench, data
from polybot.agent import Agent
from polybot.encoding import GLOBAL_DIM, TILE_CHANNELS, encode
from polybot.model import ModelConfig, PolicyValueNet, losses


def amp_dtype(device, precision: str = "auto"):
    """bf16 where the GPU does it natively (compute capability 8.0+: A100, L4, G4); fp16 with loss scaling on a T4
    (bf16 measured 9x slower there); fp32 on the CPU."""
    if device.type != "cuda" or precision == "fp32":
        return None
    if precision == "auto":
        precision = "bf16" if torch.cuda.get_device_capability(device) >= (8, 0) else "fp16"
    return {"bf16": torch.bfloat16, "fp16": torch.float16}[precision]


def parse_nets(spec: str) -> list[tuple[str, int, int]]:
    out = []
    for part in spec.split(","):
        name, blocks, att = part.split(":")
        out.append((name, int(blocks), int(att)))
    return out


def atomic_save(obj, path: str) -> None:
    torch.save(obj, path + ".tmp")
    os.replace(path + ".tmp", path)


def write_json(obj, path: str) -> None:
    with open(path + ".tmp", "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(path + ".tmp", path)


class Learner:
    """One network with its optimiser, loss scaler, progress and files."""

    def __init__(self, name: str, cfg: ModelConfig, args, device, dtype):
        self.name, self.cfg, self.device, self.dtype = name, cfg, device, dtype
        self.dir = os.path.join(args.out, name)
        os.makedirs(self.dir, exist_ok=True)
        self.model = PolicyValueNet(cfg).to(device)
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        self.scaler = torch.amp.GradScaler("cuda", enabled=dtype == torch.float16)
        self.state = {"step": 0, "positions": 0, "best": math.inf, "bad_evals": 0, "stopped": False}
        self.args = args
        self.run = self.fresh_run()
        last = os.path.join(self.dir, "ckpt_last.pt")
        if os.path.exists(last):
            ck = torch.load(last, map_location=device, weights_only=False)
            self.model.load_state_dict(ck["model"])
            self.opt.load_state_dict(ck["opt"])
            self.scaler.load_state_dict(ck["scaler"])
            self.state = ck["state"]
            self.resumed = True
        else:
            self.resumed = False
            if args.init:
                path = os.path.join(args.init, name, f"ckpt_{args.init_which}.pt")
                self.model.load_state_dict(torch.load(path, map_location=device, weights_only=False)["model"])
        self.log = open(os.path.join(self.dir, "metrics.jsonl"), "a")

    @staticmethod
    def fresh_run():
        return {"policy_nll": 0.0, "value_bce": 0.0, "acc": 0.0, "n": 0}

    def train_step(self, b):
        with torch.autocast(self.device.type, enabled=self.dtype is not None, dtype=self.dtype or torch.float32):
            x, g = encode(b.tiles, b.scalars, b.players, b.tech)
            logits, value = self.model(x, g, b.moves, b.move_pos)
        p, v, a = losses(logits, value, b.move_pos, b.target_flat, b.outcome, b.tiles.shape[0])
        loss = p + self.args.value_coef * v
        self.opt.zero_grad(set_to_none=True)
        self.scaler.scale(loss).backward()
        self.scaler.unscale_(self.opt)
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        self.scaler.step(self.opt)
        self.scaler.update()
        self.state["step"] += 1
        self.state["positions"] += b.tiles.shape[0]
        for k, x in (("policy_nll", p), ("value_bce", v), ("acc", a)):
            self.run[k] += x.detach().float()
        self.run["n"] += 1

    def checkpoint(self, which: str):
        atomic_save({"model": self.model.state_dict(), "opt": self.opt.state_dict(), "scaler": self.scaler.state_dict(),
                     "state": self.state, "config": dataclasses.asdict(self.cfg),
                     "args": {"rating_conditioned": False, "imitate": vars(self.args)}},
                    os.path.join(self.dir, f"ckpt_{which}.pt"))


def evaluate(learners, batches_fn, device) -> dict:
    """Validation loss and move match of each network over the same positions."""
    tot = {l.name: {"policy_nll": 0.0, "value_bce": 0.0, "acc": 0.0} for l in learners}
    n = 0
    for l in learners:
        l.model.eval()
    with torch.no_grad():
        for b in batches_fn():
            b = b.to(device)
            k = b.tiles.shape[0]
            for l in learners:
                with torch.autocast(device.type, enabled=l.dtype is not None, dtype=l.dtype or torch.float32):
                    x, g = encode(b.tiles, b.scalars, b.players, b.tech)
                    logits, value = l.model(x, g, b.moves, b.move_pos)
                p, v, a = losses(logits, value, b.move_pos, b.target_flat, b.outcome, k)
                for key, val in (("policy_nll", p), ("value_bce", v), ("acc", a)):
                    tot[l.name][key] += val.item() * k
            n += k
    for l in learners:
        l.model.train()
    return {name: {f"val_{k}": round(v / max(n, 1), 4) for k, v in t.items()} | {"val_positions": n}
            for name, t in tot.items()}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--nets", default="original:6:0,deeper:9:0,attention:9:3")
    ap.add_argument("--out", required=True)
    ap.add_argument("--games-dir", required=True, help="polytopia-matches/games")
    ap.add_argument("--human", default="", help="groups of human games to train on, e.g. es_train")
    ap.add_argument("--ai-games", type=int, default=0, help="fresh built-in-AI games per epoch")
    ap.add_argument("--val", default="es_val", help="group of human games to validate on ('' for none)")
    ap.add_argument("--val-games", type=int, default=150, help="validation games at each evaluation (all at the end)")
    ap.add_argument("--val-ai", type=int, default=0, help="held-out built-in-AI games to validate on instead")
    ap.add_argument("--init", default=None, help="a previous stage's --out: each network starts from its checkpoint")
    ap.add_argument("--init-which", default="best", choices=["best", "last"])
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--value-coef", type=float, default=0.5)
    ap.add_argument("--eval-every", type=int, default=3000, help="steps between evaluations")
    ap.add_argument("--patience", type=int, default=3, help="0: never stop early")
    ap.add_argument("--bench-seeds", type=int, default=24, help="seeds (x2 seats) against Crazy at each evaluation")
    ap.add_argument("--final-bench-seeds", type=int, default=100)
    ap.add_argument("--buffer", type=int, default=32768, help="positions shuffled together")
    ap.add_argument("--workers", type=int, default=0, help="Rust threads (0: every core)")
    ap.add_argument("--max-steps", type=int, default=0, help="stop the stage after this many steps (0: no limit)")
    ap.add_argument("--save-every-min", type=float, default=10, help="checkpoint at least this often")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--precision", choices=["auto", "fp32", "bf16", "fp16"], default="auto")
    args = ap.parse_args(argv)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True
    dtype = amp_dtype(device, args.precision)
    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(args.seed)
    learners = [Learner(name, ModelConfig(TILE_CHANNELS, GLOBAL_DIM, blocks=b, attention=a), args, device, dtype)
                for name, b, a in parse_nets(args.nets)]
    shared_path = os.path.join(args.out, "progress.json")
    shared = json.load(open(shared_path)) if os.path.exists(shared_path) else {}
    stage = shared.get("stage", {"epoch": 0, "restarts": 0, "step": 0})
    if any(l.resumed for l in learners):
        stage["restarts"] += 1
    print(json.dumps({"device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
                      "precision": str(dtype or "fp32"), "cpus": os.cpu_count(), "stage": stage,
                      "nets": {l.name: sum(p.numel() for p in l.model.parameters()) for l in learners}}), flush=True)

    human = [g for grp in args.human.split(",") if grp for g in data.human_games(grp, args.games_dir)]
    if args.val_ai:
        val_ai, val_human = data.ai_games(args.val_ai, seed=999), []
    else:
        val_ai, val_human = [], data.human_games(args.val, args.games_dir) if args.val else []
    quick = val_human[:args.val_games] if val_human else val_ai

    def val_batches(full: bool):
        games_h = val_human if full else quick if val_human else []
        games_a = val_ai
        return lambda: data.iterate(human=games_h, ai=games_a, batch_size=512, shuffle=False, buffer=8192,
                                    workers=args.workers, pin=device.type == "cuda")

    def agents(ls):
        return {l.name: Agent(None, device, model=l.model, name=l.name) for l in ls}

    def evaluation(final: bool = False):
        active = [l for l in learners if not l.state["stopped"]] if not final else learners
        t0 = time.time()
        m = evaluate(active, val_batches(final), device)
        t1 = time.time()
        seeds = args.final_bench_seeds if final else args.bench_seeds
        bm = bench.vs_ai(agents(active), seeds=seeds, workers=args.workers) if seeds > 0 else {}
        t2 = time.time()
        for l in active:
            rec = {"step": l.state["step"], "positions": l.state["positions"], "epoch": stage["epoch"],
                   "secs": round(elapsed(), 1)}
            if not final:
                rec |= {f"train_{k}": round(float(l.run[k]) / max(l.run["n"], 1), 4)
                        for k in ("policy_nll", "value_bce", "acc")}
            rec |= m[l.name]
            if l.name in bm:
                rec |= {"vs_crazy": bm[l.name]}
            rec |= {"eval_secs": round(t1 - t0, 1), "bench_secs": round(t2 - t1, 1)}
            if final:
                rec["final"] = True
            else:
                l.run = Learner.fresh_run()
                if m[l.name]["val_policy_nll"] < l.state["best"]:
                    l.state["best"], l.state["bad_evals"] = m[l.name]["val_policy_nll"], 0
                    l.checkpoint("best")
                else:
                    l.state["bad_evals"] += 1
                if args.patience and l.state["bad_evals"] >= args.patience:
                    l.state["stopped"] = True
                l.checkpoint("last")
            print(json.dumps(rec), file=l.log, flush=True)
            print(json.dumps({"net": l.name} | rec), flush=True)
            shared.setdefault("latest", {})[l.name] = rec
        save_progress()

    def elapsed():
        return secs_before + time.time() - t_start

    def save_progress():
        shared["stage"] = stage
        shared["secs"] = round(elapsed(), 1)
        write_json(shared, shared_path)

    secs_before = shared.get("secs", 0)
    t_start = time.time()
    rate_t, rate_n = time.time(), 0
    last_save = time.time()
    while stage["epoch"] < args.epochs and any(not l.state["stopped"] for l in learners):
        seed = args.seed * 1_000_000 + stage["epoch"] * 1000 + stage["restarts"]
        ai = data.ai_games(args.ai_games, seed=args.seed * 100 + stage["epoch"] * 10 + stage["restarts"] % 10) \
            if args.ai_games else []
        st: dict = {}
        for b in data.iterate(human=human, ai=ai, batch_size=args.batch, seed=seed, buffer=args.buffer,
                              workers=args.workers, pin=device.type == "cuda", stats=st):
            b = b.to(device)
            active = [l for l in learners if not l.state["stopped"]]
            if not active:
                break
            for l in active:
                l.train_step(b)
            stage["step"] += 1
            rate_n += b.tiles.shape[0]
            at_limit = bool(args.max_steps) and stage["step"] >= args.max_steps
            if stage["step"] % args.eval_every == 0 or at_limit:
                if device.type == "cuda":
                    torch.cuda.synchronize()
                shared["positions_per_sec"] = round(rate_n / (time.time() - rate_t), 1)
                evaluation()
                rate_t, rate_n = time.time(), 0
                last_save = time.time()
            if at_limit:
                for l in learners:
                    l.state["stopped"] = True
                    l.checkpoint("last")
            elif time.time() - last_save > 60 * args.save_every_min:
                for l in learners:
                    l.checkpoint("last")
                save_progress()
                last_save = time.time()
        else:
            stage["epoch"] += 1
            stage["restarts"] = 0
            print(json.dumps({"epoch_done": stage["epoch"], "stream": st}), flush=True)
            for l in learners:
                l.checkpoint("last")
            save_progress()
            continue
        break
    for l in learners:
        l.checkpoint("last")
        if not os.path.exists(os.path.join(l.dir, "ckpt_best.pt")):
            l.checkpoint("best")
    # the final numbers: each network's best checkpoint on the whole validation set, and a longer Crazy benchmark
    for l in learners:
        l.model.load_state_dict(torch.load(os.path.join(l.dir, "ckpt_best.pt"), map_location=device,
                                           weights_only=False)["model"])
    evaluation(final=True)
    open(os.path.join(args.out, "DONE"), "w").write(time.strftime("%Y-%m-%d %H:%M:%S"))


if __name__ == "__main__":
    main()
