"""Imitation (behaviour cloning) for one arm: predict the played move, and the game result as the value.

    python -m polybot.train_bc --train "shards/human/es_train/*.npz" --val "shards/human/es_val/*.npz" --out runs/D

--train takes globs joined by commas, or @file with one shard path per line (how arm B mixes in its AI share).

Writes to --out: metrics.jsonl (one line per evaluation), ckpt_best.pt (lowest validation policy loss),
ckpt_last.pt (to resume with --resume). Early stopping on the validation policy loss.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import time

import torch

from polybot import shards
from polybot.encoding import GLOBAL_DIM, TILE_CHANNELS, encode
from polybot.model import ModelConfig, PolicyValueNet, losses


def forward(model, b, rating_conditioned: bool):
    """Encode a raw batch already on the device and run the network: (move logits, value logits)."""
    x, g = encode(b.tiles, b.scalars, b.players, b.tech, b.rating if rating_conditioned else None)
    return model(x, g, b.moves, b.move_pos)


def amp_dtype(device, precision: str):
    """Mixed-precision type, or None for full fp32. bf16 only where the GPU does it natively (compute capability 8.0+:
    A100, L4); on a T4 (7.5) bf16 measured 9x slower than fp16, so fp16 with loss scaling is used there."""
    if device.type != "cuda" or precision == "fp32":
        return None
    if precision == "auto":
        precision = "bf16" if torch.cuda.get_device_capability(device) >= (8, 0) else "fp16"
    return {"bf16": torch.bfloat16, "fp16": torch.float16}[precision]


def evaluate(model, paths, args, device, dtype) -> dict:
    model.eval()
    tot = {"policy_nll": 0.0, "value_bce": 0.0, "acc": 0.0}
    n = 0
    with torch.no_grad(), torch.autocast(device.type, enabled=dtype is not None, dtype=dtype or torch.float32):
        for b in shards.iterate(paths, 512, shuffle=False, pin=device.type == "cuda"):
            b = b.to(device)
            logits, value = forward(model, b, args.rating_conditioned)
            p, v, a = losses(logits, value, b.move_pos, b.target_flat, b.outcome, b.tiles.shape[0])
            k = b.tiles.shape[0]
            tot["policy_nll"] += p.item() * k
            tot["value_bce"] += v.item() * k
            tot["acc"] += a.item() * k
            n += k
    model.train()
    return {f"val_{k}": v / max(n, 1) for k, v in tot.items()} | {"val_positions": n}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="", help="globs of training shards")
    ap.add_argument("--val", required=True, help="glob of validation shards (held-out players)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--init", default=None, help="checkpoint to start from (arm C's second stage)")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--rating-conditioned", action="store_true")
    ap.add_argument("--channels", type=int, default=96)
    ap.add_argument("--blocks", type=int, default=6)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--value-coef", type=float, default=0.5)
    ap.add_argument("--max-epochs", type=int, default=10)
    ap.add_argument("--eval-every", type=int, default=2000, help="steps between validations")
    ap.add_argument("--patience", type=int, default=3, help="validations without improvement before stopping")
    ap.add_argument("--max-steps", type=int, default=0, help="0 = no limit")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--precision", choices=["auto", "fp32", "bf16", "fp16"], default="auto")
    ap.add_argument("--loader-workers", type=int, default=2, help="data-loading processes (0: a thread)")
    ap.add_argument("--eval-only", action="store_true", help="evaluate --init on all of --val and exit")
    ap.add_argument("--val-shards", type=int, default=6, help="validation shards used at each evaluation (all at the end)")
    args = ap.parse_args(argv)

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = amp_dtype(device, args.precision)
    scaler = torch.amp.GradScaler("cuda", enabled=dtype == torch.float16)
    print(json.dumps({"device": str(device), "precision": str(dtype or "fp32")}), flush=True)
    os.makedirs(args.out, exist_ok=True)
    train_paths = shards.expand(args.train) if not args.eval_only else []
    val_paths = shards.expand(args.val)
    val_quick = val_paths[:args.val_shards] if args.val_shards > 0 else val_paths
    cfg = ModelConfig(tile_channels=TILE_CHANNELS, global_dim=GLOBAL_DIM + (1 if args.rating_conditioned else 0),
                      channels=args.channels, blocks=args.blocks)
    model = PolicyValueNet(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    state = {"step": 0, "epoch": 0, "best": math.inf, "bad_evals": 0}
    last_path, best_path = os.path.join(args.out, "ckpt_last.pt"), os.path.join(args.out, "ckpt_best.pt")
    if args.resume and os.path.exists(last_path):
        ck = torch.load(last_path, map_location=device)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); state = ck["state"]
        if "scaler" in ck:
            scaler.load_state_dict(ck["scaler"])
    elif args.init:
        model.load_state_dict(torch.load(args.init, map_location=device)["model"])
    log = open(os.path.join(args.out, "metrics.jsonl"), "a")
    if args.eval_only:
        rec = {"final": True, "eval_only": args.init} | evaluate(model, val_paths, args, device, dtype)
        print(json.dumps(rec), file=log, flush=True)
        print(json.dumps(rec), flush=True)
        return

    def save(path):
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(), "state": state,
                    "config": dataclasses.asdict(cfg), "args": vars(args)}, path + ".tmp")
        os.replace(path + ".tmp", path)

    t0, done = time.time(), False
    run = {"policy_nll": 0.0, "value_bce": 0.0, "acc": 0.0, "n": 0}
    timing = {"data": 0.0, "step": 0.0, "eval": 0.0}
    while state["epoch"] < args.max_epochs and not done:
        for b in shards.iterate(train_paths, args.batch, seed=args.seed + state["epoch"], pin=device.type == "cuda",
                                workers=args.loader_workers):
            t_got = time.time()
            timing["data"] += t_got - timing.pop("t_ready", t_got)
            b = b.to(device)
            with torch.autocast(device.type, enabled=dtype is not None, dtype=dtype or torch.float32):
                logits, value = forward(model, b, args.rating_conditioned)
            p, v, a = losses(logits, value, b.move_pos, b.target_flat, b.outcome, b.tiles.shape[0])
            loss = p + args.value_coef * v
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            state["step"] += 1
            for k, x in (("policy_nll", p), ("value_bce", v), ("acc", a)):
                run[k] += x.detach().float()  # summed on the GPU: no sync per step
            run["n"] += 1
            if state["step"] % args.eval_every == 0 or state["step"] == args.max_steps:
                torch.cuda.synchronize() if device.type == "cuda" else None
                timing["step"] += time.time() - t_got
                t_eval = time.time()
                m = evaluate(model, val_quick, args, device, dtype)
                timing["eval"] += time.time() - t_eval
                rec = {"step": state["step"], "epoch": state["epoch"], "secs": round(time.time() - t0, 1)}
                rec |= {f"train_{k}": float(run[k]) / max(run["n"], 1) for k in ("policy_nll", "value_bce", "acc")} | m
                rec |= {"ms_data_per_step": round(1000 * timing["data"] / max(run["n"], 1), 1),
                        "ms_compute_per_step": round(1000 * timing["step"] / max(run["n"], 1), 1),
                        "eval_secs": round(timing["eval"], 1)}
                timing = {"data": 0.0, "step": 0.0, "eval": 0.0}
                run = {"policy_nll": 0.0, "value_bce": 0.0, "acc": 0.0, "n": 0}
                if m["val_policy_nll"] < state["best"]:
                    state["best"], state["bad_evals"] = m["val_policy_nll"], 0
                    save(best_path)
                else:
                    state["bad_evals"] += 1
                save(last_path)
                print(json.dumps(rec), file=log, flush=True)
                print(json.dumps(rec), flush=True)
                if state["bad_evals"] >= args.patience or state["step"] == args.max_steps:
                    done = True
                    break
            else:
                timing["step"] += time.time() - t_got
            timing["t_ready"] = time.time()
        else:
            state["epoch"] += 1
    save(last_path)
    if not os.path.exists(best_path):
        save(best_path)
    # the best checkpoint on the whole validation set
    model.load_state_dict(torch.load(best_path, map_location=device)["model"])
    final = {"final": True, "step": state["step"], "secs": round(time.time() - t0, 1),
             "best_val_policy_nll_quick": state["best"]} | evaluate(model, val_paths, args, device, dtype)
    print(json.dumps(final), file=log, flush=True)
    print(json.dumps(final), flush=True)


if __name__ == "__main__":
    main()
