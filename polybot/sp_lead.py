"""The lead of one network's self-play spread over several machines (see polybot.selfplay, --sync-dir).

The machines play and learn; the lead only watches. Every --every minutes it averages the newest weights of every
machine heard from in the last --stale minutes, benchmarks that average against the Crazy AI (--bench-seeds seeds x
both seats, on seeds apart from the arena's), keeps the best as ckpt_best.pt, and logs how many games the machines
have played together. It stops them (STOP in the sync folder) after --total-games games, --hours hours, or --patience
benchmarks in a row without a new best (once --min-games games are played), then saves the best as ckpt_final.pt and
benchmarks it on the arena's seeds.

Writes to --out: lead.jsonl (one line per round), ckpt_best.pt, ckpt_final.pt, progress.json, DONE. Run it again after
an interruption and it carries on from progress.json.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time

import torch

from polybot import bench
from polybot.agent import Agent, load_model
from polybot.imitate import atomic_save, write_json


def newest(sync_dir: str, stale_min: float) -> tuple[list[dict], dict]:
    """The newest weights of every machine heard from in the last `stale_min` minutes, and every machine's report
    (games, update, time) whatever its age."""
    files: dict[int, list] = {}
    reports = {}
    now = time.time()
    for f in os.listdir(sync_dir):
        path = os.path.join(sync_dir, f)
        m = re.fullmatch(r"m(\d+)_u(\d+)\.pt", f)
        if m:
            try:
                if now - os.path.getmtime(path) <= stale_min * 60:
                    files.setdefault(int(m[1]), []).append((int(m[2]), path))
            except OSError:
                pass
            continue
        m = re.fullmatch(r"m(\d+)\.json", f)
        if m:
            try:
                reports[int(m[1])] = json.load(open(path))
            except Exception:
                pass
    weights = []
    for _, mine in sorted(files.items()):
        for _, path in sorted(mine, reverse=True):
            try:
                weights.append(torch.load(path, map_location="cpu", weights_only=True))
                break
            except Exception:  # still being copied in: that machine's previous file
                continue
    return weights, reports


def average(ref: dict, others: list[dict]) -> dict:
    """The mean of `others` for floating tensors; everything else as `ref` has it."""
    return {k: (sum(o[k].float() for o in others) / len(others)).to(v.dtype) if v.is_floating_point() else v
            for k, v in ref.items()}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--init", required=True, help="the checkpoint the machines started from (for its config)")
    ap.add_argument("--sync-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--every", type=float, default=20.0, help="minutes between rounds")
    ap.add_argument("--stale", type=float, default=30.0, help="minutes without news after which a machine is left out")
    ap.add_argument("--bench-seeds", type=int, default=100)
    ap.add_argument("--bench-seed-base", type=int, default=950_000)
    ap.add_argument("--final-bench-seeds", type=int, default=100)
    ap.add_argument("--total-games", type=int, default=10_000_000)
    ap.add_argument("--hours", type=float, default=0.0, help="stop after this many hours in all (0: no limit)")
    ap.add_argument("--patience", type=int, default=0,
                    help="stop after this many benchmarks in a row without a new best (0: never)")
    ap.add_argument("--min-games", type=int, default=0, help="games played before --patience can stop the run")
    ap.add_argument("--workers", type=int, default=0, help="Rust threads (0: every core)")
    args = ap.parse_args(argv)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out, exist_ok=True)
    os.makedirs(args.sync_dir, exist_ok=True)
    stop_file = os.path.join(args.sync_dir, "STOP")
    progress_path = os.path.join(args.out, "progress.json")
    progress = json.load(open(progress_path)) if os.path.exists(progress_path) else {}
    if "started" not in progress:
        progress["started"] = time.time()
        if os.path.exists(stop_file):
            os.remove(stop_file)  # left by an earlier run on this folder
    model, ck = load_model(args.init, device)
    ck_args = dict(ck.get("args", {})) | {"sp_lead": vars(args)}

    def bench_now(seeds: int, seed_base: int) -> dict:
        return bench.vs_ai({"lead": Agent(None, device, model=model, name="lead")}, seeds=seeds, seed_base=seed_base,
                           workers=args.workers)["lead"]

    def save(which: str, extra: dict):
        atomic_save({"model": model.state_dict(), "config": ck["config"], "args": ck_args, "state": extra},
                    os.path.join(args.out, f"{which}.pt"))

    log = open(os.path.join(args.out, "lead.jsonl"), "a")
    stop = progress.get("stopped")
    while stop is None:
        t0 = time.time()
        weights, reports = newest(args.sync_dir, args.stale)
        total = sum(int(r.get("games", 0)) for r in reports.values())
        alive = sum(time.time() - float(r.get("time", 0)) <= args.stale * 60 for r in reports.values())
        rec = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "hours": round((time.time() - progress["started"]) / 3600, 2),
               "total_games": total, "machines_alive": alive, "averaged": len(weights)}
        last = progress.get("last")
        if last and rec["hours"] > last["hours"]:
            rec["games_per_s"] = round((total - last["total_games"]) / ((rec["hours"] - last["hours"]) * 3600), 1)
        if weights and args.bench_seeds:
            model.load_state_dict(average(model.state_dict(), weights))
            rec["vs_crazy"] = bench_now(args.bench_seeds, args.bench_seed_base)
            score = rec["vs_crazy"]["score"]
            best = progress.get("best")
            if best is None or score > best["score"]:
                progress["best"], progress["since_best"] = {"score": score, "total_games": total, "time": rec["time"]}, 0
                save("ckpt_best", {"total_games": total, "score": score})
            else:
                progress["since_best"] = progress.get("since_best", 0) + 1
            rec["best_score"] = progress["best"]["score"]
            rec["best_at_games"] = progress["best"]["total_games"]
        if total >= args.total_games:
            stop = f"{total} games"
        elif args.hours and rec["hours"] >= args.hours:
            stop = f"{args.hours} hours"
        elif args.patience and total >= args.min_games and progress.get("since_best", 0) >= args.patience:
            stop = f"no new best in {args.patience} benchmarks"
        progress["last"] = rec
        print(json.dumps(rec), file=log, flush=True)
        print(json.dumps(rec), flush=True)
        write_json(progress, progress_path)
        if stop is None:
            time.sleep(max(0.0, args.every * 60 - (time.time() - t0)))

    open(stop_file, "w").write(f"{stop}\n")
    progress["stopped"] = stop
    best = os.path.join(args.out, "ckpt_best.pt")
    if os.path.exists(best):
        model.load_state_dict(torch.load(best, map_location=device, weights_only=False)["model"])
        save("ckpt_final", {"from": "best", **progress["best"]})
        if args.final_bench_seeds and "final_bench" not in progress:
            progress["final_bench"] = bench_now(args.final_bench_seeds, bench.SEED_BASE)
            print(json.dumps({"final": True, "vs_crazy": progress["final_bench"]}), flush=True)
    write_json(progress, progress_path)
    open(os.path.join(args.out, "DONE"), "w").write(time.strftime("%Y-%m-%d %H:%M:%S"))


if __name__ == "__main__":
    main()
