"""The three-network comparison, start to finish: original (6 blocks), deeper (9 blocks), deeper with attention (9
blocks + 3 attention layers), trained the same way on the same batches.

    python -m polybot.pipeline --games-dir /content/work/polytopia-matches/games --out /content/drive/MyDrive/polybot/runs/cmp
    python -m polybot.pipeline --out ... --status          # where it stands

Stages (each in its own folder under --out; arm C's recipe, the bake-off winner):
1. ai:     imitation on fresh built-in-AI games (hard and crazy), validated on held-out AI games;
2. human:  imitation on elite and strong human games, from stage 1, early-stopped on the held-out players' games;
3. ppo:    PPO from stage 2 (self-play plus a pool of frozen opponents, KL anchor to the clone);
4. arena:  the clones and the PPO networks against Crazy, and the PPO networks against each other.
With --step1, both imitation stages use the step-1 inputs and guessing outputs (polybot.extras), random board
rotations, and train the value only at the first decision of each turn; the AI stage starts with fog pretraining on
freshly generated maps. --step2 does the same with the step-2 inputs added (economy and city numbers, defence
bonuses, unit stats, enemy memory, and each move's price); --step3 adds each move's effects and threat maps.
Every evaluation of every stage includes a benchmark against the built-in Crazy AI. A stage with a DONE file is
skipped; an unfinished one resumes from its last checkpoint, so after an interruption run the same command again.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

NETS = "original:6:0,deeper:9:0,attention:9:3"


def stage_cmds(a) -> list[tuple[str, list[str]]]:
    py = [sys.executable, "-m"]
    o = a.out
    common = ["--games-dir", a.games_dir, "--workers", str(a.workers), "--bench-seeds", str(a.bench_seeds),
              "--max-steps", str(a.max_steps), "--final-bench-seeds", str(a.final_bench_seeds)]
    step = 3 if a.step3 else 2 if a.step2 else 1 if a.step1 else 0
    if step:
        common += ["--extras", str(step), "--rotate", "--value-starts"]
    return [
        ("ai", py + ["polybot.imitate", "--nets", a.nets, "--out", f"{o}/ai", "--ai-games", str(a.ai_games),
                     "--val-ai", str(a.val_ai), "--epochs", "1", "--patience", "0", "--eval-every",
                     str(a.eval_every)] + common + (["--maps", str(a.map_steps)] if step else [])),
        ("human", py + ["polybot.imitate", "--nets", a.nets, "--out", f"{o}/human", "--human", "es_train",
                        "--val", "es_val", "--init", f"{o}/ai", "--init-which", "last", "--epochs",
                        str(a.human_epochs), "--patience", "3", "--eval-every", str(a.eval_every),
                        "--val-games", str(a.val_games)] + common),
        ("ppo", py + ["polybot.ppo_pool", "--nets", ",".join(n.split(":")[0] for n in a.nets.split(",")),
                      "--init", f"{o}/human", "--out", f"{o}/ppo", "--updates", str(a.ppo_updates),
                      "--games", str(a.ppo_games), "--workers", str(a.workers), "--bench-seeds", str(a.ppo_bench_seeds),
                      "--final-bench-seeds", str(a.final_bench_seeds), "--patience", str(a.ppo_patience),
                      "--min-updates", str(a.ppo_min_updates), "--bench-seed-base", "950000"]
                + (["--score-coef", "0.1"] if step else [])),
        ("arena", py + ["polybot.pipeline", "--arena-only", "--nets", a.nets, "--out", o, "--workers",
                        str(a.workers), "--arena-seeds", str(a.arena_seeds)]),
    ]


def arena(a) -> None:
    """The finished networks: each clone and each PPO network against Crazy (200 games each), and the PPO networks
    against each other (100 games per pair)."""
    import torch

    from polybot import bench
    from polybot.agent import Agent

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    names = [n.split(":")[0] for n in a.nets.split(",")]
    out_path = f"{a.out}/arena/results.json"
    os.makedirs(f"{a.out}/arena", exist_ok=True)
    res = json.load(open(out_path)) if os.path.exists(out_path) else {}

    def save():
        with open(out_path + ".tmp", "w") as f:
            json.dump(res, f, indent=1)
        os.replace(out_path + ".tmp", out_path)

    if "clones_vs_crazy" not in res:
        clones = {n: Agent(f"{a.out}/human/{n}/ckpt_best.pt", dev, name=n) for n in names}
        res["clones_vs_crazy"] = bench.vs_ai(clones, seeds=a.arena_seeds, workers=a.workers)
        save()
    ppo = {n: Agent(f"{a.out}/ppo/{n}/ckpt_final.pt", dev, name=n) for n in names}
    if "ppo_vs_crazy" not in res:
        res["ppo_vs_crazy"] = bench.vs_ai(ppo, seeds=a.arena_seeds, workers=a.workers)
        save()
    if "ppo_round_robin" not in res:
        res["ppo_round_robin"] = bench.round_robin(ppo, seeds=max(a.arena_seeds // 2, 1), workers=a.workers)
        save()
    print(json.dumps(res, indent=1), flush=True)
    open(f"{a.out}/arena/DONE", "w").write(time.strftime("%Y-%m-%d %H:%M:%S"))


def status(a) -> None:
    """One line per network per stage: where it is and its latest numbers."""
    for st in ("ai", "human", "ppo", "arena"):
        d = f"{a.out}/{st}"
        if not os.path.isdir(d):
            print(f"{st}: not started")
            continue
        done = os.path.exists(f"{d}/DONE")
        print(f"{st}: {'done' if done else 'running or interrupted'}")
        p = f"{d}/progress.json"
        if os.path.exists(p):
            pr = json.load(open(p))
            for net, rec in pr.get("latest", {}).items():
                vc = rec.get("vs_crazy", {})
                keys = ("step", "update", "epoch", "positions", "val_acc", "val_policy_nll", "val_value_bce",
                        "vs_pool_won", "vs_pool_lost", "kl_clone", "best_update", "best_score", "stopped")
                line = ", ".join(f"{k} {rec[k]}" for k in keys if k in rec)
                crazy = f" | vs Crazy {vc['score']} ({vc['won']}-{vc['lost']}-{vc['drawn']})" if vc else ""
                print(f"  {net}: {line}{crazy}")
            if "positions_per_sec" in pr:
                print(f"  training speed: {pr['positions_per_sec']} positions/s (all networks together)")
        if st == "arena" and os.path.exists(f"{d}/results.json"):
            print(json.dumps(json.load(open(f"{d}/results.json")), indent=1))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--games-dir", default="")
    ap.add_argument("--nets", default=NETS)
    ap.add_argument("--ai-games", type=int, default=4500, help="about 660 positions each")
    ap.add_argument("--human-epochs", type=int, default=6)
    ap.add_argument("--ppo-updates", type=int, default=120,
                    help="self-play updates at most; with --ppo-patience a network stops sooner once it stops "
                         "improving")
    ap.add_argument("--ppo-patience", type=int, default=4,
                    help="benchmarks against Crazy (5 updates apart) without a new best before a network's self-play "
                         "stops; it then keeps its best version (0: play every update and keep the last)")
    ap.add_argument("--ppo-min-updates", type=int, default=30, help="no network's self-play stops before this update")
    ap.add_argument("--ppo-bench-seeds", type=int, default=50,
                    help="x2 seats against Crazy at each self-play benchmark, on seeds apart from the arena's")
    ap.add_argument("--ppo-games", type=int, default=64)
    ap.add_argument("--eval-every", type=int, default=3000)
    ap.add_argument("--bench-seeds", type=int, default=24, help="x2 seats against Crazy at each evaluation")
    ap.add_argument("--final-bench-seeds", type=int, default=50, help="x2 seats against Crazy at each stage's end")
    ap.add_argument("--arena-seeds", type=int, default=100, help="x2 seats per pairing in the final arena")
    ap.add_argument("--val-ai", type=int, default=40)
    ap.add_argument("--val-games", type=int, default=150)
    ap.add_argument("--max-steps", type=int, default=0, help="per imitation stage, for a quick trial")
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--stages", default="ai,human,ppo,arena")
    ap.add_argument("--step1", action="store_true",
                    help="step 1 of the design doc: new inputs and guessing outputs, rotations, value at turn starts")
    ap.add_argument("--step2", action="store_true",
                    help="--step1 plus the step-2 inputs: economy and city numbers, defence bonuses, unit stats, "
                         "enemy memory, move prices")
    ap.add_argument("--step3", action="store_true",
                    help="--step2 plus step 3: each move's effects and the threat and reach maps")
    ap.add_argument("--map-steps", type=int, default=2000,
                    help="with --step1: batches of fog pretraining on generated maps before the AI games")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--arena-only", action="store_true")
    a = ap.parse_args(argv)
    if a.status:
        return status(a)
    if a.arena_only:
        return arena(a)
    os.makedirs(a.out, exist_ok=True)
    want = a.stages.split(",")
    for name, cmd in stage_cmds(a):
        if name not in want:
            continue
        if os.path.exists(f"{a.out}/{name}/DONE"):
            print(f"== {name}: already done", flush=True)
            continue
        print(f"== {name}: starting {time.strftime('%H:%M:%S')}", flush=True)
        t = time.time()
        r = subprocess.run(cmd)
        if r.returncode != 0:
            print(f"== {name}: failed with exit code {r.returncode}", flush=True)
            sys.exit(r.returncode)
        print(f"== {name}: finished in {(time.time() - t) / 60:.1f} min", flush=True)
    print("== all stages done", flush=True)


if __name__ == "__main__":
    main()
