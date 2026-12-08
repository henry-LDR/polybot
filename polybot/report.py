"""Collect the bake-off's numbers into results/summary.json and a markdown table.

    python -m polybot.report --runs ../work/runs --results results
"""
from __future__ import annotations

import argparse
import json
import os

ARMS = ["A", "B", "C", "D"]


def last_final(path: str) -> dict | None:
    if not os.path.exists(path):
        return None
    finals = [json.loads(line) for line in open(path) if '"final"' in line]
    return finals[-1] if finals else None


def evals(path: str) -> list[dict]:
    if not os.path.exists(path):
        return []
    return [json.loads(line) for line in open(path) if '"step"' in line and '"final"' not in line]


def ppo_summary(path: str) -> dict | None:
    if not os.path.exists(path):
        return None
    recs = [json.loads(line) for line in open(path) if '"update"' in line]
    if not recs:
        return None
    won = sum(r["vs_pool_won"] for r in recs)
    lost = sum(r["vs_pool_lost"] for r in recs)
    games = sum(r["vs_pool_games"] for r in recs)
    return {"updates": len(recs), "positions": sum(r["positions"] for r in recs),
            "secs": round(sum(r["play_secs"] + r["update_secs"] for r in recs)),
            "vs_pool": f"{won}-{lost} of {games}", "last": recs[-1]}


def table(results: dict, names: list[str], label: str) -> list[str]:
    ais = [d for d in ("crazy", "hard") if any(f"{a} vs {d}" in results for a in names)]
    out = [f"### {label}", "", "| | " + " | ".join(names + [f"vs {d.capitalize()}" for d in ais]) + " |",
           "|---" * (len(names) + len(ais) + 1) + "|"]
    for a in names:
        cells = []
        for b in names:
            if a == b:
                cells.append("–")
                continue
            r = results.get(f"{a} vs {b}")
            if r:
                cells.append(f"{r['score']:.3f}")
            else:
                r = results.get(f"{b} vs {a}")
                cells.append(f"{1 - r['score']:.3f}" if r else "")
        for d in ais:
            r = results.get(f"{a} vs {d}")
            cells.append(f"{r['score']:.3f} ({r['wins']}-{r['losses']}-{r['draws']})" if r else "")
        out.append(f"| **{a}** | " + " | ".join(cells) + " |")
    out += ["", "Scores are from the row's side (win 1, draw 0.5); 400 games per pairing unless noted.", ""]
    out += opening_table(results, names)
    return out


def opening_table(results: dict, names: list[str]) -> list[str]:
    """Opening numbers from the games against the built-in AI (polybot/arena.py's docstring says what they are)."""
    rows = []
    for d in ("crazy", "hard"):
        for a in names:
            r = results.get(f"{a} vs {d}")
            if r and "opening" in r:
                rows.append((f"{a} (vs {d})", r["opening"]["a"]))
        ai = [results[f"{a} vs {d}"]["opening"]["b"] for a in names
              if f"{a} vs {d}" in results and "opening" in results[f"{a} vs {d}"]]
        if ai:
            keys = [k for k in ("income8", "explored6", "cities10", "city_levels10", "units10_total") if k in ai[0]]
            rows.append((f"built-in {d} (mean over its games)",
                         {k: round(sum(x[k] for x in ai if k in x) / len(ai), 2) for k in keys}))
    if not rows:
        return []
    out = ["Openings in the games against the built-in AI (means per game that reached the turn):", "",
           "| Side | income, turn 8 | tiles explored, turn 6 | cities, turn 10 | city levels, turn 10 | "
           "units, turn 10 | most common units, turn 10 |", "|---|---|---|---|---|---|---|"]
    for label, o in rows:
        top = ", ".join(f"{k} {v:.1f}" for k, v in list(o.get("units10", {}).items())[:3])
        out.append(f"| {label} | " + " | ".join(str(o.get(k, "")) for k in
                                                 ("income8", "explored6", "cities10", "city_levels10",
                                                  "units10_total")) + f" | {top} |")
    return out + [""]


def long_run(args, summary: dict) -> list[str]:
    """The longer PPO run from the bake-off's winner, if one was made (runs/*_ppo_long, results/long_ppo.json)."""
    out: list[str] = []
    for arm in ARMS:
        p = ppo_summary(os.path.join(args.runs, f"{arm}_ppo_long", "metrics.jsonl"))
        if not p:
            continue
        summary["ppo_long"] = {arm: p}
        out += [f"## Longer PPO run from arm {arm}", "",
                f"{p['updates']} updates, {p['positions']:,} learner positions, {p['secs'] / 3600:.1f} hours; "
                f"against the pool {p['vs_pool']} (wins-losses of games).", ""]
        path = os.path.join(args.results, "long_ppo.json")
        if os.path.exists(path):
            res = json.load(open(path))
            summary["arena"]["long_ppo.json"] = res
            out += ["| Pairing | score of the first | W-L-D |", "|---|---|---|"]
            for key, r in res.items():
                out.append(f"| {key} | {r['score']:.3f} | {r['wins']}-{r['losses']}-{r['draws']} |")
            out.append("")
            names = sorted({k.split(" vs ")[0] for k in res})
            out += opening_table(res, names)
    return out


def strip_paths(x):
    """Checkpoint paths in run records become relative to the work folder (runs/...), so no local path is published."""
    if isinstance(x, dict):
        return {k: strip_paths(v) for k, v in x.items()}
    if isinstance(x, list):
        return [strip_paths(v) for v in x]
    if isinstance(x, str) and ("/" in x or "\\" in x) and ":" in x[:3]:
        parts = x.replace("\\", "/").split("/")
        return "/".join(parts[parts.index("runs"):]) if "runs" in parts else parts[-1]
    return x


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--results", required=True)
    args = ap.parse_args(argv)
    summary = {"imitation": {}, "ppo": {}, "arena": {}}
    lines = ["# Bake-off results", ""]
    lines += ["## Imitation (validation: every elite/strong game of the 61 held-out players, 14x14 Might)", "",
              "| Arm | move match (top-1) | policy loss | value loss | steps | evaluations |", "|---|---|---|---|---|---|"]
    for arm in ARMS:
        f = last_final(os.path.join(args.runs, arm, "metrics.jsonl"))
        ev = evals(os.path.join(args.runs, arm, "metrics.jsonl"))
        summary["imitation"][arm] = {"final": f, "evals": ev}
        if f:
            steps = f.get("step", ev[-1]["step"] if ev else "")
            lines.append(f"| {arm} | {f['val_acc']:.3f} | {f['val_policy_nll']:.3f} | {f['val_value_bce']:.3f} | "
                         f"{steps} | {len(ev)} |")
    lines.append("")
    ai_stage = last_final(os.path.join(args.runs, "C1", "metrics.jsonl"))
    ai_on_human = last_final(os.path.join(args.runs, "C1_on_human", "metrics.jsonl"))
    if ai_stage:
        summary["imitation"]["C_ai_stage"] = {"final": ai_stage, "on_human_val": ai_on_human,
                                              "evals": evals(os.path.join(args.runs, "C1", "metrics.jsonl"))}
        lines.append(f"Arm C's AI stage alone (before the human fine-tune): move match {ai_stage['val_acc']:.3f} on "
                     f"held-out built-in AI games" + (f", {ai_on_human['val_acc']:.3f} on the human validation set "
                                                       f"(policy loss {ai_on_human['val_policy_nll']:.3f})"
                                                       if ai_on_human else "") + ".")
        lines.append("")
    for arm in ARMS:
        p = ppo_summary(os.path.join(args.runs, f"{arm}_ppo", "metrics.jsonl"))
        if p:
            summary["ppo"][arm] = p
    if summary["ppo"]:
        lines += ["## PPO round", "", "| Arm | updates | learner positions | minutes | vs pool (W-L of games) |",
                  "|---|---|---|---|---|"]
        for arm, p in summary["ppo"].items():
            lines.append(f"| {arm} | {p['updates']} | {p['positions']:,} | {p['secs'] / 60:.0f} | {p['vs_pool']} |")
        lines.append("")
    for name, label, names in (("raw_clones.json", "Raw clones", ARMS),
                               ("after_ppo.json", "After the PPO round", [f"{a}+ppo" for a in ARMS])):
        path = os.path.join(args.results, name)
        if os.path.exists(path):
            res = json.load(open(path))
            summary["arena"][name] = res
            lines += table(res, names, label)
    path = os.path.join(args.results, "ppo_gain.json")
    if os.path.exists(path):
        res = json.load(open(path))
        summary["arena"]["ppo_gain.json"] = res
        lines += ["### Each arm after its PPO round against its own clone", "",
                  "| Arm | score of the PPO model | W-L-D |", "|---|---|---|"]
        for arm in ARMS:
            r = res.get(f"{arm} vs {arm}+ppo")
            if r:
                lines.append(f"| {arm} | {1 - r['score']:.3f} | {r['losses']}-{r['wins']}-{r['draws']} |")
        lines.append("")
    lines += long_run(args, summary)
    os.makedirs(args.results, exist_ok=True)
    summary = strip_paths(summary)
    json.dump(summary, open(os.path.join(args.results, "summary.json"), "w", encoding="utf-8"), indent=1)
    open(os.path.join(args.results, "README.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
