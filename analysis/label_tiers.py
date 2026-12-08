import json, os, sys, collections, csv, statistics as stt
S = sys.argv[1]; OUT = sys.argv[2]
games = [json.loads(l) for l in open(os.path.join(S, "out/games.jsonl"), encoding="utf-8")]
tourn = json.load(open(os.path.join(S, "out/tourn.json")))
R = json.load(open(os.path.join(S, "out/ratings.json"))); elo, nrated = R["elo"], R["n"]
info = {}
with open(os.path.join(S, "data/polytopia-matches/lists/game_info.tsv"), encoding="utf-8") as f:
    for r in csv.DictReader(f, delimiter="\t"): info[r["game_id"]] = r
okey = lambda gid: gid.split("-")[-1]
# heavy accounts (likely bots / collectors): flagged for inspection, not excluded blindly
acct_games = collections.Counter(p["acct"] for g in games if "error" not in g for p in g["players"])
acct_t = collections.Counter(p["acct"] for g in games if "error" not in g and tourn.get(g["id"]) for p in g["players"])
heavy = {x for x, c in acct_games.items() if c >= 1000 and acct_t[x] < 0.05 * c}
print("high-volume non-tournament accounts:", [(x[:8], acct_games[x]) for x in heavy])
# tournament structure: games per tournament, players, per-player game order and losses
by_t = collections.defaultdict(list)
for g in games:
    t = tourn.get(g["id"])
    if t: by_t[t].append(g)
tstats = {}
stage = {}  # game id -> round index (1 = player's first game in that tournament)
for t, gs in by_t.items():
    gs.sort(key=lambda g: okey(g["id"]))
    seen = collections.Counter(); losses = collections.Counter(); players = set()
    for g in gs:
        if "error" in g: continue
        accts = [p["acct"] for p in g["players"]]
        stage[g["id"]] = 1 + max(seen[a] for a in accts)
        for a in accts: seen[a] += 1; players.add(a)
        if len(g["winners"]) == 1:
            for p in g["players"]:
                if p["id"] != g["winners"][0]: losses[p["acct"]] += 1
    rated = [elo[a] for a in players if nrated.get(a, 0) >= 5]
    tstats[t] = dict(n=len(gs), players=len(players), max_round=max(seen.values()) if seen else 0,
                     knockout=bool(losses) and max(losses.values()) <= 1,
                     elo=stt.mean(rated) if rated else None)
rows = []
for g in games:
    gid = g["id"]; t = tourn.get(gid)
    row = dict(game_id=gid, tournament=t or "", tourn_games=tstats[t]["n"] if t else 0,
               tourn_players=tstats[t]["players"] if t else 0, tourn_knockout=tstats[t]["knockout"] if t else "",
               round=stage.get(gid, ""), tourn_max_round=tstats[t]["max_round"] if t else "")
    if "error" in g:
        row.update(tier="unreadable", reason="old save version"); rows.append(row); continue
    ps = g["players"]
    e = [elo.get(p["acct"]) for p in ps]; n = [nrated.get(p["acct"], 0) for p in ps]
    row.update(game_type=g["game_type"], version=g["version"], map_w=g["w"], mode=g["rules_mode"], players=len(ps), turns=g["turn"],
               commands=g["commands"], ended=g["status"] == 4,
               resigned=any(p["resigned_turn"] >= 0 for p in ps),
               ai_seat=any(p["handicap"] != 1 for p in ps),
               elo_mean=round(stt.mean(x for x in e if x is not None)) if all(x is not None for x in e) else "",
               elo_min=round(min(e)) if all(x is not None for x in e) else "",
               min_rated_games=min(n) if n else 0,
               p1=ps[0]["acct"] if ps else "", p2=ps[1]["acct"] if len(ps) > 1 else "")
    if len(ps) != 2: tier, why = "other format", f"{len(ps)} players"
    elif g["turn"] < 3: tier, why = "forfeit", "ended before turn 3"
    elif row["ai_seat"]: tier, why = "vs built-in AI", "a seat has an AI handicap"
    elif any(p["acct"] in heavy for p in ps): tier, why = "high-volume account", "one account plays ~1,600 non-tournament games: possibly a bot"
    elif min(n) < 5: tier, why = "unknown skill", "a player has under 5 rated games"
    elif row["elo_min"] >= 1793: tier, why = "elite", "both players in the top 20% by rating"
    elif row["elo_mean"] >= 1587 and row["elo_min"] >= 1450: tier, why = "strong", "average rating above median, no weak player"
    elif row["elo_mean"] < 1450: tier, why = "low", "average rating in the bottom quarter or so"
    else: tier, why = "middle", "rated, middle of the field"
    row.update(tier=tier, reason=why); rows.append(row)
cols = ["game_id", "tier", "reason", "tournament", "tourn_games", "tourn_players", "tourn_knockout", "round", "tourn_max_round",
        "elo_mean", "elo_min", "min_rated_games", "players", "turns", "commands", "game_type", "ended", "resigned", "ai_seat", "version", "map_w", "mode", "p1", "p2"]
with open(OUT, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore"); w.writeheader(); w.writerows(rows)
json.dump({"tstats": tstats}, open(os.path.join(S, "out/tstats.json"), "w"))
# ---------- summaries
C = collections.Counter
print("TIERS", C(r["tier"] for r in rows).most_common())
print("TIERS x tournament", C((r["tier"], bool(r["tournament"])) for r in rows).most_common())
def desc(rs, label):
    rs = [r for r in rs if r.get("turns") not in (None, "")]
    if not rs: return
    em = [r["elo_mean"] for r in rs if r.get("elo_mean") != ""]
    print(f"{label:38s} n={len(rs):5d} turns_med={stt.median(r['turns'] for r in rs):5.1f} "
          f"cmds/turn={stt.median(r['commands']/max(r['turns'],1) for r in rs):5.1f} "
          f"resign%={100*sum(r['resigned'] for r in rs)/len(rs):4.0f} elo_mean_med={stt.median(em) if em else float('nan'):6.0f}")
two = [r for r in rows if r.get("players") == 2 and r["tier"] not in ("forfeit",)]
print("\nCUE: tournament vs not (1v1, past turn 3)")
desc([r for r in two if r["tournament"]], "tournament"); desc([r for r in two if not r["tournament"]], "no tournament")
desc([r for r in two if not r["tournament"] and r["tier"] != "high-volume account"], "no tournament, without that account")
print("\nCUE: tournament size (games in dataset)")
for lo, hi in [(1, 3), (4, 15), (16, 63), (64, 10**9)]:
    desc([r for r in two if r["tournament"] and lo <= r["tourn_games"] <= hi], f"tournament with {lo}-{hi if hi<10**9 else '+'} games")
print("\nCUE: round within knockout tournaments (16+ players)")
for rd in [1, 2, 3, 4, 5]:
    sel = [r for r in two if r["tournament"] and r["tourn_knockout"] and r["tourn_players"] >= 16 and (r["round"] == rd if rd < 5 else (r["round"] or 0) >= 5)]
    desc(sel, f"round {rd}{'+' if rd==5 else ''}")
print("\nTIER profiles")
for t in ["elite", "strong", "middle", "low", "unknown skill", "high-volume account", "forfeit", "other format"]:
    desc([r for r in rows if r["tier"] == t], t)
print("\nknockout tournaments", sum(1 for s in tstats.values() if s["knockout"]), "of", len(tstats))
print("heaviest accounts:", [(a[:8], c) for a, c in acct_games.most_common(8)])
