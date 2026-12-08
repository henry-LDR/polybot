import json, os, sys, collections, math, statistics as stt
S = sys.argv[1]
games = [json.loads(l) for l in open(os.path.join(S, "out/games.jsonl"), encoding="utf-8")]
ok = [g for g in games if "error" not in g]
def order_key(gid):  # server ids are time-ordered in their last group
    return gid.split("-")[-1]
# --- Bradley-Terry ratings from decisive 1v1 games that went past turn 3
pairs = []
for g in ok:
    ps = g["players"]
    if len(ps) != 2 or g["status"] != 4 or len(g["winners"]) != 1 or g["turn"] < 3: continue
    if not ps[0]["acct"] or not ps[1]["acct"] or ps[0]["acct"] == ps[1]["acct"]: continue
    w = g["winners"][0]
    win = [p for p in ps if p["id"] == w]; lose = [p for p in ps if p["id"] != w]
    if len(win) != 1: continue
    pairs.append((win[0]["acct"], lose[0]["acct"]))
players = sorted({a for p in pairs for a in p})
W = collections.Counter(a for a, _ in pairs); N = collections.Counter()
for a, b in pairs: N[(a, b)] += 1; N[(b, a)] += 1
opp = collections.defaultdict(list)
for (a, b), n in N.items(): opp[a].append((b, n))
r = {a: 1.0 for a in players}
PRIOR = 2.0  # virtual games against a reference player of strength 1, half won
for it in range(300):
    new = {}
    for a in players:
        denom = sum(n / (r[a] + r[b]) for b, n in opp[a]) + PRIOR / (r[a] + 1.0)
        new[a] = (W[a] + PRIOR / 2) / denom
    r = new
elo = {a: 1500 + 400 * math.log10(v) for a, v in r.items()}
ngames = collections.Counter(a for p in pairs for a in p)
json.dump({"elo": elo, "n": ngames}, open(os.path.join(S, "out/ratings.json"), "w"))
print("rated games", len(pairs), "rated players", len(players))
vals = sorted(elo[a] for a in players if ngames[a] >= 5)
q = lambda f: vals[int(f * (len(vals) - 1))]
print("Elo among players with >=5 games: n", len(vals), "p10 %.0f p50 %.0f p80 %.0f p95 %.0f p99 %.0f" % (q(.1), q(.5), q(.8), q(.95), q(.99)))
