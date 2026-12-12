"""The self-play store hands back exactly the positions of the games that ended, with their own move rows."""
import numpy as np

from polybot.selfplay import Store, join, subset


def part(games, first_row):
    """Positions of `games` with 1-3 move rows each, every row labelled by its position's game and index."""
    counts = np.array([1 + (g % 3) for g in games])
    offsets = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
    rows = np.concatenate([[[g, first_row + i, j] for j in range(c)] for i, (g, c) in enumerate(zip(games, counts))])
    return {"game": np.array(games, np.int64), "pos": first_row + np.arange(len(games)), "offsets": offsets,
            "rows": rows.astype(np.int32)}


def check_rows(p):
    for i in range(len(p["game"])):
        r = p["rows"][p["offsets"][i]:p["offsets"][i + 1]]
        assert len(r) == 1 + p["game"][i] % 3
        assert (r[:, 0] == p["game"][i]).all() and (r[:, 1] == p["pos"][i]).all()
        assert (r[:, 2] == np.arange(len(r))).all()


def test_subset_and_join_keep_each_positions_rows():
    a = part([3, 4, 5, 3, 7], 0)
    s = subset(a, np.array([1, 3, 4]))
    assert s["game"].tolist() == [4, 3, 7]
    check_rows(s)
    j = join([s, part([8, 9], 100)])
    assert j["game"].tolist() == [4, 3, 7, 8, 9]
    check_rows(j)


def test_store_takes_only_ended_games_and_keeps_the_rest():
    st = Store()
    st.add(part([1, 2, 3], 0))
    st.add(part([2, 3, 4], 10))
    st.add(part([5, 5], 20))
    got = st.take(np.array([2, 5]))
    assert got["game"].tolist() == [2, 2, 5, 5]
    assert got["pos"].tolist() == [1, 10, 20, 21]
    check_rows(got)
    assert len(st) == 4
    rest = st.take(np.array([1, 3, 4]))
    assert rest["pos"].tolist() == [0, 2, 11, 12]
    check_rows(rest)
    assert len(st) == 0 and st.take(np.array([1])) == {}


def test_lead_averages_only_fresh_machines_and_counts_every_machines_games(tmp_path):
    import json, os, time
    import torch
    from polybot.sp_lead import average, newest

    def w(x):
        return {"a": torch.full((2,), float(x)), "n": torch.tensor(7)}

    torch.save(w(1), tmp_path / "m1_u000004.pt")
    torch.save(w(3), tmp_path / "m1_u000008.pt")  # machine 1's newest
    torch.save(w(5), tmp_path / "m2_u000012.pt")
    torch.save(w(100), tmp_path / "m3_u000004.pt")  # machine 3 went quiet an hour ago
    old = time.time() - 3600
    os.utime(tmp_path / "m3_u000004.pt", (old, old))
    (tmp_path / "m2_u000016.pt.tmp").write_bytes(b"half written")
    for k, games in ((1, 1000), (2, 1500), (3, 700)):
        (tmp_path / f"m{k}.json").write_text(json.dumps({"games": games, "update": 1, "time": time.time()}))
    weights, reports = newest(str(tmp_path), stale_min=30)
    assert sorted(float(x["a"][0]) for x in weights) == [3.0, 5.0]
    assert sum(r["games"] for r in reports.values()) == 3200
    avg = average(w(0), weights)
    assert avg["a"].tolist() == [4.0, 4.0] and int(avg["n"]) == 7


def test_store_hands_back_what_a_plain_list_would_over_many_updates():
    rng = np.random.default_rng(3)
    st, plain, live, nxt, pos = Store(), [], set(), 0, 0
    for _ in range(60):
        for _ in range(rng.integers(1, 4)):  # a batch of positions from some of the games being played
            while len(live) < 12:
                live.add(nxt); nxt += 1
            gs = sorted(rng.choice(sorted(live), size=rng.integers(1, 10)).tolist())
            p = part(gs, pos)
            pos += len(gs)
            st.add(p)
            plain.append(p)
        ended = np.array(sorted(rng.choice(sorted(live), size=rng.integers(0, 5), replace=False).tolist()), np.int64)
        live -= set(ended.tolist())
        got = st.take(ended)
        want = [subset(p, np.flatnonzero(np.isin(p["game"], ended))) for p in plain]
        want = join([w for w in want if len(w["game"])])
        plain = [subset(p, np.flatnonzero(~np.isin(p["game"], ended))) for p in plain]
        if not len(ended) or not len(want):
            assert got == {} or len(got["game"]) == 0
            continue
        assert got["pos"].tolist() == want["pos"].tolist()
        check_rows(got)
        assert len(st) == sum(len(p["game"]) for p in plain)
