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
