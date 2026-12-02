"""Static site data (site_build/): the per-game JSON and the WP-calculator grid
must hold the same numbers as the functions the Streamlit look-back and the
calculator called (offline, synthetic finished game)."""

import gzip
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
import analysis as A  # noqa: E402
import bench_live as BL  # noqa: E402
import bench_replay as R  # noqa: E402
import bench_review as BR  # noqa: E402
import game_fixture as F  # noqa: E402
from site_build import calc_grid as CG  # noqa: E402
from site_build.game_data import game_data  # noqa: E402

FEED = F.game_feed()
PK = FEED.get("gamePk") or FEED["gameData"]["game"]["pk"]


@pytest.fixture(scope="module")
def data():
    d = game_data(FEED)
    json.dumps(d)                                        # serialisable
    return d


@pytest.fixture(scope="module")
def streamlit_side(monkeypatch_module):
    monkeypatch_module.setattr(BR, "_feed", lambda pk: FEED)
    tl = R.timeline(FEED)
    return {"tl": tl, "series": BR._series(PK, FEED, tl), "review": BR._review.__wrapped__(PK),
            "missed": BR._missed_run.__wrapped__(PK)["rows"]}


@pytest.fixture(scope="module")
def monkeypatch_module():
    mp = pytest.MonkeyPatch()
    yield mp
    mp.undo()


def test_series_and_timeline(data, streamlit_side):
    tl, ser = streamlit_side["tl"], streamlit_side["series"]
    assert len(data["tl"]) == len(tl) and len(data["wp"]) == len(ser)
    assert max(abs(a - b["wp"]) for a, b in zip(data["wp"], ser)) < 1e-5
    for a, t in zip(data["tl"], tl):
        assert (a["i"], a["h"], a["o"], a["r"], a["b"], a["x"]) == (t["inning"], t["top_bottom"][0], t["outs"],
                                                                      list(t["runners"]), t["batter"], t["description"])
        assert a["ndec"] == sorted({d["type"] for d in t["decisions"] if d["type"] != "defense"})


def test_every_moment_holds_the_same_options(data, streamlit_side):
    n = 0
    for t, m in zip(streamlit_side["tl"], data["m"]):
        got = R.moment_at(FEED, t["k"])
        if got is None:
            assert m is None or m["opt"] is None
            continue
        ref = BL.bench_options(FEED, got=got)
        for side, key in (("offense", "off"), ("defense", "def")):
            a, b = m["opt"][key], ref[side]
            assert [x["o"] for x in a] == [x["option"] for x in b]
            assert max([abs(x["d"] - y["delta_wp_offense"]) for x, y in zip(a, b)] + [0]) < 1e-5
            assert max([abs(x["w"] - y["wp_offense"]) for x, y in zip(a, b)] + [0]) < 1e-5
        mu = BL.matchups(FEED, got=got)
        assert [r["n"] for r in m["mu"]["rows"]] == [r["name"] for r in mu["rows"]]
        assert max(abs(r[k] - s[k]) for r, s in zip(m["mu"]["rows"], mu["rows"]) for k in ("p_k", "p_hr", "p_out")) < 1e-4
        n += 1
    assert n > 10


def test_review_rows_equal_the_streamlit_summary(data, streamlit_side):
    ref = streamlit_side["review"]
    assert ref, "the fixture game must have calls"
    assert len(data["rev"]) == len(ref)
    for a, b in zip(data["rev"], ref):
        assert (a["k"], a["s"], a["t"], a["x"], a["e"]) == (b["k"], b["side"], b["type"], b["text"], b["event"])
        assert (a["sw"] is None) == (b["swing"] is None) and (a["sw"] is None or abs(a["sw"] - b["swing"]) < 1e-3)
        ra, rb = a["r"], b["rating"]
        assert (ra is None) == (rb is None)
        if rb:
            assert abs(ra["g"] - rb["gain"]) < 1e-3 and (ra["rank"], ra["n"], ra["agree"]) == (rb["rank"], rb["n"], rb["agree"])
            assert (ra["mej"], ra.get("bj")) == (rb["me_ja"], rb["best_ja"])
        ua, ub = a["u"], b["usage"]
        assert (ua is None) == (ub is None)
        if ub:
            assert (ua["p"], ua["rank"], ua["n"]) == (ub["player"], ub["rank"], ub["n"])


def test_card_decisions_equal_the_summary(data):
    """The card's rating of a call (tl[k].dec) is the summary's rating of that call."""
    by_k = {}
    for r in data["rev"]:
        by_k.setdefault(r["k"], []).append(r)
    for k, t in enumerate(data["tl"]):
        rows = by_k.get(k, [])
        assert [d["t"] for d in t["dec"]] == [r["t"] for r in rows]
        for d, r in zip(t["dec"], rows):
            assert d["r"] == r["r"] and d["u"] == r["u"]


def test_missed_equal_the_streamlit_search(data, streamlit_side):
    ref = streamlit_side["missed"]
    assert [(m["k"], m["s"], m["j"]) for m in data["miss"]] == [(r["k"], r["side"], r["label_ja"]) for r in ref]
    assert max([abs(m["g"] - r["gain"]) for m, r in zip(data["miss"], ref)] + [0]) < 1e-3


def test_calc_grid_rows_equal_full_analysis(tmp_path):
    name, strings = CG.build_file((9, True, 9, str(tmp_path)))
    g = json.loads(gzip.decompress((tmp_path / name).read_bytes()))
    S = g["s"]
    for half, outs, rc, diff, b, s in [(1, 2, 7, 0, 3, 2), (0, 0, 0, -10, 0, 0), (1, 1, 3, -1, 1, 2), (0, 2, 5, 10, 2, 1)]:
        row = g["rows"][CG.row_index(half, outs, rc, diff, b, s)]
        ref = A.full_analysis(9, ("top", "bottom")[half], outs, CG.RUNNERS[rc], diff, 9, b, s, extra_runner=True)
        assert row[:6] == [ref["win_probability"], ref["batting_team_wp"], ref["leverage_index"],
                           ref["run_expectancy"], ref["p_score"], int(ref["game_over"])]
        assert [S[t[0]] for t in row[6]] == [t["tactic"] for t in ref["tactics"]]
        assert [t[3:7] for t in row[6]] == [[t["wp_if"], t["delta"], t["breakeven"], t["n"]] for t in ref["tactics"]]
        assert [[S[w[0]]] + w[1:] for w in row[7]] == [[w["outcome"], w["home_wp"], w["batting_wp"], w["delta"]]
                                                       for w in ref["what_if"]]


def test_call_after_an_earlier_substitution_is_rated_on_its_own_moment():
    """A pinch hitter sent up after a pitching change in the same plate appearance:
    the card rates it on the moment after the change, like the summary (upto rule)."""
    import copy
    feed = copy.deepcopy(FEED)
    k = next(t["k"] for t in R.timeline(feed) if any(d["type"] == "pitch_change" for d in t["decisions"]))
    m, _, _ = R.moment_at(feed, k)
    p = [q for q in feed["liveData"]["plays"]["allPlays"] if q["about"]["isComplete"]][k]
    p["playEvents"].append({"details": {"eventType": "offensive_substitution", "description": "Pinch-hitter X"},
                            "player": {"id": F.HOME_BENCH[1]}, "battingOrder": f"{m.slot + 1}01",
                            "position": {"abbreviation": "PH"}})
    d = game_data(feed)
    dec = d["tl"][k]["dec"]
    ph = next(x for x in dec if x["t"] == "pinch")
    assert ph["after"] is True and ph["r"] is not None
    rev = next(r for r in d["rev"] if r["k"] == k and r["t"] == "pinch")
    assert ph["r"] == rev["r"]
    t = R.timeline(feed)[k]
    dd = next(x for x in t["decisions"] if x["type"] == "pinch")
    ref = R.rate(dd, R.call_options(feed, t, dd, {}))
    assert abs(ph["r"]["g"] - ref["gain"]) < 1e-3
