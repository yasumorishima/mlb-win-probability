"""The look-back's conclusions (site/logic.js, run in Node): the scenes that decided a game, the winner's lowest
point and the runs of a play, recomputed here from the same per-game JSON. Needs node."""
import gzip
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="needs node")


def small(wp, hs, as_, scores=None):
    """A game with one plate appearance per swing; the visitors bat first, three batters per half."""
    n = len(wp) - 1
    scores = scores or [(0, 0)] * (n - 1) + [(hs, as_)]
    return {"meta": {"hs": hs, "as": as_}, "wp": wp,
            "tl": [{"i": k // 6 + 1, "h": "tb"[k // 3 % 2], "hs": scores[k][0], "as": scores[k][1]} for k in range(n)]}


@pytest.fixture(scope="module")
def games():
    import game_fixture as F
    from site_build.game_data import game_data
    return {
        "fixture": game_data(F.game_feed()),
        # home comes back from 10%; the last play is the largest swing
        "comeback": small([.5, .4, .1, .3, .35, .3, 1.0], 3, 2, [(0, 0), (0, 2), (1, 2), (1, 2), (1, 2), (3, 2)]),
        "away": small([.5, .45, .2, .3, .1, 0.0], 1, 4),
        "tie": small([.5, .6, .4, .5], 2, 2),
        # two equal swings: the earlier one is kept
        "equal": small([.5, .75, .5, .5, .5, 1.0], 1, 0),
    }


@pytest.fixture(scope="module")
def got(games, tmp_path_factory):
    f = tmp_path_factory.mktemp("front") / "g.json"
    f.write_text(json.dumps(games))
    r = subprocess.run(["node", str(ROOT / "tests/site_front_check.js"), str(f)], capture_output=True, text=True, check=True)
    return json.loads(r.stdout)


def test_scenes_are_the_largest_swings_in_order(games, got):
    for name, g in games.items():
        sw = [(abs(g["wp"][k + 1] - g["wp"][k]), -k) for k in range(len(g["tl"]))]
        want = sorted(-k for s, k in sorted(sw, reverse=True)[:3] if s > 0)
        assert [s["k"] for s in got[name]["scenes"]] == want, name
        for s in got[name]["scenes"]:                      # always told from the side that gained
            a, b = g["wp"][s["k"]], g["wp"][s["k"] + 1]
            assert s["side"] == ("home" if b > a else "away") and s["to"] > s["from"]
            assert abs(s["from"] - (a if s["side"] == "home" else 1 - a)) < 1e-9


def test_story(got):
    c = got["comeback"]["story"]
    assert (c["winner"], c["low"]["k"], round(c["low"]["p"], 6), c["top"]["k"]) == ("home", 2, .1, 5)
    a = got["away"]["story"]
    assert (a["winner"], a["low"]["k"], round(a["low"]["p"], 6), a["top"]["side"]) == ("away", 0, .5, "away")
    assert got["tie"]["story"]["winner"] is None and got["tie"]["story"]["low"] is None
    assert got["equal"]["story"]["top"]["k"] == 4 and [s["k"] for s in got["equal"]["scenes"]] == [0, 1, 4]


def test_runs_and_innings(games, got):
    assert got["comeback"]["runs"] == [{"home": 0, "away": 0}, {"home": 0, "away": 2}, {"home": 1, "away": 0},
                                       {"home": 0, "away": 0}, {"home": 0, "away": 0}, {"home": 2, "away": 0}]
    g = games["fixture"]
    assert sum(r["home"] for r in got["fixture"]["runs"]) == g["tl"][-1]["hs"]
    assert [(h["i"], h["h"]) for h in got["fixture"]["halves"]] == list(dict.fromkeys((t["i"], t["h"]) for t in g["tl"]))


def test_a_running_game_is_never_0_or_100_percent(got):
    assert got["pct"] == [1, 1, 99, 100, 0, 29]


def test_best_option_is_the_side_s_own(got):
    assert got["best"] == ["b", "c", None, None]            # doing nothing is best -> no option named


def test_pitcher_after_a_change(got):
    assert got["pitcher"] == [{"now": "A B", "was": None}, {"now": "Jose Corniell", "was": "Luis Curvelo"}, {"now": "E F", "was": "A B"}]


def test_plays_worth_watching(games, got):
    for name, g in games.items():
        want = [k for k in range(len(g["tl"])) if abs(g["wp"][k + 1] - g["wp"][k]) >= .1 or k in {s["k"] for s in got[name]["scenes"]}
                or any(got[name]["runs"][k].values())]
        assert got[name]["moments"] == want, name


def test_plays_of_the_3d_view():
    r = subprocess.run(["node", str(ROOT / "tests/site_feed_check.js")], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


def test_ballparks():
    r = subprocess.run(["node", str(ROOT / "tests/site_park_check.js")], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


def test_scenes_of_the_first_page(tmp_path):
    from site_build import scenes
    rows = json.loads((ROOT / "site_build/scenes.json").read_text(encoding="utf-8"))
    assert len({(r["pk"], r["k"]) for r in rows}) == len(rows) == 12
    for r in rows:
        assert (ROOT / f"site/shots/{r['pk']}-{r['k']}.jpg").stat().st_size > 10_000
    g = small([.5, .4, .1, .3, .35, .3, 1.0], 3, 2)
    for k, t in enumerate(g["tl"]):
        t["ab"] = k + 1
    g["meta"].update(date="2025-01-01", away={"id": 1}, home={"id": 2})
    (tmp_path / "games/2025").mkdir(parents=True)
    f, src = tmp_path / "games/2025/7.json.gz", tmp_path / "s.json"
    f.write_bytes(gzip.compress(json.dumps(g).encode()))
    one = dict(pk=7, k=1, ja="a", en="b", ja2="c", en2="d")
    src.write_text(json.dumps([one, {**one, "k": 5, "top": True}]))
    a, b = scenes.build(tmp_path, src)
    assert (a["side"], round(a["from"], 6), round(a["to"], 6), a["end"], a["ab"]) == ("away", .6, .9, False, 2)
    assert (b["side"], b["from"], b["to"], b["end"], b["season"]) == ("home", .3, 1.0, True, 2025)
    src.write_text(json.dumps([{**one, "top": True}]))     # another play moved more: the title would be false
    with pytest.raises(SystemExit):
        scenes.build(tmp_path, src)


def test_texts_exist_in_both_languages():
    code = "const m={};new Function('m',require('fs').readFileSync('site/text.js','utf8')+';Object.assign(m,{TXT,TEAM_JA})')(m);" \
           "console.log(JSON.stringify([Object.keys(m.TXT.JA).sort(),Object.keys(m.TXT.EN).sort(),Object.keys(m.TEAM_JA).length]))"
    ja, en, teams = json.loads(subprocess.run(["node", "-e", code], cwd=ROOT, capture_output=True, text=True, check=True).stdout)
    assert ja == en and teams == 30
    used = set(re.findall(r"\bx\.([a-z_0-9]+)", (ROOT / "site/app.js").read_text()))
    assert used - set(ja) - {"x", "y"} == set()
    assert set(ja) - used - set(re.findall(r"X\(\)\.([a-z_0-9]+)", (ROOT / "site/app.js").read_text())) - {"nav_home", "nav_review", "nav_calc"} == set()
