"""
Everything the look-back screen shows for one finished game, computed ahead
of time for the static site (GitHub Pages). The same functions the Streamlit
look-back called (bench_replay / bench_live / pen_wp / analysis) produce the
numbers; this file only collects them into one compact JSON per game.

  from site_build.game_data import game_data
  d = game_data(feed)          # dict, json-serialisable

Keys (short on purpose, the site loads one file per game):
  meta   pk, date, type, home/away (name, id, abbr), final score, sched, xr,
         records (player records through), note (pre-written game note or None)
  tl     per plate appearance: inning, half, outs, runners, batter, desc,
         event, hs/as (score after), ab (atBatIndex), dec (the bench's calls)
  wp     home WP before each plate appearance + the end of the game
         (PENX_RECAL where it exists, else the team layer) = the look-back series
  pen    1 when wp[k] came from PENX_RECAL (the card shows its note), else 0
  li     leverage index before each plate appearance
  m      per plate appearance: bench options, matchups, late-inning plan, or None
  rev    the game summary rows (bench_replay.game_review)
  miss   the "model would have moved" rows (bench_replay.missed_chances)
"""

from __future__ import annotations

import bench_live as BL
import bench_replay as R
import bench_viz
import pen_wp
from analysis import leverage_index

ND = 5          # decimals kept for probabilities / WP


def _r(x, nd=ND):
    return None if x is None else round(float(x), nd)


def _opt(o: dict) -> dict:
    out = {"k": o["kind"], "o": o["option"], "lj": o.get("label_ja", ""), "le": o.get("label_en", o["option"]),
           "s": o.get("side"), "d": _r(o["delta_wp_offense"]), "w": _r(o["wp_offense"]),
           "rm": _r(o.get("runs_mean"), 3), "ps": _r(o.get("p_score"), 4)}
    if o["kind"] == "steal":
        out.update(go=bool(o["go"]), psu=_r(o["p_success"], 4), be=_r(o["breakeven"], 4))
    return out


def _opts(opts: dict | None) -> dict | None:
    if not opts:
        return None
    return {"bat": opts.get("batter"), "pit": opts.get("pitcher"), "rec": opts.get("records_through"),
            "off": [_opt(o) for o in opts["offense"]], "def": [_opt(o) for o in opts["defense"]],
            "plan": [{"i": p["inning"], "rows": [[n, _r(x, 3)] for n, x in p["rows"]], "other": _r(p["other"], 3)}
                     for p in (opts.get("pen_plan") or [])] or None}


def _mu(mu: dict | None) -> dict | None:
    if not mu:
        return None
    keys = ("p_k", "p_bb", "p_1b", "p_2b", "p_3b", "p_hr", "p_out", "p_on_base", "p_xbh")
    return {"pit": mu["pitcher"], "rows": [{"o": r["order"], "n": r["name"], **{k: _r(r[k], 4) for k in keys}}
                                          for r in mu["rows"]]}


def _short(o: dict, ja: bool) -> str:
    lab = o.get("label_ja" if ja else "label_en", "")
    for pre in ("継投 ", "代打 ", "代走 ", "new P ", "PH ", "PR "):
        if lab.startswith(pre):
            return lab[len(pre):]
    return lab


def _rating(r: dict | None) -> dict | None:
    if r is None:
        return None
    out = {"g": _r(r["gain"], 3), "rank": r["rank"], "n": r["n"], "agree": bool(r["agree"]), "call": r["call"],
           "mej": r["me"]["label_ja"], "mee": r["me"].get("label_en", "")}
    if r.get("p_success") is not None:
        out.update(psu=_r(r["p_success"], 4), be=_r(r["breakeven"], 4))
    if r.get("best"):
        out.update(bg=_r(r["best_gain"], 3), bj=r["best"]["label_ja"], be_=r["best"].get("label_en"))
    return out


def _usage(up: dict | None, player) -> dict | None:
    if not up:
        return None
    return {"p": up["player"], "same": up["player"] == player, "rank": up["rank"], "n": up["n"],
            "j": _short(up["option"], True), "e": _short(up["option"], False)}


def series(feed: dict, tl: list[dict]) -> tuple[list[dict], dict]:
    """The look-back series (bench_review._series): PENX_RECAL where available."""
    s = bench_viz.wp_series(feed)
    pk = feed.get("gamePk") or feed.get("gameData", {}).get("game", {}).get("pk")
    pw = pen_wp.game(pk, tl[0].get("game_date")) if tl and tl[0].get("game_type") == "R" else {}
    return pen_wp.apply_to_series(s, [t.get("at_bat_index") for t in tl], pw)[0], pw


def game_data(feed: dict, note: str | None = None) -> dict | None:
    tl = R.timeline(feed)
    if not tl:
        return None
    gd = feed.get("gameData", {})
    teams = gd.get("teams", {})
    pk = feed.get("gamePk") or gd.get("game", {}).get("pk")
    ser, pw = series(feed, tl)
    t0 = tl[0]
    last = tl[-1]
    meta = {"pk": pk, "date": t0.get("game_date"), "type": t0.get("game_type"),
            "home": {"name": teams.get("home", {}).get("name", t0.get("home_team")), "id": t0.get("home_id"),
                     "abbr": teams.get("home", {}).get("abbreviation")},
            "away": {"name": teams.get("away", {}).get("name", t0.get("away_team")), "id": t0.get("away_id"),
                     "abbr": teams.get("away", {}).get("abbreviation")},
            "hs": last["home_score"], "as": last["away_score"],
            "sched": t0.get("scheduled_innings", 9), "xr": bool(t0.get("extra_runner", True)), "note": note,
            "hteam": t0.get("home_team"), "ateam": t0.get("away_team"), "rec": None}
    out_tl, ms, li, pen = [], [], [], []
    for t in tl:
        k = t["k"]
        got = R.moment_at(feed, k)
        opts = BL.bench_options(feed, got=got) if got is not None else None
        mu = BL.matchups(feed, got=got) if got is not None else None
        if opts and meta["rec"] is None:
            meta["rec"] = opts.get("records_through")
        cache = {None: opts}
        decs = []
        for d in t["decisions"]:
            if d["type"] == "defense":
                continue
            u = R.upto_for(t, d)
            if u not in cache:
                g2 = R.moment_at(feed, k, upto_event=u)
                cache[u] = BL.bench_options(feed, got=g2) if g2 is not None else None
            o_d = cache[u]
            rt = R.rate(d, o_d) if o_d else None
            up = R.usage_pick(t, tl, d, o_d) if d["type"] == "pitch_change" else None
            decs.append({"t": d["type"], "x": d.get("text", ""), "r": _rating(rt), "after": u is not None and bool(o_d),
                         "u": _usage(up, d.get("player")), "rated": bool(o_d)})
        out_tl.append({"i": t["inning"], "h": t["top_bottom"][0], "o": t["outs"], "r": list(t["runners"]),
                       "b": t["batter"], "x": t["description"], "e": t["event"], "hs": t["home_score"],
                       "as": t["away_score"], "ab": t.get("at_bat_index"), "dec": decs,
                       "ndec": sorted({d["type"] for d in t["decisions"] if d["type"] != "defense"})})
        ms.append({"opt": _opts(opts), "mu": _mu(mu)} if (opts or mu) else None)
        try:
            li.append(_r(leverage_index(t["inning"], t["top_bottom"], t["outs"], t["runners"], t["score_diff"],
                                        t["scheduled_innings"], t["extra_runner"]), 3) if t["outs"] < 3 else 0.0)
        except Exception:
            li.append(0.0)
        ab = t.get("at_bat_index")
        pen.append(1 if (pw and ab is not None and ab in pw) else 0)
    rev = []
    for r in R.game_review(feed, ser):
        rev.append({"k": r["k"], "s": r["side"], "t": r["type"], "x": r["text"], "r": _rating(r["rating"]),
                    "sw": _r(r["swing"], 3), "e": r["event"], "u": _usage(r["usage"], r["player"])})
    miss = [{"k": m["k"], "s": m["side"], "g": _r(m["gain"], 3), "j": m["option"]["label_ja"],
             "en": m["option"].get("label_en", m["option"]["option"])} for m in R.missed_chances(feed)]
    return {"v": 1, "meta": meta, "tl": out_tl, "wp": [_r(p["wp"]) for p in ser], "pen": pen, "li": li, "m": ms,
            "rev": rev, "miss": miss}
