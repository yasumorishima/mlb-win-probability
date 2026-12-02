"""
Build the per-game files of one season (or one part of it) for the static site.

  python -m site_build.build_season --season 2025 --out site_out [--part 0 --parts 8]

Games: regular season and postseason (gameType R, F, D, L, W) with a final
status, from the MLB Stats API schedule. Each game's feed is fetched once and
turned into site_out/games/<season>/<gamePk>.json.gz (site_build.game_data);
site_out/index/<season>_<part>.json lists what was built (and what failed, with
the reason). site_build.assemble merges the parts.
"""

from __future__ import annotations

import argparse
import gzip
import json
import time
import traceback
from pathlib import Path

import bench_live as BL
from live_feed import _BASE, _fetch
from site_build.game_data import game_data

FINAL = ("Final", "Game Over", "Completed Early")
NOTES = Path(__file__).resolve().parents[1] / "research/game_notes/published"


def schedule(season: int) -> list[dict]:
    d = _fetch(f"{_BASE}/v1/schedule?sportId=1&startDate={season}-02-15&endDate={season}-11-30&gameType=R,F,D,L,W")
    if d is None:
        raise SystemExit(f"schedule {season}: fetch failed")
    seen, out = set(), []
    for day in d.get("dates", []):
        for g in day.get("games", []):
            st = g.get("status", {}).get("detailedState", "")
            if not str(st).startswith(FINAL) or g["gamePk"] in seen:
                continue
            seen.add(g["gamePk"])
            t = g.get("teams", {})
            h, a = t.get("home", {}), t.get("away", {})
            out.append({"pk": g["gamePk"], "date": g.get("officialDate") or day.get("date"), "type": g.get("gameType"),
                        "hid": h.get("team", {}).get("id"), "aid": a.get("team", {}).get("id"),
                        "hs": h.get("score"), "as": a.get("score")})
    return sorted(out, key=lambda g: g["pk"])


def notes(season: int) -> dict:
    p = NOTES / f"notes_{season}.json"
    return json.loads(p.read_text()).get("notes", {}) if p.exists() else {}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--season", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--parts", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0, help="first N games of the part only (smoke runs)")
    a = ap.parse_args()
    games = schedule(a.season)[a.part::a.parts]
    if a.limit:
        games = games[:a.limit]
    nt = notes(a.season)
    gdir = Path(a.out, "games", str(a.season))
    gdir.mkdir(parents=True, exist_ok=True)
    Path(a.out, "index").mkdir(parents=True, exist_ok=True)
    built, failed = [], []
    t0 = time.time()
    for i, g in enumerate(games):
        feed = None
        for attempt in range(3):
            feed = BL.get_feed(g["pk"])
            if feed:
                break
            time.sleep(2 + 5 * attempt)
        if not feed:
            failed.append({**g, "why": "feed fetch failed"})
            continue
        try:
            d = game_data(feed, note=nt.get(str(g["pk"])))
        except Exception as e:                       # one bad feed must not stop the season
            failed.append({**g, "why": repr(e)[:300], "tb": traceback.format_exc()[-1500:]})
            continue
        if d is None:
            failed.append({**g, "why": "no plate appearances"})
            continue
        raw = json.dumps(d, ensure_ascii=False, separators=(",", ":")).encode()
        (gdir / f"{g['pk']}.json.gz").write_bytes(gzip.compress(raw, 9, mtime=0))
        m = d["meta"]
        built.append({**g, "h": m["home"]["abbr"], "a": m["away"]["abbr"], "hn": m["home"]["name"],
                      "an": m["away"]["name"], "hs": m["hs"], "as": m["as"]})
        if i % 25 == 0:
            print(f"{a.season} part {a.part}: {i + 1}/{len(games)} {time.time() - t0:.0f}s", flush=True)
    Path(a.out, "index", f"{a.season}_{a.part}.json").write_text(json.dumps({"built": built, "failed": failed}))
    print(f"{a.season} part {a.part}: built {len(built)}, failed {len(failed)}, {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
