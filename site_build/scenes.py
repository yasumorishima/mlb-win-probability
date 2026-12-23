"""data/scenes.json: the plays on the first page of the site. The titles are written by hand in site_build/scenes.json;
teams, score, date and win probabilities come from the built games, so they always equal the game page."""

from __future__ import annotations

import gzip
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path


def game(out: Path, pk: int) -> tuple[int, dict]:
    hit = list(Path(out, "games").glob(f"*/{pk}.json.gz"))
    if len(hit) != 1:
        raise SystemExit(f"scene of game {pk}: {len(hit)} built games")
    return int(hit[0].parent.name), json.loads(gzip.decompress(hit[0].read_bytes()))


def swing(g: dict, k: int) -> float:
    return abs(g["wp"][k + 1] - g["wp"][k])


def largest(f: Path) -> tuple[float, str]:
    g = json.loads(gzip.decompress(f.read_bytes()))
    return max(swing(g, k) for k in range(len(g["tl"]))), f.name


def build(out: Path, src: Path = Path(__file__).with_name("scenes.json")) -> list[dict]:
    rows = []
    for s in json.loads(src.read_text(encoding="utf-8")):
        season, g = game(out, s["pk"])
        k, m, t = s["k"], g["meta"], g["tl"][s["k"]]
        a, b = g["wp"][k], g["wp"][k + 1]
        side = "home" if b > a else "away"
        if s.get("top"):                                   # "the biggest swing" is a claim about every game: check it
            with ProcessPoolExecutor(4) as ex:
                big, pk = max(ex.map(largest, Path(out, "games").glob("*/*.json.gz"), chunksize=200))
            if big > swing(g, k):
                raise SystemExit(f"game {pk} has a larger swing than scene {s['pk']}/{k}")
        rows.append({**{q: s[q] for q in ("pk", "k", "ja", "en", "ja2", "en2")}, "season": season, "ab": t["ab"], "side": side,
                     "from": a if side == "home" else 1 - a, "to": b if side == "home" else 1 - b, "end": k + 1 == len(g["tl"]),
                     "date": m["date"], "away": m["away"], "home": m["home"]})
    Path(out, "scenes.json").write_text(json.dumps(rows, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    return rows
