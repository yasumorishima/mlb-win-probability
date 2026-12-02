"""
The WP calculator for the static site: analysis.full_analysis for every input
the calculator offers (inning 1-20, half, outs, runners, score difference
-10..+10, balls 0-3, strikes 0-2, scheduled innings 9 / 7, automatic runner
on / off), written as one gzipped JSON per (scheduled innings, automatic
runner, inning). The page only looks values up; nothing is recomputed in the
browser.

  python -m site_build.calc_grid --out site_out/calc [--workers 4]

Row index inside a file (JS: site/calc.js uses the same formula):
  ((((half * 3 + outs) * 8 + runner_code) * 21 + diff + 10) * 4 + balls) * 3 + strikes
  half 0 = top, 1 = bottom; runner_code = r1 + 2*r2 + 4*r3.
Row: [home WP, batting WP, LI, run expectancy, P(score), game over (0/1),
      tactics [[name idx, team (0 home / 1 away), wp_now, wp_if, delta, breakeven, n, note EN idx, note JA idx]],
      what-if [[outcome idx, home WP, batting WP, delta]]]
Strings (tactic names, notes, outcome names) are in meta.json.
"""

from __future__ import annotations

import argparse
import gzip
import itertools
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import analysis as A

INNINGS = range(1, 21)
DIFFS = range(-10, 11)
RUNNERS = [(c & 1, (c >> 1) & 1, (c >> 2) & 1) for c in range(8)]


def row_index(half: int, outs: int, rc: int, diff: int, balls: int, strikes: int) -> int:
    return ((((half * 3 + outs) * 8 + rc) * 21 + diff + 10) * 4 + balls) * 3 + strikes


class Strings:
    def __init__(self):
        self.items: list[str] = []
        self.ix: dict[str, int] = {}

    def __call__(self, s: str) -> int:
        if s not in self.ix:
            self.ix[s] = len(self.items)
            self.items.append(s)
        return self.ix[s]


def _row(res: dict, S: Strings) -> list:
    tac = []
    for t in res["tactics"]:
        no_pay = (t["breakeven"] or 0) >= 1.0
        tac.append([S(t["tactic"]), 0 if t["team"] == "home" else 1, t["wp_now"], t["wp_if"], t["delta"],
                    t["breakeven"], t["n"], S(A.card_note(t["note"], False, no_pay)),
                    S(A.card_note(t["note"], True, no_pay))])
    wi = [[S(w["outcome"]), w["home_wp"], w["batting_wp"], w["delta"]] for w in res["what_if"]]
    return [res["win_probability"], res["batting_team_wp"], res["leverage_index"], res["run_expectancy"],
            res["p_score"], int(bool(res["game_over"])), tac, wi]


def build_file(args) -> tuple[str, list[str]]:
    sched, xr, inning, out = args
    S = Strings()
    rows = [None] * (2 * 3 * 8 * 21 * 4 * 3)
    for (h, half), outs, rc, diff, b, s in itertools.product(enumerate(("top", "bottom")), range(3), range(8),
                                                             DIFFS, range(4), range(3)):
        res = A.full_analysis(inning, half, outs, RUNNERS[rc], diff, sched, b, s, extra_runner=xr)
        rows[row_index(h, outs, rc, diff, b, s)] = _row(res, S)
    name = f"wp_{sched}_{int(xr)}_{inning}.json.gz"
    data = json.dumps({"s": S.items, "rows": rows}, ensure_ascii=False, separators=(",", ":")).encode()
    Path(out, name).write_bytes(gzip.compress(data, 9, mtime=0))
    return name, S.items


def meta() -> dict:
    tn = {k: {"en": v[0], "ja": v[1]} for k, v in A.TACTIC_NAMES.items()}
    return {"tactics": tn, "outcomes": {c: {"en": n, "ja": j} for c, n, j in A.OUTCOMES},
            "re24": {h: A.re24_table(h) for h in ("top", "bottom")},
            "scenarios": {k: {"en": v["name"], "ja": v["name_ja"],
                              "state": {"inning": v["state"].inning, "top_bottom": v["state"].top_bottom,
                                        "outs": v["state"].outs, "runners": list(v["state"].runners),
                                        "score_diff": v["state"].score_diff, "sched": v["state"].scheduled_innings}}
                          for k, v in A.SCENARIOS.items()},
            "engine": A.engine_info()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    jobs = [(sched, xr, inn, a.out) for sched in (9, 7) for xr in (True, False) for inn in INNINGS]
    with ProcessPoolExecutor(a.workers) as ex:
        for name, _ in ex.map(build_file, jobs):
            print(name, flush=True)
    Path(a.out, "meta.json").write_text(json.dumps(meta(), ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()
