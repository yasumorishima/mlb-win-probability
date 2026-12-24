"""How many cases make "the same situation in the past" steady? Each season 2021-2026 is predicted from the others with
the counting rule of site/like.js, for several minimum numbers of cases. Read-only; prints one line per minimum.

    python -m site_build.like_min <dir with pa_2021.parquet ... pa_2026.parquet (release states-v1)>

2026-12-24 (cloud): log loss 40 .47960, 100 .47917, 200 .47905, 400 .47899, 800 .47900 -> 400."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SEASONS, FEW = range(2021, 2027), 40


def main(src: Path) -> None:
    cols = ["season", "scheduled_innings", "inning", "half", "outs", "on_1b", "on_2b", "on_3b", "home_score", "away_score", "home_won"]
    d = pd.concat([pd.read_parquet(src / f"pa_{y}.parquet", columns=cols) for y in SEASONS])
    d = d[(d.scheduled_innings == 9) & d.home_won.notna() & (d.outs < 3)]
    y, i, h, o = d.season.values - 2021, d.inning.clip(upper=10).values, (d.half == "bottom").astype(int).values, d.outs.values
    r = (d.on_1b.notna() * 1 + d.on_2b.notna() * 2 + d.on_3b.notna() * 4).values
    x, w = (d.home_score - d.away_score + 30).clip(0, 60).astype(int).values, d.home_won.astype(int).values
    t = np.zeros((len(SEASONS), 12, 2, 3, 8, 61, 2))
    np.add.at(t[..., 0], (y, i, h, o, r, x), 1)
    np.add.at(t[..., 1], (y, i, h, o, r, x), w)
    end = (h == 1) & (i > 8)                                     # the bottom of the ninth and later end differently from the eighth
    lo, hi = np.where((i == 1) | (end & (i == 9)), i, i - 1), np.where(i == 10, i, i + 1)
    for least in (40, 100, 200, 400, 800):
        ll = n = 0
        for k in range(len(SEASONS)):
            m, c = y == k, t.sum(0) - t[k]
            at = lambda q: c[q[m], h[m], o[m], r[m], x[m]]
            a = at(i)
            b = a + at(lo) * (lo[m] != i[m])[:, None] + at(hi) * (hi[m] != i[m])[:, None]
            u = np.where((a[:, 0] >= least)[:, None], a, b)
            s = u[:, 0] >= FEW
            p = np.clip(u[s, 1] / u[s, 0], .002, .998)
            ll -= (w[m][s] * np.log(p) + (1 - w[m][s]) * np.log(1 - p)).sum()
            n += s.sum()
        print(f"at least {least}: log loss {ll / n:.5f}, shown for {n / len(d):.1%}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
