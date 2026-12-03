"""
Gate: the bench's bullpen mixture under the PENX rules (pen_usage.py / bench_live.pen_usage_for: PENT rules
plus the 7-day inactive cut, from published/bullpen_usage_<season>.json) equals size_pen_x5.py
(--window 60 --lead5 --kappa 0.25 --tau 1 --inactive-days 7) on sampled team-days: the active set, the
available relievers before the game (not tired, active) and the mixture / pool weights.

  python research/player_layer/check_usage_penx.py --states S --season 2026 --n 300 [--mutate-days 6]

--mutate-days D computes the bench side with a D-day cut (a planted defect: the gate must fail).
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))
import pa_rates as R  # noqa: E402
import pen_usage as PU  # noqa: E402
import size_pen_x5 as X  # noqa: E402
import bench_live as BL  # noqa: E402
from size_game import game_context  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--states", type=Path, required=True)
    ap.add_argument("--season", type=int, default=2026)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--mutate-days", type=int)
    a = ap.parse_args()
    X.WINDOW_DAYS, X.LEAD5, X.KAPPA, X.TAU, X.INACTIVE = (PU.BENCH_WINDOW_DAYS, True, PU.BENCH_KAPPA,
                                                          PU.BENCH_TAU, PU.BENCH_INACTIVE_DAYS)
    days = a.mutate_days or PU.BENCH_INACTIVE_DAYS
    pa = game_context(R.lineup_slots(R.load_pa(a.states, [a.season])))
    tab = X.usage_tables(pa)
    act_x = X.active_table(pa, X.INACTIVE)
    keys = sorted(k for k in tab if k in act_x)     # game days (usage_tables also lists days without a game)
    rng = np.random.default_rng(20261203)
    pick = [keys[i] for i in rng.choice(len(keys), size=min(a.n, len(keys)), replace=False)]
    bad_a = bad_av = bad_w = n_rel = n_cut = 0
    for team, dt in pick:
        day = pd.Timestamp(dt).date()
        want_act = act_x.get((team, dt), set())
        got_act = PU.active(int(team), day, days)
        if want_act != got_act:
            bad_a += 1
        u = tab[(team, dt)]
        tired = PU.tired(int(team), day)
        av_x = {p for p in u if p not in tired} & want_act          # size_pen_x5 before any pitcher is used
        gd = {"datetime": {"officialDate": day.isoformat()}, "game": {"type": "R"}}
        if days != PU.BENCH_INACTIVE_DAYS:
            PU.BENCH_INACTIVE_DAYS = days
        got = BL.pen_usage_for(gd, int(team), None)
        PU.BENCH_INACTIVE_DAYS = X.INACTIVE
        if set(got) != av_x:
            bad_av += 1
            continue
        n_rel += len(u)
        n_cut += len({p for p in u if p not in tired} - want_act)
        if not av_x:
            continue
        Wx, tx = X.mixture_weights(u, av_x, "B")
        Wp, tp = PU.weights(got, list(got), "B", states=PU.BENCH_STATES, tau=PU.BENCH_TAU)
        k7 = 7 - X.FIRST
        for (ii, ls), w in Wp.items():
            wx = Wx[(ii + k7, ls)] if ii < 3 else Wx[(10 - X.FIRST, ls)]
            if set(w) != set(wx) or any(abs(w[p] - wx[p]) > 1e-12 for p in w):
                bad_w += 1
        if abs(PU.pool_weight(tp, PU.BENCH_KAPPA) - X.KAPPA / (X.KAPPA + tx[k7])) > 1e-12:
            bad_w += 1
    print(f"team-days {len(pick)}, relievers {n_rel}, cut by the {days}-day rule {n_cut}, "
          f"active mismatches {bad_a}, available mismatches {bad_av}, weight mismatches {bad_w}")
    sys.exit(1 if bad_a or bad_av or bad_w else 0)


if __name__ == "__main__":
    main()
