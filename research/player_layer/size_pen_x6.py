"""
size_pen_x6.py: size_pen_x5.py (frozen in PREREG_PENX) plus --tired3. Never edit size_pen_x5.py.
With --tired3 a reliever who pitched on at least two of the three previous days is also unavailable
(the frozen rule: both of the previous two days); without it the predictions equal size_pen_x5.py (gate).

size_pen_x5.py: size_pen_x4.py plus --inactive-days. With --inactive-days X a reliever with no relief
appearance for the team in the X days before the game (same season, any inning) is unavailable, as in
proxy_recency.py arm X<X>; without it the predictions equal size_pen_x4.py / size_pen_x3.py (gate).

size_pen_x4.py: size_pen_x3.py (frozen in PREREG_PENT) plus --half-life. Never edit size_pen_x3.py.
With --half-life H each day's usage rows count exp(-age / H) (age = days before the game), inside the
same window; without it the predictions equal size_pen_x3.py (gate).

size_pen_x3.py: size_pen_x2.py (frozen in PREREG_PENR) plus --tau. Never edit size_pen_x2.py.

size_pen_x2.py: size_pen_x.py (frozen in PREREG_PENW) plus --lead5, --lead6, --kappa. Never edit size_pen_x.py.
File tag '_k' + int(KAPPA): '_k0' is KAPPA 0.25 in every file written so far (KAPPA 0 runs crashed before writing).

size_pen_x.py: size_pen.py (frozen in PREREG_PEN.md, md5 d2170512...) plus sizing options
(--load-seasons is in both; --first-inning, --tto, --tto-now-only, --pc-edges only here).
With no option it gives the same predictions as size_pen.py (gate: 40-game file of 2022).

Late-inning bullpen by usage instead of the pooled bullpen (sizing on
2022-2025; folds as in size_game.py; 2026 not read).

Baseline on the same rows: size_game2.py "starter" (starter-length model,
no handedness, no decay). Only the bullpen part of the later halves
changes; innings 1-6 keep the pooled bullpen.

  python research/player_layer/size_pen.py --states S --hf HF --ctx CTX --prev G2 --out O --season Y --variant A|B
  python research/player_layer/size_pen.py --states S --hf HF --ctx CTX --prev G2 --out O            # summary

Who pitches inning i (7, 8, 9; 10+ uses 7-9 together) for a team, from
data before the game only:
  usage   : each reliever's share of the team's relief plate appearances in
            that inning over the previous 30 days (same season);
  A       : weights = that share;
  B       : weights by the fielding team's lead at the start of the half
            (behind / tied / ahead by 1-3 / ahead by 4+): the share in that
            lead state plus TAU pseudo plate appearances of the inning share;
  available: not used earlier in this game (including the current
            pitcher: he is not assumed to continue), and not on both of the
            previous two days;
  pool    : the mixture is shrunk to the pooled bullpen with weight
            KAPPA / (KAPPA + usage PAs of the available relievers).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))
import game as G  # noqa: E402
import game_pen as GP  # noqa: E402
import layer as Ly  # noqa: E402
import pa_rates as R  # noqa: E402
from size_context import ABBR  # noqa: E402
from size_game import bullpen_counts, game_context, park_table  # noqa: E402
from size_game2 import bf_bucket, starter_table  # noqa: E402
from starter_pc import bucket as pc_bucket, pitch_counts, starter_table_by  # noqa: E402
from size_pa import defense_counts  # noqa: E402
from size_runs import game_boot  # noqa: E402
from wp_engine import STATES, Engine, _occ, _state, fit_tables  # noqa: E402

SEASONS = [2021, 2022, 2023, 2024, 2025]
SCORE = [2022, 2023, 2024, 2025]
C = R.PA_CLASSES
WINDOW_DAYS, TAU, KAPPA = 30, 20.0, 30.0
LATE = (7, 8, 9)
TTO = None         # (5, 7) class factors by the starter's time through the order (1, 2, 3, 4+) and relief (CLI --tto)
TTO_ADVANCE = True  # False: later halves keep the current group (CLI --tto-now-only)
BF_PER_HALF = 4.3  # batters per half-inning, to place a starter's later innings in the order
PLACEBO = False    # diagnostic: shuffle the usage rows among the team's own relievers (CLI --placebo)
PC_EDGES = None    # starter-length buckets by pitches thrown instead of batters faced (CLI --pc-edges)
FIRST = 7          # first inning whose relievers come from usage (CLI --first-inning; 7 = the sized / tested layer)
LEADS = ("behind", "tied", "close", "big")
NEW_PARKS = {2025: ("OAK", "TB"), 2026: ("OAK", "TB")}   # park factor = average (venue not in the 3-year window), as test_2026.py
S_EMPTY, S_RUNNER2 = G.S_EMPTY, G.S_RUNNER2


LEAD5 = False      # lead states split "behind" into behind by 3+ / behind by 1-2 (CLI --lead5)
LEAD6 = False      # --lead5 plus "ahead by 1-3" split into ahead by 1 / ahead by 2-3 (CLI --lead6)
INACTIVE = None    # days without a relief appearance after which a reliever is unavailable (CLI --inactive-days)
TIRED3 = False     # pitched on 2 of the previous 3 days -> unavailable (CLI --tired3)
HALF_LIFE = None   # recency weight exp(-age / HALF_LIFE) on each day's usage (CLI --half-life)


def n_lead() -> int:
    return 6 if LEAD6 else 5 if LEAD5 else 4


def lead_state(lead: int) -> int:
    if LEAD6:
        return 0 if lead <= -3 else 1 if lead < 0 else 2 if lead == 0 else 3 if lead == 1 else 4 if lead <= 3 else 5
    if LEAD5:
        return 0 if lead <= -3 else 1 if lead < 0 else 2 if lead == 0 else 3 if lead <= 3 else 4
    return 0 if lead < 0 else 1 if lead == 0 else 2 if lead <= 3 else 3


LEAD_OF_D = {sign: np.array([lead_state(int(sign * d)) for d in G.D]) for sign in (1, -1)}


def usage_tables(pa: pd.DataFrame) -> dict:
    """(team, date) -> {pitcher: array (3 innings, 4 lead states) of relief
    PAs over the previous WINDOW_DAYS days of the same season}."""
    r = pa[pa.is_relief & pa.inning.isin(range(FIRST, 10))].copy()
    first = pa.groupby(["game_pk", "half", "inning"], sort=False)[["home_score", "away_score"]].first()
    r = r.join(first.rename(columns={"home_score": "h0", "away_score": "a0"}), on=["game_pk", "half", "inning"])
    lead = np.where(r.half == "top", r.h0 - r.a0, r.a0 - r.h0)     # the fielding team's lead at the half's start
    r["ls"] = [lead_state(int(x)) for x in lead]
    r["ii"] = r.inning - FIRST
    daily = r.groupby(["fld_team", "season", "date", "pitcher", "ii", "ls"]).size().rename("n").reset_index()
    out = {}
    q = pa[["season", "date"]].drop_duplicates()
    for (t, s), dd in daily.groupby(["fld_team", "season"]):
        dd = dd.sort_values("date")
        dates = dd.date.to_numpy()
        for dt in sorted(q[q.season == s].date):
            lo = np.searchsorted(dates, np.datetime64(dt - pd.Timedelta(days=WINDOW_DAYS)), side="left")
            hi = np.searchsorted(dates, np.datetime64(dt), side="left")
            if hi <= lo:
                continue
            w = dd.iloc[lo:hi]
            u = {}
            wt = w.n.to_numpy(float)
            if HALF_LIFE is not None:
                wt = wt * np.exp(-((dt - w.date).dt.days.to_numpy()) / HALF_LIFE)
            for p, ii, ls, n in zip(w.pitcher, w.ii, w.ls, wt):
                u.setdefault(int(p), np.zeros((10 - FIRST, n_lead())))[ii, ls] += n
            out[(t, dt)] = u
    return out


def tired_table(pa: pd.DataFrame) -> dict:
    """(team, date) -> relievers who pitched on both of the previous two days."""
    app = pa[pa.is_relief].groupby(["fld_team", "date"]).pitcher.agg(lambda x: set(int(v) for v in x))
    app = app.to_dict()
    out = {}
    for (t, dt) in {(t, d) for t, d in zip(pa.fld_team, pa.date)} | {(t, d) for t, d in zip(pa.bat_team, pa.date)}:
        a1 = app.get((t, dt - pd.Timedelta(days=1)), set())
        a2 = app.get((t, dt - pd.Timedelta(days=2)), set())
        if TIRED3:
            a3 = app.get((t, dt - pd.Timedelta(days=3)), set())
            out[(t, dt)] = (a1 & a2) | (a1 & a3) | (a2 & a3)
        else:
            out[(t, dt)] = a1 & a2
    return out


def active_table(pa: pd.DataFrame, days: int) -> dict:
    """(team, date) -> relievers with a relief appearance for that team in [date - days, date)."""
    app = pa[pa.is_relief].groupby(["fld_team", "pitcher"]).date.apply(lambda d: np.sort(d.unique()))
    by_team = defaultdict(list)
    for (t, p), a in app.items():
        by_team[t].append((int(p), a))
    out = {}
    for t, d in {(t, d) for t, d in zip(pa.fld_team, pa.date)} | {(t, d) for t, d in zip(pa.bat_team, pa.date)}:
        lo, hi = np.datetime64(d - pd.Timedelta(days=days)), np.datetime64(d)
        act = set()
        for p, a in by_team.get(t, ()):
            k = np.searchsorted(a, hi, side="left")
            if k > 0 and a[k - 1] >= lo:
                act.add(p)
        out[(t, d)] = act
    return out


def shuffle_roles(u: dict, team, date) -> dict:
    """Placebo: the same usage rows handed to the team's relievers in a random order
    (seeded by team and date), so the total relief usage stays but who pitches which
    inning / score state is random. Availability is still applied to the real ids."""
    ids = sorted(u)
    seed = int(team) * 1_000_000 + pd.Timestamp(date).toordinal()
    perm = np.random.default_rng(seed).permutation(len(ids))
    return {ids[perm[j]]: u[ids[j]] for j in range(len(ids))}


def used_before(pa: pd.DataFrame) -> tuple[list, list]:
    """Per row: pitchers the fielding / batting team used in this game in
    earlier rows plus the current row's pitcher for the fielding team."""
    used_f, used_b = [], []
    cur_g, used = None, None
    for g, ft, bt, p in zip(pa.game_pk.to_numpy(), pa.fld_team.to_numpy(), pa.bat_team.to_numpy(), pa.pitcher.to_numpy()):
        if g != cur_g:
            cur_g, used = g, defaultdict(set)
        used[ft].add(int(p))
        used_f.append(frozenset(used[ft]))
        used_b.append(frozenset(used[bt]))
    return used_f, used_b


def mixture_weights(u: dict, avail: set, variant: str) -> tuple[dict, dict]:
    """{(inning index 0..9-FIRST, or 10-FIRST = extra innings, lead state): {pitcher: weight}}
    and, per inning index, the usage PAs of the available relievers (for the pool
    weight): innings 7-9 and extra innings use the 7-9 rows (as before), earlier
    innings the rows of innings FIRST-6."""
    W = {}
    ex, k7 = 10 - FIRST, 7 - FIRST
    tot_late = float(sum(u[p][k7:].sum() for p in avail))
    tot_mid = float(sum(u[p][:k7].sum() for p in avail))
    tot = {ii: (tot_late if ii >= k7 else tot_mid) for ii in range(ex + 1)}
    for ii in range(ex + 1):
        rows = {p: (u[p][k7:] if ii == ex else u[p][ii:ii + 1]) for p in avail}
        tot_i = sum(x.sum() for x in rows.values())
        for ls in range(n_lead()):
            w = {}
            for p, x in rows.items():
                v = x.sum() if variant == "A" else x[:, ls].sum() + TAU * x.sum() / max(tot_i, 1.0)
                if v > 0:
                    w[p] = v
            W[(ii, ls)] = w
    return W, tot


def run_season(a) -> None:
    t0 = time.time()
    seasons = a.load_seasons or SEASONS
    pa = R.lineup_slots(R.load_pa(a.states, seasons))
    bat = R.prior_class_counts(pa, "batter", C).set_index(["batter", "date"])
    pit = R.prior_class_counts(pa, "pitcher", C).set_index(["pitcher", "date"])
    bat = dict(zip(bat.index, bat[C].to_numpy(float)))
    pit = dict(zip(pit.index, pit[C].to_numpy(float)))
    dc = defense_counts(pa)
    dfn = {(t, s, d): v for t, s, d, v in zip(dc.fld_team, dc.season, dc.date, dc[R.BIP].to_numpy(float))}
    pa = game_context(pa)
    done = (pa.cls.ne("OTHER") & pa.pa_complete).astype(int)
    pa["bf_before"] = done.groupby([pa.game_pk, pa.pitcher]).cumsum() - done
    pen = bullpen_counts(pa)
    parks = park_table(a.hf)
    pitch = pd.concat([pd.read_parquet(a.states / f"pitch_{s}.parquet") for s in seasons], ignore_index=True)
    pa["sidx"] = [STATES.index(_state(o, _occ(x), _occ(y), _occ(z)))
                  for o, x, y, z in pa[["outs", "on_1b", "on_2b", "on_3b"]].itertuples(index=False)]
    pa["diff"] = pa.home_score - pa.away_score
    s = a.season
    usage = usage_tables(pa[pa.season == s])
    tired = tired_table(pa[pa.season == s])
    active = active_table(pa[pa.season == s], INACTIVE) if INACTIVE is not None else None
    if PC_EDGES is not None:
        pa = pitch_counts(pa, pitch)
    print("prepared", round(time.time() - t0), "s", flush=True)

    tr = pa[pa.season != s]
    eng = Engine(fit_tables(tr, pitch[pitch.game_pk.isin(tr.game_pk)]))
    ct = Ly.class_tables(eng, tr)
    t = tr[tr.cls.isin(C) & tr.pa_complete]
    L = t.cls.value_counts(normalize=True).reindex(C).to_numpy()
    qtab = starter_table(tr) if PC_EDGES is None else starter_table_by(tr, "pc_before", PC_EDGES)
    d = pa[pa.season == s].copy()
    if a.games:
        d = d[d.game_pk.isin(pd.unique(d.game_pk)[:a.games])].copy()
    if a.part:
        k, n = (int(x) for x in a.part.split("/"))
        ug = pd.unique(d.game_pk)
        d = d[d.game_pk.isin(ug[k::n])].copy()
    d["used_f"], d["used_b"] = used_before(d)
    if PC_EDGES is None:
        d["bf_b"] = [bf_bucket(x) for x in d.bf_before]
        d["ybf_b"] = [bf_bucket(x) for x in d.bat_pitcher_bf]
    else:
        d["bf_b"] = [pc_bucket(x, PC_EDGES) for x in d.pc_before]
        d["ybf_b"] = [pc_bucket(x, PC_EDGES) for x in d.bat_pitcher_pc]
    tg = lambda bf: min(int(bf) // 9, 3)
    d["tto_g"] = [tg(b) if c else 4 for b, c in zip(d.bf_before, d.cur_is_starter)] if TTO is not None else 0
    d["ytto_g"] = [tg(b) if c else 4 for b, c in zip(d.bat_pitcher_bf, d.bat_pitcher_is_starter)] if TTO is not None else 0
    d["abs_lineup"] = [tuple(np.roll(row, sl)) for row, sl in
                       zip(d[[f"next{k}" for k in range(9)]].to_numpy(), d.slot.to_numpy())]
    zero_bip = np.zeros(len(R.BIP)); zeros = np.zeros(len(C))

    def mult(ids, pcounts, fld, season, date, park):
        return Ly.multipliers(np.vstack([bat.get((b, date), zeros) for b in ids]), pcounts[None, :],
                              dfn.get((fld, season, date), zero_bip)[None, :], L, park=park)

    variants = list(a.variant)
    outs = {v: np.empty(len(d)) for v in variants}
    keys = ["game_pk", "inning", "half", "pitcher", "abs_lineup", "fld_lineup", "fld_next", "bat_pitcher",
            "cur_is_starter", "bat_pitcher_is_starter", "bf_b", "ybf_b", "used_f", "used_b"]
    if TTO is not None:
        keys += ["tto_g", "ytto_g"]
    seg = d.groupby(keys, sort=False).indices
    col = {c: d[c].to_numpy() for c in ("sidx", "slot", "inning", "diff", "scheduled_innings", "date",
                                         "bat_team", "fld_team", "home_team")}
    n_seg, cache_g, cache = 0, None, {}
    for key, rows in seg.items():
        g, inn, half, pitcher, bl, fl, fnext, bpitch, cur_st, bp_st, bfb, ybfb, used_f, used_b = key[:14]
        g_now, yg_now = (key[14], key[15]) if TTO is not None else (None, None)
        rel = 4 if TTO is not None else None
        if g != cache_g:
            cache_g, cache = g, {}
        r0 = rows[0]
        date, bt, ft, sched = col["date"][r0], col["bat_team"][r0], col["fld_team"][r0], int(col["scheduled_innings"][r0])
        hab = ABBR.get(int(col["home_team"][r0]))
        park = None if hab in NEW_PARKS.get(s, ()) else parks.get((hab, s))
        pen_f, pen_b = pen.get((ft, s, date), zeros), pen.get((bt, s, date), zeros)

        def rd(h, ids, pid, pc, fld, gg=None):
            k = (h, ids, pid, fld, gg)
            if k not in cache:
                m = mult(ids, pc, fld, s, date, park)
                if gg is not None:
                    m = m * TTO[gg][None, :]
                cache[k] = Ly.run_dist(ct, h, m)
            return cache[k]

        def later_g(g0, halves_ahead):
            """The starter's group in a later half (expected batters faced)."""
            if g0 is None or g0 == 4 or not TTO_ADVANCE:
                return g0
            return min(3, int((9 * g0 + 4 + BF_PER_HALF * halves_ahead) // 9))
        other = "bottom" if half == "top" else "top"
        dist_now = rd(half, bl, ("cur", pitcher), pit.get((pitcher, date), zeros), ft, g_now)
        X_pen = rd(half, bl, "pool", pen_f, ft, rel)
        Y_vs_bp = rd(other, fl, ("cur", bpitch), pit.get((bpitch, date), zeros), bt, yg_now)
        Y_pen = rd(other, fl, "pool", pen_b, bt, rel)
        X_cur = lambda i2: dist_now if TTO is None else rd(half, bl, ("cur", pitcher), pit.get((pitcher, date), zeros), ft, later_g(g_now, i2 - inn))
        Y_cur = lambda i2: Y_vs_bp if TTO is None else rd(other, fl, ("cur", bpitch), pit.get((bpitch, date), zeros), bt, later_g(yg_now, i2 - first_y[0]))
        first_y = (inn, "bottom") if half == "top" else (inn + 1, "top")

        def late(team, used, h, ids, fld_team_pen, slot_pick, variant):
            """{(inning idx, lead state): (R,) distribution at each start state} for this team's pitching."""
            u = usage.get((team, date), {})
            if PLACEBO and u:
                u = shuffle_roles(u, team, date)
            avail = {p for p in u if p not in used and p not in tired.get((team, date), set())}
            if active is not None:
                avail &= active.get((team, date), set())
            W, tot = mixture_weights(u, avail, variant)
            pool = rd(h, ids, "pool", fld_team_pen, team, rel)
            res = {}
            for (ii, ls), w in W.items():
                pool_w = 1.0 if variant == "N" else KAPPA / (KAPPA + tot[ii])
                sw = sum(w.values())
                for st in (S_EMPTY, S_RUNNER2):
                    base = slot_pick(pool, st)
                    if sw <= 0 or pool_w >= 1.0:
                        res[(ii, ls, st)] = base
                        continue
                    mix = sum(x * slot_pick(rd(h, ids, ("rp", p), pit.get((p, date), zeros), team, rel), st) for p, x in w.items()) / sw
                    res[(ii, ls, st)] = pool_w * base + (1 - pool_w) * mix
            return res
        avg = lambda dd, st: dd[:, st].mean(axis=0)
        nxt = lambda dd, st: dd[fnext, st]
        qx = qtab[min(inn, 12), bfb] if cur_st else np.zeros(13)
        y_inn = inn if half == "bottom" else inn - 1
        if not bp_st:
            qy = np.zeros(13)
        elif y_inn >= 1:
            qy = qtab[min(y_inn, 12), ybfb]
        else:
            qy = qtab[1, 0].copy(); qy[1] = 1.0

        def pen_dist(tab, i2, h2, st):
            """(ND, R): the bullpen's distribution for every start difference."""
            ii = 10 - FIRST if i2 >= 10 else i2 - FIRST
            sign = 1 if h2 == "top" else -1            # fielding team = home in the top half: lead = D
            return np.stack([tab[(ii, ls, st)] for ls in LEAD_OF_D[sign]])

        def start_dist(i2, h2, st):
            if h2 == half:
                q = qx[i2] if i2 < 13 else 0.0
                pen_part = avg(X_pen, st) if i2 < FIRST else pen_dist(Xl, i2, h2, st)
                return q * avg(X_cur(i2), st) + (1 - q) * pen_part
            q = qy[i2] if i2 < 13 else 0.0
            if (i2, h2) == first_y:
                pen_part = nxt(Y_pen, st) if i2 < FIRST else pen_dist(Yl_first, i2, h2, st)
                return q * nxt(Y_vs_bp, st) + (1 - q) * pen_part
            pen_part = avg(Y_pen, st) if i2 < FIRST else pen_dist(Yl_avg, i2, h2, st)
            return q * avg(Y_cur(i2), st) + (1 - q) * pen_part

        for v in variants:
            Xl = late(ft, used_f, half, bl, pen_f, avg, v)
            Yl_avg = late(bt, used_b, other, fl, pen_b, avg, v)
            Yl_first = late(bt, used_b, other, fl, pen_b, nxt, v) if first_y[0] >= FIRST else None
            H = GP.game_wp(start_dist, sched)
            for i in rows:
                st, slt, inn_i, diff = col["sidx"][i], col["slot"][i], int(col["inning"][i]), int(col["diff"][i])
                dn = np.clip(dist_now[slt, st], 0, None); dn /= dn.sum()
                outs[v][i] = GP.wp_now(dn, inn_i, half, diff, sched, H)
        n_seg += 1
        if n_seg % 10000 == 0:
            print("segments", n_seg, round(time.time() - t0), "s", flush=True)
    for v in variants:
        d["wp_new"] = outs[v]
        d[["game_pk", "at_bat_index", "season", "wp_new"]].to_parquet(
            a.out / f"pen{v}{'_f' + str(FIRST) if FIRST != 7 else ''}{('_tto' if TTO_ADVANCE else '_ttonow') if TTO is not None else ''}{'_pc' if PC_EDGES is not None else ''}{'_plc' if PLACEBO else ''}{'_w' + str(WINDOW_DAYS) if WINDOW_DAYS != 30 else ''}{'_l6' if LEAD6 else '_l5' if LEAD5 else ''}{'_k' + str(int(KAPPA)) if KAPPA != 30.0 else ''}{'_t' + str(TAU).replace('.', 'p') if TAU != 20.0 else ''}{'_h' + str(HALF_LIFE).replace('.', 'p') if HALF_LIFE is not None else ''}{'_x' + str(INACTIVE) if INACTIVE is not None else ''}{'_r3' if TIRED3 else ''}_{s}{'_g' + str(a.games) if a.games else ''}{'_part' + a.part.split('/')[0] if a.part else ''}.parquet", index=False)
    print("season", s, "segments", n_seg, round(time.time() - t0), "s", flush=True)


def summarize(a) -> None:
    prev = pd.concat([pd.read_parquet(a.game / f"game_{s}.parquet") for s in SCORE], ignore_index=True)
    base2 = pd.concat([pd.read_parquet(a.prev / f"game2_starter_{s}.parquet") for s in SCORE], ignore_index=True)
    m0 = prev.merge(base2.rename(columns={"wp_new": "wp_starter"}), on=["game_pk", "at_bat_index", "season"], how="left")
    inn = pd.concat([pd.read_parquet(a.states / f"pa_{s}.parquet", columns=["game_pk", "at_bat_index", "inning"]) for s in SCORE])
    m0 = m0.merge(inn, on=["game_pk", "at_bat_index"], how="left")
    y = m0.home_won.to_numpy(float); g = m0.game_pk.to_numpy()
    rng = np.random.default_rng(20261028)
    se = lambda p: (np.clip(p, 1e-4, 1 - 1e-4) - y) ** 2
    late_rows = m0.inning.to_numpy() >= 7 if "inning" in m0 else None
    base = se(m0.wp_starter.to_numpy())
    res = {"starter (baseline)": float(base.mean()), "league": float(se(m0.wp_league.to_numpy()).mean())}
    for v in ("A", "B"):
        files = [a.out / f"pen{v}_{s}.parquet" for s in SCORE]
        if not all(f.exists() for f in files):
            continue
        new = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
        m = m0.merge(new, on=["game_pk", "at_bat_index", "season"], how="left")
        sn = se(m.wp_new.to_numpy())
        p = np.clip(m.wp_new.to_numpy(), 1e-4, 1 - 1e-4); band = (p >= .3) & (p < .5)
        r = {"brier": float(sn.mean()), "band_0.3_0.5_bias_pt": float(100 * (p[band].mean() - y[band].mean())),
             "minus_starter": {"mean": float((sn - base).mean()), "ci95": game_boot(sn - base, g, rng)},
             "by_season_minus_starter": {int(s): float((sn - base)[m.season.to_numpy() == s].mean()) for s in SCORE}}
        if late_rows is not None:
            lr = late_rows
            r["innings_7plus_minus_starter"] = {"mean": float((sn - base)[lr].mean()),
                                               "ci95": game_boot((sn - base)[lr], g[lr], rng), "n": int(lr.sum())}
        res[v] = r
    (a.out / "summary_pen.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--states", type=Path, required=True)
    ap.add_argument("--hf", type=Path, required=True)
    ap.add_argument("--ctx", type=Path)
    ap.add_argument("--prev", type=Path, help="size_game2.py output dir (game2_starter_*.parquet)")
    ap.add_argument("--game", type=Path, help="size_game.py output dir (game_*.parquet)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--season", type=int)
    ap.add_argument("--variant", default="A",
                    help="letters of A, B, N; N = pooled bullpen only: must equal size_game2 'starter' (gate)")
    ap.add_argument("--games", type=int, help="only the first N games of the season (gate / timing)")
    ap.add_argument("--part", help="K/N: only games K, K+N, K+2N, ... of the season (parallel runs)")
    ap.add_argument("--load-seasons", type=lambda x: [int(v) for v in x.split(",")],
                    help="seasons to load (default 2021-2025); e.g. 2021,...,2026 to predict 2026 with tables fitted on the others")
    ap.add_argument("--tto", type=Path, help="size_tto.py output: class factors by time through the order")
    ap.add_argument("--tto-now-only", action="store_true", help="later halves keep the starter's current group")
    ap.add_argument("--tto-key", help="which fold of factors_by_fold (the scored season, fitted on the others)")
    ap.add_argument("--first-inning", type=int, default=7,
                    help="first inning whose relievers come from usage (default 7 = the tested layer)")
    ap.add_argument("--pc-edges", type=lambda x: [int(v) for v in x.split(",")],
                    help="starter-length buckets by pitches thrown, e.g. 0,30,45,60,75,85,95,105,1000")
    ap.add_argument("--window", type=int, default=30, help="usage window in days (default 30 = the tested layer)")
    ap.add_argument("--tau", type=float, help="lead-state smoothing toward the inning share (default 20)")
    ap.add_argument("--kappa", type=float, help="pool weight KAPPA / (KAPPA + usage PAs); default 30")
    ap.add_argument("--lead6", action="store_true", help="six lead states (also ahead by 1 / 2-3 split)")
    ap.add_argument("--lead5", action="store_true", help="five lead states (behind by 3+ / 1-2 split)")
    ap.add_argument("--inactive-days", type=int, help="reliever unavailable after X days without a relief appearance")
    ap.add_argument("--tired3", action="store_true", help="unavailable after pitching on 2 of the previous 3 days")
    ap.add_argument("--half-life", type=float, help="recency weight exp(-age/H) on each day's usage (default: none)")
    ap.add_argument("--placebo", action="store_true", help="diagnostic: usage roles shuffled within each team")
    a = ap.parse_args()
    global FIRST, TTO, TTO_ADVANCE, PC_EDGES, PLACEBO, WINDOW_DAYS, LEAD5, LEAD6, LEAD_OF_D, KAPPA, TAU, HALF_LIFE, INACTIVE, TIRED3
    WINDOW_DAYS = a.window
    TIRED3 = a.tired3
    HALF_LIFE = a.half_life
    INACTIVE = a.inactive_days
    LEAD5 = a.lead5
    LEAD6 = a.lead6
    if a.kappa is not None:
        KAPPA = a.kappa
    if a.tau is not None:
        TAU = a.tau
    LEAD_OF_D = {sign: np.array([lead_state(int(sign * d)) for d in G.D]) for sign in (1, -1)}
    PC_EDGES = a.pc_edges
    PLACEBO = a.placebo
    TTO_ADVANCE = not a.tto_now_only
    FIRST = a.first_inning
    if a.tto:
        TTO = np.asarray(json.loads(a.tto.read_text())["factors_by_fold"][a.tto_key], float)
        assert TTO.shape == (5, len(C))
    a.out.mkdir(parents=True, exist_ok=True)
    if a.season is None:
        summarize(a)
    else:
        run_season(a)


if __name__ == "__main__":
    main()
