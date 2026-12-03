"""
size_recal_lgb.py: sizing only (2022-2025; 2026 not read). Does a LightGBM recalibration beat the 5-term
logistic recalibration (L, L r, L r^2, r, r^2) of the current look-back layer (PENX)?

Arms (both out of fold, leave one season of 2022-2025 out):
  LOGIT : the 5-term logistic (size_vs_base.oof), = PENX_RECAL sizing.
  LGB   : LightGBM on top of LOGIT (init_score = LOGIT's logit, fitted on the same training seasons), features
          L = logit(PENX), r, inning, outs, bottom half, home lead, runners on 1st/2nd/3rd; monotone +1 in L.
          Hyper-parameters chosen by Optuna (TPE, seed 20261203, --trials per outer fold) inside the three
          training seasons only, by inner leave-one-season-out log loss (nested: the outer season never seen).

  OMP_NUM_THREADS=1 python research/player_layer/size_recal_lgb.py --states S --base DIR --tag penB_w60_l5_k0_t1p0_x7 \
      --trials 30 --out O.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from size_runs import game_boot  # noqa: E402
from size_stack import design, fit  # noqa: E402
from test_pen_2026 import TERMS, with_r  # noqa: E402

SEASONS = [2022, 2023, 2024, 2025]
FEATS = ["L", "r", "inning", "outs", "bottom", "lead", "on_1b", "on_2b", "on_3b"]


def rows(states: Path, d: Path, tag: str) -> pd.DataFrame:
    cols = ["game_pk", "at_bat_index", "season", "inning", "half", "outs", "scheduled_innings", "home_won",
            "home_score", "away_score", "on_1b", "on_2b", "on_3b"]
    pa = pd.concat([pd.read_parquet(states / f"pa_{s}.parquet", columns=cols) for s in SEASONS], ignore_index=True)
    p = pd.concat([pd.read_parquet(d / f"{tag}_{s}.parquet") for s in SEASONS], ignore_index=True)
    m = pa.merge(p[["game_pk", "at_bat_index", "wp_new"]], on=["game_pk", "at_bat_index"], how="left")
    if m.wp_new.isna().any():
        sys.exit(f"{tag}: missing predictions")
    m = with_r(m.rename(columns={"wp_new": "wp_game"}))
    w = np.clip(m.wp_game.to_numpy(), 1e-6, 1 - 1e-6)
    m["L"] = np.log(w / (1 - w))
    m["bottom"] = (m.half == "bottom").astype(int)
    m["lead"] = (m.home_score - m.away_score).clip(-10, 10)
    for c in ("on_1b", "on_2b", "on_3b"):
        m[c] = m[c].notna().astype(int) if m[c].dtype == object else (m[c].fillna(0) > 0).astype(int)
    return m


def logit_fit(d: pd.DataFrame, tr: np.ndarray, te: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """5-term logistic fitted on rows tr; logit on tr and te."""
    y = d.home_won.to_numpy(float)
    w = fit(design(d[tr], "wp_game", TERMS), y[tr])
    return design(d[tr], "wp_game", TERMS) @ w, design(d[te], "wp_game", TERMS) @ w


def lgb_fit(d, tr, te, params) -> np.ndarray:
    y = d.home_won.to_numpy(float)
    z_tr, z_te = logit_fit(d, tr, te)
    X = d[FEATS].to_numpy(float)
    p = dict(objective="binary", verbose=-1, num_threads=1, seed=1, deterministic=True,
             monotone_constraints=[1] + [0] * (len(FEATS) - 1), **{k: v for k, v in params.items() if k != "n_estimators"})
    m = lgb.train(p, lgb.Dataset(X[tr], y[tr], init_score=z_tr), num_boost_round=params["n_estimators"])
    return 1 / (1 + np.exp(-(z_te + m.predict(X[te], raw_score=True))))


def ll(p, y):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


def search(d, train_seasons, trials, seed) -> dict:
    y = d.home_won.to_numpy(float)
    season = d.season.to_numpy()

    def obj(t):
        params = {"num_leaves": t.suggest_int("num_leaves", 4, 31),
                  "learning_rate": t.suggest_float("learning_rate", 0.01, 0.2, log=True),
                  "n_estimators": t.suggest_int("n_estimators", 20, 400),
                  "min_child_samples": t.suggest_int("min_child_samples", 200, 5000, log=True),
                  "lambda_l2": t.suggest_float("lambda_l2", 1e-3, 10.0, log=True),
                  "feature_fraction": t.suggest_float("feature_fraction", 0.5, 1.0)}
        tot = 0.0
        for s in train_seasons:
            tr = np.isin(season, train_seasons) & (season != s)
            te = season == s
            tot += ll(lgb_fit(d, tr, te, params), y[te]) * te.sum()
        return tot
    st = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=seed))
    st.optimize(obj, n_trials=trials)
    return st.best_params


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--states", type=Path, required=True)
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--tag", default="penB_w60_l5_k0_t1p0_x7")
    ap.add_argument("--trials", type=int, default=30)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    d = rows(a.states, a.base, a.tag)
    y = d.home_won.to_numpy(float)
    season = d.season.to_numpy()
    p_log, p_lgb = np.empty(len(d)), np.empty(len(d))
    res = {"n": int(len(d)), "trials_per_fold": a.trials, "seed": 20261203, "features": FEATS, "best_params": {}}
    for s in SEASONS:
        tr, te = season != s, season == s
        _, z = logit_fit(d, tr, te)
        p_log[te] = 1 / (1 + np.exp(-z))
        best = search(d, [x for x in SEASONS if x != s], a.trials, 20261203)
        res["best_params"][s] = best
        p_lgb[te] = lgb_fit(d, tr, te, best)
        print(s, "LOGIT", round(((p_log[te] - y[te]) ** 2).mean(), 6), "LGB", round(((p_lgb[te] - y[te]) ** 2).mean(), 6), best, flush=True)
    se_log, se_lgb = (p_log - y) ** 2, (p_lgb - y) ** 2
    dl = se_lgb - se_log
    rng = np.random.default_rng(20261031)
    res["LOGIT"] = {"brier": float(se_log.mean()), "logloss": ll(p_log, y)}
    res["LGB"] = {"brier": float(se_lgb.mean()), "logloss": ll(p_lgb, y)}
    res["LGB_minus_LOGIT"] = {"mean": float(dl.mean()), "ci95": game_boot(dl, d.game_pk.to_numpy(), rng),
                              "by_season": {int(s): float(dl[season == s].mean()) for s in SEASONS}}
    for k, p in (("LOGIT", p_log), ("LGB", p_lgb)):
        band = (p >= 0.3) & (p < 0.5)
        res[k]["band_0.3_0.5_bias_pt"] = float(100 * (p[band].mean() - y[band].mean()))
        res[k]["by_inning_group"] = {g: float(((p - y) ** 2)[m].mean()) for g, m in
                                     (("1-6", d.inning.to_numpy() <= 6), ("7-9", (d.inning >= 7).to_numpy() & (d.inning <= 9).to_numpy()),
                                      ("10+", d.inning.to_numpy() >= 10))}
    a.out.write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps(res["LGB_minus_LOGIT"], indent=1))


if __name__ == "__main__":
    main()
