"""
Pre-registered test of PENX_RECAL on 2026 (PREREG_PENX.md).

PENX_RECAL = PENT_RECAL (60-day usage, five lead states, KAPPA 0.25, TAU 1) where a reliever with
no relief appearance for the team in the X_DAYS days before the game is unavailable
(size_pen_x5.py --window 60 --lead5 --kappa 0.25 --tau 1 --inactive-days X_DAYS, variant B),
recalibrated with the same logistic layer fitted on its 2022-2025 out-of-fold sizing predictions
only. The comparison arm PENT_RECAL is the frozen, already scored 2026 prediction
(published/pent_2026.parquet, PREREG_PENT.md).

  fit      : python test_penx_2026.py fit --states S --pen P
             (P = dir with <TAG>_2022..2025.parquet; reads 2022-2025 outcomes only)
  dry      : python test_penx_2026.py dry --states S --pen P --pen30 PR
             (rehearsal on 2025 vs PENT in PR = penB_w60_l5_k0_t1p0_2022..2025; no 2026 read)
  predict  : python test_penx_2026.py predict --states S --hf HF --out W
  score    : python test_penx_2026.py score --states S --hf HF --out W   (once; needs Status: FROZEN)

2026 predictions: size_pen_x5.py --season 2026 --variant B --window 60 --lead5 --kappa 0.25 --tau 1
--inactive-days X_DAYS --load-seasons 2021,2022,2023,2024,2025,2026 --part K/4.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
from size_stack import design, fit  # noqa: E402
from test_pen_2026 import N_2026, TERMS, check_inputs, run_tests, sizing_rows, with_r  # noqa: E402

X_DAYS = 7         # chosen on 2022-2025 sizing (PREREG_PENX.md)
COEF = HERE / "published/penx_recal_coef.json"
PEN_FILE = HERE / "published/pent_2026.parquet"           # frozen PENT_RECAL 2026 predictions (PREREG_PENT)
TEAM_FILE = ROOT / "research/wp_layer/published/pred_2026.parquet"
TAG = f"penB_w60_l5_k0_t1p0_x{X_DAYS}"
BASE_TAG = "penB_w60_l5_k0_t1p0"
PENX26_FILES = [HERE / f"published/{TAG}_2026_part{k}.parquet" for k in range(4)]
PEN_RESULTS = HERE / "published/results_pent_2026.json"    # its pred_md5 pins PEN_FILE
PREREG = HERE / "PREREG_PENX.md"


def md5(p: Path) -> str:
    return hashlib.md5(p.read_bytes()).hexdigest()


def frozen(required: bool) -> dict:
    text = PREREG.read_text()
    listed = re.findall(r"^([0-9a-f]{32})  (\S+)$", text, flags=re.M)
    wrong = {p: md5(ROOT / p) for m, p in listed if md5(ROOT / p) != m}
    is_frozen = re.search(r"^Status: FROZEN", text, flags=re.M) is not None
    if required and (not is_frozen or not listed or wrong):
        sys.exit(f"frozen check failed: FROZEN={is_frozen} listed={len(listed)} mismatched={wrong}")
    return {"status_frozen": is_frozen, "n_listed": len(listed), "mismatched": wrong,
            "prereg_md5": md5(PREREG), "script_md5": md5(Path(__file__))}


def w_rows(states: Path, pen: Path, seasons, tag: str | None = None) -> pd.DataFrame:
    """Sizing rows of a layer (files <tag>_<season>.parquet; default TAG)."""
    tmp = {}
    for s in seasons:
        tmp[s] = pd.read_parquet(pen / f"{tag or TAG}_{s}.parquet")
    cols = ["game_pk", "at_bat_index", "inning", "half", "outs", "scheduled_innings", "home_won"]
    pa = pd.concat([pd.read_parquet(states / f"pa_{s}.parquet", columns=cols) for s in seasons], ignore_index=True)
    d = pd.concat(tmp.values(), ignore_index=True).merge(pa, on=["game_pk", "at_bat_index"], how="left")
    if d[cols].isna().any().any() or len(d) != len(pa):
        sys.exit("sizing rows do not match the plate appearances")
    return with_r(d.rename(columns={"wp_new": "wp_game"}))


def apply(coef: dict, d: pd.DataFrame) -> np.ndarray:
    return 1 / (1 + np.exp(-(design(d, "wp_game", coef["terms"]) @ np.asarray(coef["coef"]))))


def cmd_fit(a) -> None:
    check_inputs(a.states)
    d = w_rows(a.states, a.pen, [2022, 2023, 2024, 2025])
    w = fit(design(d, "wp_game", TERMS), d.home_won.to_numpy(float))
    out = {"base": f"wp_game (size_pen_x5.py variant B, --window 60 --lead5 --kappa 0.25 --tau 1 --inactive-days {X_DAYS})", "terms": TERMS, "coef": [float(x) for x in w],
           "fitted_on": [2022, 2023, 2024, 2025], "n": int(len(d)),
           "pen_md5": {s: md5(a.pen / f"{TAG}_{s}.parquet") for s in (2022, 2023, 2024, 2025)}}
    COEF.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def cmd_dry(a) -> None:
    """Rehearsal of the comparison on 2025 (sizing rows only, no 2026 read)."""
    check_inputs(a.states)
    tr, te = w_rows(a.states, a.pen, [2022, 2023, 2024]), w_rows(a.states, a.pen, [2025])
    tr0, te0 = w_rows(a.states, a.pen30, [2022, 2023, 2024], BASE_TAG), w_rows(a.states, a.pen30, [2025], BASE_TAG)
    assert (te[["game_pk", "at_bat_index"]].to_numpy() == te0[["game_pk", "at_bat_index"]].to_numpy()).all()
    pw = apply({"terms": TERMS, "coef": fit(design(tr, "wp_game", TERMS), tr.home_won.to_numpy(float))}, te)
    p0 = apply({"terms": TERMS, "coef": fit(design(tr0, "wp_game", TERMS), tr0.home_won.to_numpy(float))}, te0)
    y = te.home_won.to_numpy(float)
    se = {"PENX_RECAL": (pw - y) ** 2, "PENT_RECAL": (p0 - y) ** 2}
    tests, holm, ng = run_w_tests(te.game_pk.to_numpy(), se, (("PENX_RECAL_minus_PENT_RECAL", "PENT_RECAL"),))
    print(json.dumps({"n_rows": len(te), "n_games": ng, "brier": {k: float(v.mean()) for k, v in se.items()},
                      "tests": tests, "holm": holm}, indent=1))


def run_w_tests(g, se, pairs):
    """test_pen_2026.run_tests with PENX_RECAL as the first arm."""
    se2 = {("PEN_RECAL" if k == "PENX_RECAL" else "_" + k): v for k, v in se.items()}   # run_tests' first-arm key
    pairs2 = tuple((h, "_" + o) for h, o in pairs)
    return run_tests(g, se2, pairs2)


def penx_2026_rows() -> pd.DataFrame:
    coef = json.loads(COEF.read_text())
    w = pd.concat([pd.read_parquet(f) for f in PENX26_FILES], ignore_index=True)
    base = pd.read_parquet(PEN_FILE)
    d = base.merge(w[["game_pk", "at_bat_index", "wp_new"]], on=["game_pk", "at_bat_index"], how="left")
    if len(w) != N_2026 or len(d) != N_2026 or d.wp_new.isna().any() or w.duplicated(["game_pk", "at_bat_index"]).any():
        sys.exit("2026 PENX predictions incomplete")
    cols = ["game_pk", "at_bat_index", "inning", "half", "outs", "scheduled_innings"]
    pa = pd.read_parquet(ROOT_STATES / "pa_2026.parquet", columns=cols)    # state columns only, no outcome
    d = with_r(d.merge(pa, on=["game_pk", "at_bat_index"], how="left").rename(columns={"wp_new": "wp_game"}))
    res = d[["game_pk", "at_bat_index", "p_PENT_RECAL"]].copy()
    res["wp_penx"] = d.wp_game
    res["p_PENX_RECAL"] = apply(coef, d)
    if not np.isfinite(res.drop(columns=["game_pk", "at_bat_index"]).to_numpy()).all():
        sys.exit("non-finite predictions")
    return res


ROOT_STATES = Path(".")


def cmd_predict(a) -> None:
    global ROOT_STATES
    ROOT_STATES = a.states
    check_inputs(a.states, a.hf)
    res = penx_2026_rows()
    a.out.mkdir(parents=True, exist_ok=True)
    res.to_parquet(a.out / "penx_2026.parquet", index=False)
    print("predictions", len(res), {f.name: md5(f) for f in PENX26_FILES})


def cmd_score(a) -> None:
    global ROOT_STATES
    ROOT_STATES = a.states
    check_inputs(a.states, a.hf)
    res = {"frozen": frozen(required=True),
           "versions": {"python": sys.version.split()[0], "numpy": np.__version__, "pandas": pd.__version__}}
    d = pd.read_parquet(a.out / "penx_2026.parquet")
    res["pred_md5"] = md5(a.out / "penx_2026.parquet")
    res["part_md5"] = {f.name: md5(f) for f in PENX26_FILES}
    if md5(PEN_FILE) != json.loads(PEN_RESULTS.read_text())["pred_md5"]:
        sys.exit("pent_2026.parquet is not the file scored in PREREG_PENT")
    again = penx_2026_rows()          # the predictions must come from the frozen parts and coefficients
    if not (again[["game_pk", "at_bat_index"]].equals(d[["game_pk", "at_bat_index"]])
            and np.array_equal(again.p_PENX_RECAL.to_numpy(), d.p_PENX_RECAL.to_numpy())
            and np.array_equal(again.p_PENT_RECAL.to_numpy(), d.p_PENT_RECAL.to_numpy())
            and np.array_equal(again.wp_penx.to_numpy(), d.wp_penx.to_numpy())):
        sys.exit("penx_2026.parquet does not equal the frozen parts + coefficients")
    d = d.merge(pd.read_parquet(TEAM_FILE, columns=["game_pk", "at_bat_index", "p_TEAM"]), on=["game_pk", "at_bat_index"], how="left")
    y_tab = pd.read_parquet(a.states / "pa_2026.parquet", columns=["game_pk", "at_bat_index", "inning", "home_won"])
    d = d.merge(y_tab, on=["game_pk", "at_bat_index"], how="left")
    if len(d) != N_2026 or d[["p_TEAM", "home_won"]].isna().any().any():
        sys.exit("gate failed")
    y = d.home_won.to_numpy(float)
    arms = {"PENX_RECAL": d.p_PENX_RECAL, "PENT_RECAL": d.p_PENT_RECAL, "TEAM": d.p_TEAM, "PENX": d.wp_penx}
    se = {k: (v.to_numpy() - y) ** 2 for k, v in arms.items()}
    res["arms"] = {}
    for k, v in arms.items():
        v = v.to_numpy(); p = np.clip(v, 1e-4, 1 - 1e-4)
        band = (v >= 0.3) & (v < 0.5)
        res["arms"][k] = {"brier": float(se[k].mean()), "log_loss": float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean()),
                          "band_0.3_0.5_gap_pt": float(100 * (v[band].mean() - y[band].mean()))}
    tests, holm, ng = run_w_tests(d.game_pk.to_numpy(), se, (("H1_PENX_RECAL_minus_PENT_RECAL", "PENT_RECAL"),
                                                            ("H2_PENX_RECAL_minus_TEAM", "TEAM")))
    # slices (reported, not tested): inning group and the PENT_RECAL probability band
    inn = d.inning.to_numpy()
    pt = d.p_PENT_RECAL.to_numpy()
    slices = {"innings_1_6": inn <= 6, "innings_7_9": (inn >= 7) & (inn <= 9), "innings_10_plus": inn >= 10}
    for lo in (0.0, 0.1, 0.3, 0.5, 0.7, 0.9):
        hi = {0.0: 0.1, 0.1: 0.3, 0.3: 0.5, 0.5: 0.7, 0.7: 0.9, 0.9: 1.01}[lo]
        slices[f"PENT_RECAL_{lo:.1f}_{min(hi, 1.0):.1f}"] = (pt >= lo) & (pt < hi)
    res["slices"] = {k: {"n": int(m.sum()), "PENX_RECAL_minus_PENT_RECAL": float((se["PENX_RECAL"] - se["PENT_RECAL"])[m].mean()),
                         "brier": {a2: float(se[a2][m].mean()) for a2 in ("PENX_RECAL", "PENT_RECAL", "TEAM")}}
                     for k, m in slices.items()}
    res.update({"n_rows": int(len(d)), "n_games": ng, "tests": tests, "holm_adjusted_p": holm,
                "supported": {h: bool(v <= 0.05) for h, v in holm.items()}})
    (a.out / "results_penx_2026.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["fit", "dry", "predict", "score"])
    ap.add_argument("--states", type=Path, required=True)
    ap.add_argument("--pen", type=Path, help="size_pen_x5.py --window 60 --lead5 --kappa 0.25 --tau 1 --inactive-days X_DAYS sizing output (<TAG>_2022..2025)")
    ap.add_argument("--pen30", type=Path, help="frozen size_pen_x3.py --window 60 --lead5 --kappa 0.25 --tau 1 sizing output (penB_w60_l5_k0_t1p0_2022..2025) for dry")
    ap.add_argument("--hf", type=Path, help="dir with HF park_factors.parquet (md5-checked)")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    {"fit": cmd_fit, "dry": cmd_dry, "predict": cmd_predict, "score": cmd_score}[a.mode](a)


if __name__ == "__main__":
    main()
