# research/player_layer — file index

This folder is flat on purpose: almost every script here is frozen by md5 in a PREREG, the frozen scripts import
each other by module name (`import size_pen_x3`) and read / write `published/<file>` by relative path, and the
`published/penB_*_part*.parquet` inputs are pinned by name and md5 in the PREREGs. Moving any of them would change
a frozen file or a recorded path, so nothing here is moved (decided 2026-12-06). This index groups the files by
experiment instead. **New experiments go into their own folder `research/<experiment>/`, not here and not at the
repo root.**

The narrative (sizing numbers, nulls, what was taken) is in `README.md`. "Frozen" = listed with an md5 in that
PREREG; never edit those files (CLAUDE.md, discipline 2).

## Scored experiments (each: PREREG → one 2026 run → RESULTS)

| Experiment (arm) | Pre-registration | Scoring script | Result writer | Result | Outputs in `published/` |
|---|---|---|---|---|---|
| Player layer (PLAYER) | `PREREG.md` | `test_2026.py` | `write_results.py` | `RESULTS_2026.md` | `results_2026.json`, `pred_2026_part0-3.parquet`, `dry_2025.json`, `score.log` |
| Blend (BLEND) | `PREREG_BLEND.md` | `test_blend_2026.py` | `write_results_blend.py` | `RESULTS_BLEND_2026.md` | `results_blend_2026.json`, `blend_2026.parquet`, `blend_coef.json` (`fit_blend.py`) |
| Late-inning bullpen (PEN_RECAL) | `PREREG_PEN.md` | `test_pen_2026.py` | `write_results_pen.py` | `RESULTS_PEN_2026.md` | `results_pen_2026.json`, `pen_2026.parquet`, `pen_recal_coef.json`, `penB_2026_part0-3.parquet` |
| Usage window 60 days (PENW_RECAL) | `PREREG_PENW.md` | `test_penw_2026.py` | `write_results_penw.py` | `RESULTS_PENW_2026.md` | `results_penw_2026.json`, `penw_2026.parquet`, `penw_recal_coef.json`, `penB_w60_2026_part0-3.parquet` |
| Five lead states + KAPPA (PENR_RECAL) | `PREREG_PENR.md` | `test_penr_2026.py` | `write_results_penr.py` | `RESULTS_PENR_2026.md` | `results_penr_2026.json`, `penr_2026.parquet`, `penr_recal_coef.json`, `penB_w60_l5_k0_2026_part0-3.parquet` |
| Lead-state smoothing TAU (PENT_RECAL) | `PREREG_PENT.md` | `test_pent_2026.py` | `write_results_pent.py` | `RESULTS_PENT_2026.md` | `results_pent_2026.json`, `pent_2026.parquet`, `pent_recal_coef.json`, `penB_w60_l5_k0_t1p0_2026_part0-3.parquet` |
| 7-day inactive cut (PENX_RECAL, current look-back WP) | `PREREG_PENX.md` | `test_penx_2026.py` | `write_results_penx.py` | `RESULTS_PENX_2026.md` | `results_penx_2026.json`, `penx_2026.parquet`, `penx_recal_coef.json`, `penB_w60_l5_k0_t1p0_x7_2026_part0-3.parquet` |

## Model code (shared, mostly frozen)

| Layer | Files |
|---|---|
| Plate-appearance rates | `pa_rates.py` (frozen), `rates_v2.py` (decay + handedness) |
| Half-inning / whole game | `layer.py`, `game.py`, `game_pen.py` |
| Bullpen sizing chain (each adds options to the previous, frozen once used) | `size_pen.py` → `size_pen_x.py` → `size_pen_x2.py` → `size_pen_x3.py` → `size_pen_x4.py` (half-life) → `size_pen_x5.py` (inactive cut) → `size_pen_x6.py` (rest days, not frozen) |
| Recalibration comparisons | `size_vs_pen.py` (vs PEN), `size_vs_base.py` (vs any base tag), `size_stack.py`, `size_recal_lgb.py` |

## Sizing studies (2022-2025, no 2026 read) → `published/` output

| Question | Script | Output |
|---|---|---|
| PA outcome by batter × pitcher, park | `size_pa.py` | `size_pa.json` |
| Rest-of-half runs | `size_runs.py` | `size_runs.json` |
| Whole game | `size_game.py`, `size_game2.py` | `size_game.json`, `size_game2.json` |
| Context / defense / alignment | `size_context.py`, `size_align.py` (`fetch_context.py` fetches) | `size_context.json`, `size_align.json` |
| Handedness, season decay | `size_hand.py`, `size_decay.py` | `size_hand.json`, `size_decay.json` |
| Runner speed | `size_speed.py` | `size_speed.json` |
| Times through the order | `size_tto.py` | `size_tto.json`, `size_vs_pen_tto.json`, `size_vs_pen_ttonow.json` |
| Late-inning bullpen | `size_pen.py` | `size_pen.json`, `size_vs_pen_*.json` (f4 = from the 4th, pc = pitch count `starter_pc.py`, placebo, pooled, w60 / w120) |
| Role refinements on PENW / PENR / PENT / PENX | `size_pen_x2..x6.py` + `size_vs_base.py` | `size_vs_penw_*.json`, `size_vs_penr_t*.json`, `size_vs_pent_*.json`, `size_vs_penx_r3.json` |
| Stacking / LightGBM recalibration | `size_stack.py`, `size_recal_lgb.py` | `size_stack*.json`, `size_recal_lgb_penx.json` |
| Pinch hitters / defensive subs (descriptive) | `size_subs_desc.py` | (printed; README) |
| Reliever recency proxy | `proxy_recency.py` | (printed; README) |

## Used by the app / site (not an experiment)

| Purpose | Files |
|---|---|
| Bench options | `bench.py` (frozen), `selftest_bench.py`, `bench_pen_check.py` |
| Bullpen usage at run time | `pen_usage.py`, `build_usage.py` → `published/bullpen_usage_<season>.json`; gates `check_usage_penr.py`, `check_usage_penx.py` |
| Player records | `build_snapshot.py` → `published/bench_snapshot*.json` |
| Look-back WP | `build_pen_wp.py` → `published/pen_wp_<season>.parquet` (read by `pen_wp.py` at the repo root) |
