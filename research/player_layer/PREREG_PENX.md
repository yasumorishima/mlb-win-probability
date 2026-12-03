# Pre-registration: PENX_RECAL (inactive relievers removed, 7 days) on 2026

Status: DRAFT (not frozen). The freeze commit changes this line to "Status: FROZEN" and fills the md5 list;
nothing below changes after that, except in a dated AMENDMENTS section written before the score step is run.

## Why
PENT_RECAL (60-day usage, five lead states, KAPPA 0.25, TAU 1; `PREREG_PENT.md`, `RESULTS_PENT_2026.md`) is
the look-back view's win probability. Its late-inning bullpen mixture keeps every reliever who pitched for
the team in the previous 60 days, so a closer who went on the injured list or was optioned keeps his weight
for up to 60 days. Construct: the mixture should put its weight on the relievers who can actually pitch
today. Proxy before any WP run (`proxy_recency.py`, innings 7-9, 2022-2025, 34,487 halves started by a
reliever not used earlier in the game): share of the mixture on the reliever who actually pitched — PENT
0.2339; no relief appearance in the last 10 days → unavailable 0.2704, 14 days 0.2623; recency weights
(half-life 15 / 30 days) 0.2474 / 0.2425. A do-nothing arm cannot score well on the WP metric used below
(Brier against the final result; the comparison arm is PENT_RECAL itself).

Sizing on 2022-2025 only (2026 not read), every arm recalibrated out of fold as PENT_RECAL and compared with
it (`size_vs_base.py --base <PENT files> --base-tag penB_w60_l5_k0_t1p0`; candidates from `size_pen_x4.py`
/ `size_pen_x5.py`, copies of the frozen `size_pen_x3.py`; the PENT baseline rebuilt with the frozen
`size_pen_x3.py` reproduced 0.152844, as in `size_vs_penr_t1.json`):

| arm | minus PENT_RECAL (95%) | by season 2022 / 2023 / 2024 / 2025 | file |
|---|---|---|---|
| half-life 15 days | −0.000011 (−0.000038 to +0.000016) | −0.000025 / −0.000034 / −0.000027 / +0.000043 | `size_vs_pent_h15.json` |
| inactive 10 days | −0.000165 (−0.000196 to −0.000136) | −0.000205 / −0.000174 / −0.000176 / −0.000107 | `size_vs_pent_x10.json` |
| inactive 14 days | −0.000128 (−0.000153 to −0.000104) | −0.000176 / −0.000140 / −0.000129 / −0.000067 | `size_vs_pent_x14.json` |
| **inactive 7 days** | **−0.000191 (−0.000228 to −0.000150)** | **−0.000210 / −0.000220 / −0.000187 / −0.000147** | `size_vs_pent_x7.json` |
| inactive 5 days | −0.000173 (−0.000228 to −0.000116) | −0.000239 / −0.000202 / −0.000146 / −0.000107 | `size_vs_pent_x5.json` |
| inactive 3 days | +0.000157 (+0.000057 to +0.000260) | +0.000101 / +0.000085 / +0.000366 / +0.000076 | `size_vs_pent_x3.json` |

Values tried, in this order, all on 2026-12-03: half-life 15 (null), then inactive 10, then 7 and 14
together, then 5 and 3 together (5 and 3 were run because 7 was the edge of the values tried so far). No
others. Inactive 7 was chosen because its 2022-2025 mean was lowest (the same rule as the window, KAPPA and
TAU); it is an interior point picked on the same data that fits the recalibration, so the −0.00019 is an
optimistic estimate and the 2025 rehearsal below is not independent. Six arms were sized (trial count 6).

Rule (`size_pen_x5.py --inactive-days 7`): a reliever is unavailable for a game if he has no relief
appearance for that team (same season, any inning) in the 7 days before the game date. Everything else is
PENT: availability also excludes pitchers already used in the game and those who pitched on both previous
days; the mixture is shrunk to the pooled bullpen with weight KAPPA / (KAPPA + usage PAs of the available
relievers), so when the cut leaves few relievers the pool takes more weight.

## Not blind (disclosure)
2026 has been read for this repository's earlier tests: the engine, the team layer, the steal study,
player layer v1, BLEND, the bench-call study, PEN_RECAL, PENW_RECAL, PENR_RECAL and PENT_RECAL — eight
win-probability arms and two Claude studies before this one. The PENT_RECAL result on 2026 is known:
Brier 0.154529, vs PENR_RECAL −0.000264 (−0.000321 to −0.000212), vs TEAM −0.00227
(`published/results_pent_2026.json`); its per-play predictions are published (`pent_2026.parquet`,
`pen_wp_2026.parquet`) and the look-back site shows them next to 2026 results. No 2026 prediction with an
inactive cut has been compared with an outcome.

## Model (frozen)
- 2026 predictions: `size_pen_x5.py --season 2026 --variant B --window 60 --lead5 --kappa 0.25 --tau 1
  --inactive-days 7 --load-seasons 2021,2022,2023,2024,2025,2026 --part K/4` (K = 0..3), stored as
  `published/penB_w60_l5_k0_t1p0_x7_2026_part{K}.parquet`. Everything else as PENT_RECAL's 2026 predictions.
- Recalibration: `test_penx_2026.py fit` on the 2022-2025 out-of-fold sizing predictions (733,260 rows)
  → `published/penx_recal_coef.json`; same terms (L, L·r, L·r², r, r²).
- PENX_RECAL = sigmoid(design · coef) on the 2026 predictions (`predict`); the score step recomputes it from
  the frozen parts and coefficients and stops if it differs.
- Rehearsal on 2025 (`dry`, both layers recalibrated on 2022-2024, no 2026 read): PENX_RECAL 0.151894,
  PENT_RECAL 0.152040 (= the PENT rehearsal), difference −0.000147 (95% −0.000225 to −0.000062).

## Arms and hypotheses (2026, 184,327 plate appearances, one run)
- H1: Brier(PENX_RECAL) < Brier(PENT_RECAL) (`p_PENT_RECAL` of `published/pent_2026.parquet`, the file
  scored in PREREG_PENT: md5 equal to `pred_md5` in `results_pent_2026.json`, checked by the score step,
  and frozen below).
- H2: Brier(PENX_RECAL) < Brier(TEAM) — a consistency check, not new evidence (PENT_RECAL − TEAM known).
One-sided, game bootstrap (2,000 resamples, seed 20261030, `test_pen_2026.run_tests`),
p = (1 + #{resampled difference ≥ 0}) / 2001, Holm over the two, supported if the adjusted p ≤ 0.05.
Brier on unclipped probabilities. Expected resolution: on 2025 the interval half-width was about 0.00008
and the sizing difference is about −0.00019 (optimistic), so H1 can be supported if most of the gain
carries over; NOT SUPPORTED is possible even if it is real.
Reported, not tested: log loss and the 0.3-0.5 band gap of PENX_RECAL, PENT_RECAL, TEAM, PENX; Brier and
the PENX_RECAL − PENT_RECAL difference by inning group (1-6, 7-9, 10+) and by PENT_RECAL probability band
(0-0.1, 0.1-0.3, 0.3-0.5, 0.5-0.7, 0.7-0.9, 0.9-1), every slice whether it moved or not.

## Run
`test_penx_2026.py predict --out research/player_layer/published` (no outcome read), then
`score --out research/player_layer/published` once. The score step requires Status: FROZEN and checks
every md5 below and the input data md5s (via `test_pen_2026.check_inputs`).
Outputs `published/penx_2026.parquet`, `published/results_penx_2026.json`, `RESULTS_PENX_2026.md`.

## What follows
- H1 supported → the look-back site's win probability series becomes PENX_RECAL (2022-2026 games, 2022-2025
  from the sizing predictions recalibrated with `penx_recal_coef.json`; `site_build/DATA_VERSION` bumped),
  and the bench options' bullpen mixture gets the same 7-day cut after a gate against `size_pen_x5.py`
  (as `check_usage_penr.py` did); until that gate passes the bench mixture stays PENT. The game notes are
  not regenerated. The usage-pattern pick is unchanged.
- H1 not supported → PENT_RECAL stays; the numbers are published either way.

## Gates (run before the freeze)
- `size_pen_x5.py --window 60 --lead5 --kappa 0.25 --tau 1` without `--inactive-days` vs frozen
  `size_pen_x3.py` with the same options, 2022, 40 games: 2,919 rows, max difference 0 (same for
  `size_pen_x4.py` without `--half-life`).
- 2026 path: `size_pen_x5.py --season 2026 ... --tau 1 --games 40` (no cut) vs the frozen PENT parts: 3,092
  rows, max difference 0.
- `active_table` (the cut) vs an independent count from the raw relief rows, 300 random team-days of 2023
  (10-day rule): 0 mismatches.
- `dry` on 2025: PENX_RECAL 0.151894, PENT_RECAL 0.152040, −0.000147 (95% −0.000225 to −0.000062).
- `predict` written to `published/penx_2026.parquet` (no outcome read).

## Frozen files (md5)
(filled at the freeze)

## AMENDMENTS
(none)
