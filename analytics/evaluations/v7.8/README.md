# Run 6 (v7.6, v7.7, Q-learning live) and the ML question

Run 6: two tournaments per account, 24 matches each, logs in `data/v7.6`, `data/v7.7`, `data/q-learning`.
DeftDalmatian = v7.6 (joint DP over both players' seats), ProficientCivet = v7.7 (monopoly demand learned from our own
monopoly days), AirborneTody = Q-learning. Run 5 (v7.5, all three accounts) for comparison.

| File | What |
| :--- | :--- |
| `run6/` | Demand fits and oracle (season and day level) for the three run-6 folders |
| `run6_eval.py/.csv` | Revenue / oracle (O1, $1 floor) per account: whole match, season 1, seasons 2-100; monopoly days |
| `nn_compare.py/.csv/.log` | Neural nets vs XGBoost vs our choice model, 9 tournaments, leave one tournament out |
| `results/nofollow_*` | v7.7 without the "no low floor against a follower" guard, test bed, matches with a rival median < $25 |
| `results/floor_*`, `results/other_*`, `results/seeds_*` | v7.8 candidates on cheap-rival matches (CSV columns: `duopoly_floor1.py` = v7.8, `duopoly_nofloor.py` = `duopoly_v78_nofloor_rejected.py`), v7.8 on the other matches, seeds 1-3 for the matches that moved most |
| `rival_soldout_xgb.py/.log`, `rival_soldout_eval.csv`, `rival_soldout_grid.csv`, `rival_soldout_importance.csv` | XGBoost forecast of the rival's sell-out (feature code: `analytics/experiments/rival_sellout_ml.py`) |
| `rival_sellout_model_testbed.json`, `results/ml_*` | The same model trained without v7.5-v7.7, in `analytics/experiments/duopoly_v78x.py` on the test bed (v7.8 vs v7.8x) |
| `build_v78x.py` | Builds `analytics/experiments/duopoly_v78x.py` from `duopoly.py` |

## Live results (revenue / oracle)

| Version (account) | Matches | Whole match | Season 1 | Seasons with 20-49 monopoly days | 50+ monopoly days | Our price - oracle's on monopoly days |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| v7.5 (DeftDalmatian, run 5) | 12 | 92.2% | 88.9% | 86.8% | 82.9% | +$3.30 |
| v7.6 (DeftDalmatian) | 48 | 94.7% | 86.4% | 90.7% | 98.6% | -$0.25 |
| v7.7 (ProficientCivet) | 48 | 95.3% | 88.0% | 95.2% | 99.3% | +$0.09 |
| Q-learning (AirborneTody) | 48 | 61.1% | 42.8% | | | -$34.5 |

* Monopoly: fixed. Before, we priced ~$3 above the oracle once the rival sold out; now the gap is 0. Monopoly days
  were 24% of v7.7's revenue (11% of its days).
* Season 1 is 2.5% of the remaining gap to the oracle; seasons 11-100 are 83%. The worst 3 matches per account are
  35-40% of the gap: rivals priced below our $18 floor that never sell out (RealLion $13.5, IndigoJackal $9) and a
  $1 rival that sells out (HospitableBeaver).
* v7.6 needed up to 3.9 s for one call (5 s limit); v7.7 at most 0.29 s.

## Neural nets (seasons 51-100, D2 = Poisson deviance explained, mean of 9 held-out tournaments)

| Choice model (per match) | XGBoost | Neural net (MLP 64x64, Poisson loss) | Neural choice model |
| :---: | :---: | :---: | :---: |
| **0.273** | 0.237 | 0.227 | 0.224 |

The choice model wins on all 9 tournaments. On the Q-learning tournament it reaches 0.469 (XGBoost 0.32): Q-learning
tried many prices in every match, so each match's own fit sees the full price response.

## Floor guard (test bed, 1 seed, 72 matches with a cheap rival)

Without the follower guard: +0.17 / +0.00 / +0.34 / +0.55 / +1.21% (v7.3 / v7.4 / v7.5 / v7.6 / v7.7 data), 12 matches
better, 3 worse (worst -1.5%), nKY8Nk +31%. The test bed replays logged rival prices, so a rival that would follow us
down to $5 cannot do so here: an upper bound.

## v7.8: cheap rivals (in `duopoly.py`)

Low floor $1 instead of $5, and no "rival follows us" guard on the low floor; the $18 floor stays elsewhere.

| Test bed (1 seed) | v7.5 data | v7.6 data | v7.7 data | All |
| :--- | :---: | :---: | :---: | :---: |
| 46 matches with a rival median < $25 | +0.30% | +0.47% | +3.04% | +1.20% (+$48k) |
| 80 other matches | +0.01% | -0.02% | -0.03% | -0.02% (-$5k) |

3 seeds: 3M3ysh (rival at $1 that sells out) +31%, nKY8Nk (rival at $9) +31%; losses 3EXkBj -10%, dXDYLs -10% (near-dead
markets, ~$5k per match over 100 seasons), 4K9dPw -2.4%. No fixed floor at all (`duopoly_v78_nofloor_rejected.py`):
-6.1% on the v7.5 cheap-rival matches (CWegig -26%).

## v7.8x: XGBoost forecast of the rival's sell-out (`analytics/experiments/duopoly_v78x.py`)

Target: rival still has seats on day d, given it has seats on day t (t = 1, 11, ..., 81; d = t+10, ..., 100), from what is
known on the morning of day t (last 10 seasons of the match, this season up to yesterday). 807k rows, 9 tournaments.
Grid search (GroupKFold by tournament): depth 3, eta 0.05, min_child_weight 50, 286 trees.

| Held-out tournament (9) | Baseline: share of past seasons | XGBoost |
| :--- | :---: | :---: |
| Brier score (weighted) | 0.0139 | 0.0122 (-12%) |
| Log loss (weighted) | 0.061 | 0.042 |
| Better in | | Brier 7 of 9, log loss 8 of 9; v7.6 -27%, v7.7 -23% Brier |

Most gain: the baseline share (52%) and the share on day d (35%); then the rival's recent sell-out days, how often we were
cheaper, the rival's price vs its usual price.

In the DP (model trained without v7.5-v7.7, 69 matches where the rival sold out in >= 10 seasons): -0.04% / +0.11% / +0.03%
(v7.5 / v7.6 / v7.7 data), worst match -1.5%, we sell out slightly more often. A better forecast changes revenue little:
the DP's own inventory estimate already captured most of it. Live test on AirborneTody (upload `duopoly_v78x.py` as
`duopoly.py` with `rival_sellout_ml.py` and `rival_sellout_model.py`, the model as text in case only .py files are accepted). 2.4 ms per call instead of 1.6 ms.
