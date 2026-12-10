# v7.6 (live test on DeftDalmatian), monopoly exploitation and XGBoost

## Run 5 (`data/v7.5`, v7.5 live) — files in `../v7.5/run5/`

| | Run 3 (v7.3) | Run 4 (v7.4) | Run 5 (v7.5) |
| :--- | :---: | :---: | :---: |
| All accounts, % of oracle | 95.3% | 93.5% | **95.8%** |
| All accounts, season 1 | 82% | 78% | **89.5%** |
| DeftDalmatian, % of oracle | 95.6% | 96.1% | 93.7% |
| DeftDalmatian, season 1 | 85% | 71% | **89.1%** |

Own-account matches left out; no errors, slowest call 0.5 s. DeftDalmatian's low matches: 3CHxtS 67% (rival's price swings;
against its usual prices we beat the oracle, $83k vs $69k) and CWegig 81% (rival at $1 sells out by day ~51; 99% of our
revenue on monopoly days, where we priced $47 vs the oracle's $42 and left 16 seats a season unsold).

## Monopoly exploitation

| File | What |
| :--- | :--- |
| `monopoly_sim.py/.csv` | Simulator with the rival's seats: DP over our seats only vs DP over (our seats, rival seats), 84 matches where the rival sells out in >= 20% of seasons |
| `monopoly_sim_true089.csv` | Same for the 25 matches that gained > 1%, with true monopoly demand 0.89x the model (as measured on real data) |
| `sellout_response.csv` | Real data: does the rival sell out earlier when we price higher? |
| `results/endo_*.csv` | Test bed with simulated rival seats (`RIVAL_SEATS=1 analytics/testbed.py`), v7.5 vs v7.6, 50 seasons, 38 matches |
| `results/exo_*.csv` | Normal test bed (sell-out days replayed from the logs), v7.5 vs v7.6, 6 matches |
| `timing_check.py` | Call times of v7.6 |

* Prices on monopoly days already match the oracle (median difference $0): little to gain there.
* Planning with the rival's seats: simulator +4.1% on 84 matches (never below -0.15%), +9.9% on the 25 gainers even with
  monopoly demand 12% below the model. Test bed with simulated rival seats: **+5.0%** on 35 matches (21 better, 1 worse,
  worst -1.4%); v7.5 data 3 matches -0.35%. Normal test bed: **-12% to -24%** in all 6 matches.
* Real data (82 matches with >= 20 sell-out seasons): the model says +$1 on our price brings the rival's sell-out 2.4 days
  forward; observed +0.08 days. So the gain rests on an assumption the past data do not support -> live test on
  DeftDalmatian (`analytics/experiments/duopoly_v76.py`), v7.5 on the other two accounts. Measure: the rival's sell-out
  day before vs after the joint DP switches on in the same match, and % of oracle in those matches.
* Speed: mean 0.016 s per call, max 1.5 s (limits 0.2 s mean / 5 s max).

## XGBoost demand model

| File | What |
| :--- | :--- |
| `xgb_demand.py` | Features, grid search (`xgb_grid.csv`), leave-one-tournament-out evaluation (`xgb_eval.csv`), importance (`xgb_importance.csv`) |
| `xgb_stage2.py` | Season-1 cold start (`xgb_season1.csv`) and hybrid on top of the choice model (`xgb_hybrid.csv`) |
| `xgb_season1_fair.py` | Season 1: XGBoost on prices only; choice model refitted every 5 days as v7.5 does |

Score: D2 = 1 - Poisson deviance / deviance of the mean (share of error removed vs "always guess the average").

* Grid (max_depth 3/5/7 x eta 0.05/0.15 x min_child_weight 1/20, folds by tournament, early stopping): best depth 5,
  eta 0.05, min_child_weight 20, 473 trees; all 12 settings within 0.230-0.235.
* Importance: market's past sales per day 32%, last season's total 16%, price ratio to the rival 11%.
* Seasons 51-100: XGBoost 0.15-0.33 vs choice model fitted on seasons 1-50 0.17-0.35 (better in every tournament);
  XGBoost on top of the choice model: +0.001.
* Season 1, days 10-49: XGBoost on prices only 0.18 vs choice model fitted on days 1-9 0.21; XGBoost with this season's
  sales 0.36 vs choice model refitted every 5 days 0.37.
