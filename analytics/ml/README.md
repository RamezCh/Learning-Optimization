# Machine learning studies

Two questions. The scripts write to `results/`; feature tables are cached in `analytics/out/`.

## 1. Can ML predict our daily sales better than the choice model? No

D2 = share of the error of "always the average" removed (Poisson deviance; higher is better). Leave one tournament out,
mean over the held-out tournaments, seasons 51-100. The choice model is fitted to each match's own seasons 1-50.

| Model | 6 tournaments | 9 tournaments | Season 1, days 10-49 (6 tournaments) |
| :--- | :---: | :---: | :---: |
| **Choice model (what `duopoly.py` uses)** | **0.243** | **0.273** | **0.358** |
| XGBoost | 0.222 | 0.237 | 0.348 |
| LightGBM | 0.222 | | 0.347 |
| Random forest | 0.215 | | 0.346 |
| Neural net (2 x 64) | | 0.227 | |
| Neural net that outputs the choice model's parameters | | 0.224 | |
| Poisson regression | 0.190 | | 0.232 |

* Grid search barely matters: all XGBoost settings lie between 0.230 and 0.235.
* The choice model wins because it is fitted per match and has the price response built in.
* Limit of our data: we only see sales at prices we chose. On the Q-learning tournament, where prices varied a lot, the choice
  model reaches 0.469 and XGBoost 0.32.

| Script | Result files |
| :--- | :--- |
| `demand_xgboost.py`: features, k-means market groups, grid search, evaluation | `xgb_grid.csv`, `xgb_eval.csv`, `xgb_importance.csv` |
| `demand_compare_ml.py`: Poisson regression, random forest, XGBoost, LightGBM | `ml_compare.csv`, `ml_grid.csv` |
| `demand_neural_net.py`: two neural nets (JAX) | `nn_compare.csv` |
| `demand_price_response.py`: what XGBoost learned about price | printed |

## 2. Can ML predict when the rival sells out? Yes, but it is worth little

XGBoost classifier: does the rival still have seats on day d, given what is known on the morning of day t? The rival's prices and
sell-outs are visible whatever we charge, so our own prices do not limit this data.

* 10 held-out tournaments: Brier error 18% below the share of past seasons, better in 8 of 10 (`rival_sellout_eval.csv`).
* Runs 8 and 9, never in training: error -31% on run 9 with 11 tournaments of training data, -17% with one; flat since about 7
  (`rival_sellout_more_data.csv`).
* Against v7.8's own estimate (the rival's remaining seats): Brier 0.038 vs 0.078 (20 matches).
* Revenue: -0.04% on the same matches. Even the true sell-out day of every season would add only about 0.2%.

| File | |
| :--- | :--- |
| `rival_sellout_ml.py` | Feature code, used for training and inside the uploaded file |
| `rival_sellout_train.py` | Grid search and evaluation; `--save analytics/ml/rival_sellout_model.json` trains the final model |
| `rival_sellout_more_data.py` | Does it get better with more tournaments? |
| `rival_sellout_model.json`, `embed_model.py` | The model, and the script that puts it into `experiments/duopoly_v80x.py` |

Needs `xgboost` (3.0.5 on the platform), `lightgbm`, `scikit-learn`, `jax` and `optax`. The demand scripts need the fitted demand
of every tournament first: `python analytics/evaluate_run.py v6.9 v7 ...`.
