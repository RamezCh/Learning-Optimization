# Evaluations

Everything that measures the algorithm lives here. The tools the evaluations use stay in `analytics/`
(`testbed.py`, `oracle.py`, `selfplay_markets.py`, `simulation_engine.py`, `data_loader.py`).
The current evaluation is [`EVALUATION.md`](../../EVALUATION.md); the change log is [`ALGORITHM_CHANGES.md`](../../ALGORITHM_CHANGES.md).

| Folder | Algorithm evaluated | Data it was built on | Contents |
| :--- | :--- | :--- | :--- |
| [`reports/`](reports/) | v6.6 – v6.9 | data/v6.5 – v6.8 | Archived evaluation reports and the two parallel reviews |
| [`v6.7/`](v6.7/) | v6.7 – v6.8 | data/v6.6 – v6.7 | Demand-model comparison, reaction rule, situations, simulated classmate rivals (`bot_eval.py`) |
| [`v6.8/`](v6.8/) | v6.9 | data/v6.8 | Sell-out vs oracle, evaluation script for v6.9 |
| [`v6.9/`](v6.9/) | v7.0 – v7.3 | data/v6.9 – v7.1 | Rival forecast, segment model, replay of logged matches, presentation figures (`deck_figures.py`) |
| [`v7.1/`](v7.1/) | v7.2 – v7.3 | data/v7.1 | Follower and mirror scans, scripted rivals, evaluation script for v7.3 |
| [`v7.3/`](v7.3/) | v7.3 live, v7.4 | data/v7.3 (run 3) | Run 3 oracle and replay, cheap-rival floor (v7.4) tests |
| [`v7.4/`](v7.4/) | v7.4 live | data/v7.4 (run 4) | Run 4 oracle, replay of the lower floor vs \$18 |
| [`v7.5/`](v7.5/) | v7.5 | data/v6.9 – v7.4 | Early season-1 fit, learned prior, floor variants, monopoly check, full test bed + seed check |
| [`v7.6/`](v7.6/) | v7.6 (live test) | data/v6.9 – v7.5 | Run 5 summary, monopoly exploitation (joint DP, rival-seats test bed), XGBoost demand model |
| [`v7.7/`](v7.7/) | v7.7, Q-learning | data/v6.9 – v7.5 | Learned monopoly demand, Q-learning agent vs v7.5 |
| [`v8/`](v8/) | v8 (experiment, not deployed) | data/v7, v7.1 | Simplified single-path algorithm vs v7.3 |
| [`presentation/`](presentation/) | v7.3 (called v7 in the slides) | data/v7, v7.1 | Offline DP vs no DP, test bed with/without DP, season-1 replay for the 15-minute presentation |
| [`copier_modes/`](copier_modes/) | v6.5 – v6.6 | data/v6.5 – v6.6 | Test bed against imperfect copiers |

In the presentation the algorithm (`duopoly.py`, v7.3/v7.4) is called **v7** and every earlier version **v6**.
