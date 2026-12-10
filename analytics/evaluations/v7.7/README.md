# v7.7: learned monopoly demand; Q-learning experiment

## Monopoly correction (lecture W9 "exploit competitor out of stock")

The lecture fits a separate price-demand regression on days the competitor is out of stock. v7.7 does the same online,
as a correction of the choice model: real monopoly sales / the model's monopoly forecast, shrunk to 1 by 30 seats of prior
evidence, in [0.5, 1.5]; used in the monopoly DP and in the DP's expectation of later monopoly days. (The lecture keeps
only days with sales, `demand > 0`; that inflates demand at high prices, so all monopoly days count here.)

| Test (50 seasons, 30 matches where the rival sells out in >= 20% of seasons) | v7.7 vs v7.5 |
| :--- | :--- |
| Monopoly demand 0.89x the model (as measured, `MONO_TRUE=0.89`), `results/m089_*` | +0.22 / +0.01 / 0.00 / +0.48 / +0.44 / +0.05% (data/v6.9, v7, v7.1, v7.3, v7.4, v7.5), worst match -0.5% |
| Model right (`MONO_TRUE=1.0`), `results/m100_*` | -0.07% (v7.3), +0.11% (v7.4) |

With the DP over the rival's seats (v7.6), the correction lowered the gains slightly in the rival-seats test bed with
monopoly demand at 0.89x (`results/j089_*`: e.g. data/v7 +37.7% -> +37.2%, data/v6.9 +15.2% -> +14.1%, data/v7.5 -1.2% -> -1.0%),
so the live test on DeftDalmatian keeps v7.6 as uploaded (`duopoly_v76m_not_deployed.py` is the combined version).

## Q-learning (analytics/experiments/duopoly_ql.py)

Tabular Q-learning after the article "Dynamic Pricing with Reinforcement Learning from Scratch: Q-Learning", adapted to
seats and a deadline. State: 10-day block x seats vs a straight-line plan (5) x rival selling or not; action: our price as
a multiple of the rival's last price (0.6x-1.5x); epsilon-greedy with decay; experience replay of the last 5 seasons.

| Test bed data/v7.5 (36 matches, 100 seasons) | vs v7.5 |
| :--- | :--- |
| First version (13 absolute prices, rival price in the state), `results/ql_v7.5.csv` | -33.9% (0 better / 36 worse) |
| Final version (prices relative to the rival), `results/ql2_v7.5.csv` | **-24.2%** (0 / 36, worst -58%) |
| Learning curve, 8 matches | 70% of v7.5 in seasons 1-10, 75% in 11-30, 77% in 31-100 |

Model-free learning needs far more than 100 seasons x 100 days; the choice model + DP (model-based) learns the same
Bellman problem from the demand model instead of by trial. Expect about a quarter less revenue on the account that runs it.
