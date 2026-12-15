# Run 6 (v7.6, v7.7, Q-learning live) and the ML question

Run 6: two tournaments per account, 24 matches each, logs in `data/v7.6`, `data/v7.7`, `data/q-learning`.
DeftDalmatian = v7.6 (joint DP over both players' seats), ProficientCivet = v7.7 (monopoly demand learned from our own
monopoly days), AirborneTody = Q-learning. Run 5 (v7.5, all three accounts) for comparison.

| File | What |
| :--- | :--- |
| `run6/` | Demand fits and oracle (season and day level) for the three run-6 folders |
| `run6_eval.py/.csv` | Revenue / oracle (O1, $1 floor) per account: whole match, season 1, seasons 2-100; monopoly days |
| `nn_compare.py/.csv/.log` | Neural nets vs XGBoost vs our choice model, 9 tournaments, leave one tournament out |
| `duopoly_nofollow.py`, `results/nofollow_*` | v7.7 without the "no low floor against a follower" guard, test bed, matches with a rival median < $25 |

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
