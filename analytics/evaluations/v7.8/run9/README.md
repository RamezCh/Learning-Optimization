# Run 9 (21.12.2026) and v7.8 vs v7.8 + XGBoost over runs 7-9

26 matches per account. Winner of the platform = highest total revenue. Revenue / oracle = O1 with $1 floor.

| Account (version) | Revenue | Oracle | Revenue / oracle | Season 1 |
| :--- | :---: | :---: | :---: | :---: |
| AirborneTody (v7.8x) | $5.32M | $5.57M | 95.5% | 82.8% |
| ProficientCivet (v7.8x) | $5.29M | $5.59M | 94.7% | 86.9% |
| DeftDalmatian (v7.8) | $5.16M | $5.40M | 95.5% | 86.8% |

The XGBoost accounts earned more because their matches offered more (oracle +3%), not because they used them better.
Runs 7-9: v7.8 96.3% (76 matches), v7.8x 95.1% (126), difference -1.2 points, 95% interval -3.0 to +0.9 (bootstrap over
matches). By situation: `live_breakdown.txt`.

## Same matches, same buyers (`same_match.py`, `same_summary.py`)

| Compared with v7.8 | Matches | Change | 95% interval |
| :--- | :---: | :---: | :---: |
| v7.8x (run 9, 100 seasons) | 61 | -0.04% | -0.17 to +0.09 |
| v7.8 told the true sell-out day of every season, two-state DP (run 9, 50 seasons) | 42 | +0.16% | -0.09 to +0.45 |
| Two-state DP alone (run 9, 50 seasons) | 42 | +0.11% | -0.06 to +0.38 |
| **v8.0: monopoly days in the demand fit** (runs 8 + 9, 100 seasons, rival sells out in >= 5 seasons) | 84 | **+0.60%** | +0.06 to +1.39 |
| ... run 9 only / run 8 only | 42 / 42 | +1.15% / +0.19% | +0.01 to +3.05 / +0.03 to +0.46 |
| **v8.1: v8.0 + one-day-delay DP**, rival reacts as in its log (`--react`, REACT_TOP=0.95, 50 seasons) | 36 | **+2.49%** | +0.95 to +4.99 |
| ... rival does not react at all (run 8, never sells out, 50 seasons) | 30 | +0.66% | -0.06 to +1.80 |

A perfect sell-out forecast is worth about +0.2%: no amount of training data can make v7.8x clearly better than v7.8.

## Forecast quality

* More tournaments (`forecast_more_data.*`): Brier error vs the share of past seasons, on run 9: 1 tournament -17%, 5: -22%,
  7: -29%, 10: -30%, 11: -31%. Flat since about 7.
* Correction to the v7.8 README: the "current method" there is the share of past seasons. v7.8 itself uses an estimate of the
  rival's remaining seats, which is worse than that share: Brier 0.078 vs 0.055, XGBoost 0.038 (20 matches, better in 20;
  `forecast_vs_v78.*`). Revenue still does not change, because the DP hardly depends on it (table above).

## Bug: monopoly price stuck too high (v8.0)

Run 9, 4LkEXn (SteelCaracal, constant $16.60, sells out about day 54): $1,470 per season up to season 50, then $380-$910.
Our monopoly price jumped from $19 to $31 and sold nothing for 45 seasons. Reason: days without the rival are left out of
the demand fit, so the fit never saw those zero sales. The test bed reproduces it ($1,465 -> $454 per season); with the
monopoly days in the fit it stays at $1,470. Also 4VNkKV (SteelCaracal) +22%.

## Rivals that answer our price a day later (v8.1)

`reactions.py`: rival price today on its own price yesterday, its day profile and OUR price yesterday. In 36 of 228 matches our
price matters clearly (slope > 0.3, R2 +0.05): 25% of the total gap to the oracle. The oracle keeps the rival's logged
prices fixed, so for these matches the gap overstates what can be won. v7.3-v7.8 plan as if the rival moved on the same day.
v8.1 keeps "the rival price we expect today" as a DP state and never prices above the 98% quantile of our own past prices. The
replay with reaction reproduces live revenue within 3% (26 matches, 50 seasons). If the rival may follow up to its 99.5% price
quantile and we may price up to $100, the gain is +8.9%: optimistic, it extrapolates.
Self-play (`self_play.py`, tested on v8.0 + two-state DP + delay DP): neutral.
