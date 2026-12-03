# v8 experiment: simplified algorithm (not deployed)

`analytics/experiments/duopoly_v8.py` is a rewrite of the pricing algorithm with one pricing path
(548 lines vs 1,820 for v7.3 in `duopoly.py`):

1. Dead code removed (MLR regression, regimes, SPRT, booking curve, guards, clearance, breaker,
   $58 hold, $25 clamp, revenue-max/sizing branch, copier branch, LAD reaction, dry-day cut).
2. One pricing path: choice-model demand fit -> DP over days x seats -> today's price.
3. Demand model from day 1: Poisson MLE with a prior (median of 841 market fits:
   n 1.07, m $46.4, b 0.264, k 0.64; prior weights from the robust spread of those fits).
4. Copiers / followers: least squares of the rival's day-to-day price change on our previous
   day's change (a correlation of changes, not levels, so shared day-of-season trends do not count).
   Accepted when R^2 >= 0.8 and slope in [0.3, 1.5]; then the DP prices with the rival's response.
5. No cooperation offers.
6. Exploration: if our price hardly moved last season (sd < $1.50), one day a week $8 higher.

## Results vs v7.3 (same harnesses, same markets)

| Test | v7.3 | v8 | change |
|---|---:|---:|---:|
| Test bed, logged v7.1 rivals (21 matches) | $3,064,898 | $3,023,277 | -1.4% (worst match -30%) |
| Self-play, two copies, 5 markets (mean revenue / season) | 2,437 | 2,156 | -11.5% |
| vs undercutting bot, 4 markets | 2,702 | 2,791 | +3.3% |

With a lower prior price sensitivity (b 0.165, `prior_b0165/`): test bed +0.8% but worst match -26%,
self-play -13%.

Where v8 loses:
- Season 1 against a rival dumping at $2 (JF8QbF, XPwnMb): the prior logit says the best reply
  is about 1/b, so v8 sits at the $18 floor; v7.3's $58 hold earned about twice as much there.
  The gap closes after about 10 seasons.
- Two copies of v8 each best-respond to the other's yesterday price and slide to the floor
  ($18-22); v7.3 copies stay at $29-37 thanks to the cooperation offers and the $25 clamp.

Decision: keep v7.3 deployed. The simpler path matches v7.3 only after the model has data and the rival
does not mirror us; the removed hand rules are worth their complexity in those two cases.
