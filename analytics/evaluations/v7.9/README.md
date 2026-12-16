# Lower fixed floor ($10 / $14 instead of $18) and the headroom for a sell-out / demand-range model

`duopoly_floor10.py`, `duopoly_floor14.py` = v7.8 with `UNCONSTRAINED_FLOOR` 10 / 14. Test bed, all matches of
v7.5 / v7.6 / v7.7 data, first 50 seasons, 1 seed (`results/floor_*`):

| Floor | v7.5 data | v7.6 data | v7.7 data | All 126 matches | Matches >1% better / worse |
| :--- | :---: | :---: | :---: | :---: | :---: |
| $10 | -0.18% | +0.09% | +0.18% | +0.05% | 19 / 10 |
| $14 | -0.02% | -0.03% | +0.06% | +0.01% | 15 / 16 |

Not adopted: a lower fixed floor moves revenue between matches (f8dNFA +25%, 4TJ5Pa +20%; mMd4BE -10%, Mw3y6g -7.5%,
32iiJ2 -6.8%). On f8dNFA both versions use the $1 low floor on almost every day (fitted m $13.6, true $13.8), so its
gain comes from the other places the $18 constant is used (price-war detection, the rival's price range), not the floor.

Headroom (run 6, oracle gap by season type, v7.7): seasons where the rival never sold out 3.1% of the oracle (66% of the
gap), sold out with < 20 monopoly days 0.5%, sold out with 20+ monopoly days 1.1%. A perfect forecast of demand and of
the rival's sell-out could add at most ~1.6% (the oracle knows both); seasons without a sell-out hold the larger part.

## v7.9 price probe (`duopoly_v79.py`, also `analytics/experiments/duopoly_v79.py`): not deployed

Idea (run 7, 4JhPdc): when we sell every seat in most seasons, add $2 per season to the duopoly price (up to +$30), step
back by $4 and pause 10 seasons when a season does not sell out and earns < 97% of the seasons before the probe.

| Trigger | Run-7 data (78 matches, 50 seasons) |
| :--- | :--- |
| Sold out in 4 of the last 5 seasons | -0.34%, 1 better / 29 worse (worst -4.4%); 4JhPdc +12.9% (`results/probe_16_12_2026.*`) |
| ... and fitted willingness to pay >= $120 (near the $150 bound) | +0.00%; fires only in 4JhPdc, +0.08% (`results/probeM_16_12_2026.*`) |

On 4JhPdc the algorithm's own fit puts the willingness to pay at $75-$89, not at the bound; the offline fit's $1,179
(and with it the test bed's buyers and the oracle's $100) comes from one season-long price level (~$81) that cannot
separate the price level from the market size. Live, sales per day fall from 0.70 at the rival's price to 0.42 when we
are $10+ above it, so buyers there do react to price. The test bed's +12.9% for the first trigger rests on the $1,179.

## Rival sell-out model retrained with run 7 (10 tournaments)

Leave one tournament out, same features and settings (`../v7.8/rival_soldout_xgb_10t.log`, `../v7.8/rival_soldout_eval.csv`;
9-tournament results kept as `rival_soldout_eval_9t.csv`): Brier 0.0136 -> 0.0111 (-18%), better in 8 of 10; on run 7
itself (held out) -34%. Model in `analytics/experiments/rival_sellout_model.json/.py`, one-file upload rebuilt.
