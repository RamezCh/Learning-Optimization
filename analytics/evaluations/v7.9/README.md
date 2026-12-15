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
