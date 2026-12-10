# Season 1 without rules (professor's feedback)

Question: can season 1 use the demand model from day 1 (typical-market prior, refit as sales come in) instead of
the v7.7 rules for days 1-9?

- d1.py: v7.7, DP from day 1, starts from LOGIT_PRIOR_S1, first refit from day 2.
- d5.py: v7.7, first fit on day 5.
- Base: v7.7 (first fit on day 10, refit every 5 days).

Test bed, season 1 only, 5 seeds, 234 matches over v6.9-v7.5 (s1_*.csv):

| Variant | Season-1 revenue vs v7.7 | Matches >2% worse | Worst match |
|---|---|---|---|
| Model from day 1 | -3.4% | 94 | -57% |
| Model from day 5 | -0.7% | 43 | -39% |

Fewer than ~10 days of sales do not pin down the market size, and early mistakes (selling out too cheaply on a big
market, or holding seats on a small one) cost more than the rules do. v7.7 keeps the day-10 start.
