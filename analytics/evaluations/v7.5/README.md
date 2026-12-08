# v7.5: season 1, the prior and the floor (after the presentation feedback)

Feedback: improve the first 50 days of season 1 (maybe without rules, using the demand model earlier), fix the floor,
and look at monopoly (the 1% match).

| File | What |
| :--- | :--- |
| `early_fit_check.py/.csv` | Real season-1 sales: fit on days 1..t-1 (t = 10, 20, 30), predict days t..49. Old prior vs a prior learned from the other tournaments (leave one out) |
| `monopoly_check.py/.csv` | Real monopoly days (rival sold out): demand model fitted on duopoly days vs scaled model vs a separate regression on monopoly days |
| `build_loo_variants.py` | Test copies of `duopoly.py` whose season-1 prior is learned from the other four tournaments only |
| `seed_check.py` | Matches that moved > 3%: seeds 2 and 3 |
| `results/s1_*.csv` | Test bed, season 1 only, 5 seeds: fit from day 10 / 20 / 30, prior-only from day 1 (`p0`) |
| `results/s1eb_*.csv` | Same, day-10 fit with the learned prior |
| `results/s1d_*.csv` | Same, final v7.5 |
| `results/floor_*.csv` | Floors, 40 seasons, matches with rival median < $24: `f0` = $5 whenever the rival keeps selling, `f1`/`f3` = rival's price - $1 / - $3 |
| `results/f0other_*.csv` | `f0` on all other matches |
| `results/fullc_*.csv/.log` | Full test bed, 100 seasons, all 198 matches: v7.4 vs v7.5 (without the season-1 floor guard, see below) |
| `results/seeds.csv`, `volatile.csv` | Seed check of the 34 matches that moved > 3% |

## Findings

* **1% match (data/v7.3 EJ6jeo)**: the rival priced $0.50 and had seats on all 10,000 days: no monopoly ever happened.
  Monopoly days are 2.8% of DeftDalmatian's revenue (15 of 58 matches). On 26 matches with >= 100 monopoly days the
  demand model with the rival removed predicts 34% too many sales (median match +14%); scaled (s ~ 0.89) +3.6%; a separate
  Poisson regression on monopoly days +1.9% and the lowest deviance. "Double the demand" would overshoot further.
* **Season 1**: the old prior (0.35 buyers/day, m $35) predicts 87% too few sales on real season-1 days; a day-10 fit 42% too
  few. A prior from the other tournaments' fitted markets (n ~ 1 buyer/day): 5% too few. Test bed season 1: fit from day 10
  +12.8%, day 20 +11.4%, day 30 +9.0%, prior only from day 1 +7.4% (worst match -55%). Final v7.5: +12.1%.
* **Floor**: a floor that follows the rival's price lost 3-8% (worst match -80%): the best price there is far below the
  rival's. $5 whenever the rival keeps selling: +7.9 / +1.5 / +0.4% on cheap-rival matches (v7.4 / v7.3 / v7.1 data),
  -0.26 / 0.00% on the others.
* **Full test bed** (v7.5 without the season-1 floor guard vs v7.4, 1 seed): +0.18% over 198 matches (65 better, 25 worse);
  +0.31% without matches against our own accounts, +0.29% on DeftDalmatian's 58. The test bed is path dependent: in
  fragile matches a small change in season 1 moves 100-season revenue by +-10% between seeds. Of 34 matches that moved
  > 3%, 21 gained in all three seeds (+2% to +17%), 2 lost in all three (data/v7 3Jikgy -4.5%: rival at $20, we sold well
  at $18; data/v7.4 4AarLD -3.0%), the rest changed sign between seeds.
* **Season-1 floor guard**: with fits from day 10 a zero-demand season flipped between $18 and $5 after each refit; in season 1
  the low floor from the fitted m now waits for day 50 (as before v7.5). Season-1 test bed with the guard: +12.1% (without: +12.8%).

The scripts read `analytics/demand_fits_<data>.json`, which `analytics/testbed.py` writes (not tracked).
