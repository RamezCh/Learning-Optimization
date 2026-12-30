# Changelog

One entry per version: what changed and what it was worth. The full write-ups, old versions, evaluation data and figures are
in the git history; the last commit that holds all of them is `5f9a7e7`:

```bash
git show 5f9a7e7:ALGORITHM_CHANGES.md                                  # long version of this file, sections 1-36
git show 5f9a7e7:analytics/experiments/duopoly_v75.py > duopoly_v75.py # any old version
git ls-tree -r --name-only 5f9a7e7 analytics/evaluations               # every evaluation
git show 65ad1f0:experiments/duopoly_v86.py > duopoly_v86.py           # v8.2 to v9.0
git show 1b72d69:experiments/duopoly_v81.py > duopoly_v81.py           # v8.0, v8.1
```

"Oracle" = the revenue of a planner who knows the market's demand and the rival's prices. Up to v7.0 it may price from \$18,
from v7.1 on from \$1. "Test bed" = replay of logged rivals with buyers from the demand model fitted to each match.

## Current

| Version | Where | Change | Result |
| :--- | :--- | :--- | :--- |
| **v8.0** | git history, live in runs 10 and 11 | Days on which the rival is sold out are part of the demand fit. Before, a monopoly price without any sale was never corrected (4LkEXn: \$1,470 per season fell to about \$400) | Test bed on matches with rival sell-outs: +0.6% (84 matches, runs 8-9) and +0.5% (56 new matches, run 10; 8 better, 0 worse). **Live 96.3%** (run 10, 40 matches), no monopoly price stuck too high any more. v6.6 and v6.7 had rejected this, before the willingness to pay was bounded |
| **v8.2** | git history, live in run 11 | v8.0 + planning against rivals that follow our price: first answer the next day and final level estimated from two lags of both prices; the DP may lead the price up, at most 15% above prices already charged; pauses 12 seasons if it earned less than before. No more dry-day discount | **Simulation only, not live yet.** Rebuilt followers, matches not used for tuning (53): +2.7% (+1.0 to +5.0), 26 better, 4 worse, worst -12% (mwznBo). Rivals that do not react (60 matches): +0.04% (-0.10 to +0.24). Against a Poisson + DP rival: about +5% |
| **v9.0** | `duopoly.py`, next live test | v8.9 + a limit for the follower plan: never above 1.3 times what buyers pay, and higher old prices count as that price when the rival's answer is measured | **Simulation only.** Same matches of run 13 (38): +0.7% (+0.1 to +1.5) against v8.9 (7 better, 0 worse), +1.0% (+0.1 to +2.5) against v8.7. 86 random matches of older runs and run 13: +0.4% (-0.2 to +1.0), 20 better, 7 worse, worst -13%. A tighter limit (1.1) loses 0.9%, a looser one (1.6) gives +0.4% on 49 of them (1.3: +0.7%) |
| **v8.9** | git history, live in run 13 | v8.8 + a rival counts as a follower if it keeps 20% of our price change in the end (before: 40%) | **Simulation only.** Against v8.8: random matches +0.15% (+0.04 to +0.28, 68 matches, 7 better, 1 worse; measured with a faster plan check that had no effect), 44 hardest +0.3% (-0.05 to +0.7). Against v8.7: random +0.7% (+0.1 to +1.6), 44 hardest +5.8% (+2.9 to +9.6, partly used to build it) |
| **v8.8** | git history, never live | v8.7 + test seasons: when the data cannot rule out that buyers would pay more (both airlines cheap), up to 4 seasons (plus 1 every 20) use the highest price limit m still allowed, at most 1.5 times the estimate. The seat plan also against followers if worth 30%. The demand fit uses 100 seasons instead of 30 | **Simulation only, not live yet.** Random matches: +0.8% (+0.1 to +2.0, 37 matches of runs 7.8 and 16.12.) and +0.1% (-0.8 to +1.5, 31 matches of runs 10-12). 14 hard matches used to build it: +14.7%. 0.7 s max per call |
| **v8.7** | `experiments/duopoly_v87.py`, live since run 13 | v8.6 + followers that jump: some rivals copy our price but post \$150 or \$5 on some days, which hid their answer. It is now also measured without those days, and counts only with twice the usual evidence | **Simulation only, not live yet.** Seven rivals that jump: +7.3% (+0.8 to +18.4), 6 better, 0 worse (one from run 12, where the problem was found; +46.7% and +23.3% on 4Eg3Ny and gxA3zf of run 11). Normal followers: one match changes (+18.7%, the same one), the others within 2%, worst -0.1%. In the logs it recognises 19 of 360 rivals earlier and loses none |
| **v8.6** | git history, live in run 12 | v8.5 with bug fixes: a known follower is kept when our price does not move at all, plans are recalculated when the demand model is refitted, the seat plan's price grid always contains the best price, no seat plan when the rival cannot sell out | Simulation: same revenue as v8.5 within noise (+0.5%, +0.3%, -0.3% on three sets of followers, 0.0% on other rivals; 136 matches). Kept because the code is correct, not because it earns more |
| **v8.5** | git history, never live | v8.3 + better recognition of rivals that follow our price: slow followers count (their whole answer is tested, not only the first day), 30 seasons of evidence instead of 10, and a known follower is kept while our price does not move | **Simulation only, not live yet.** Followers of run 11 (42 matches, the run in which the problem was found): +10.3% (+4.2 to +18.7), 24 better, 4 worse, worst -3.6%. Followers of run 10 (39 matches): +0.9% (0.0 to +2.2), worst -6.0%. Other rivals of run 11 (37 matches): +1.6% (+0.2 to +3.6), 1 worse |
| v8.4 | `experiments/duopoly_v84.py`, not uploaded | v8.3 + XGBoost forecast of today's price of jumpy rivals: trained in the match every 5 seasons from season 12, used only if the old forecast misses by \$3 or more and XGBoost beats it by 10% on 4 held-out seasons | Simulation, only jumpy rivals: run 10, not used for tuning (18 matches): +0.4% (0.0 to +1.2), 4 better, 1 worse; all 52: +0.25% (0.0 to +0.6). About +0.1% over all matches. 0.8 s max per call |
| **v8.3** | git history, live in runs 11 and 12 | v8.2 + dynamic programme over our seats and the rival's estimated seats: ask more early, the rival sells out sooner, then we are alone. Used from season 3, only if the rival's limited seats are worth at least 3% of our revenue, not against copiers and followers; pauses 12 seasons if it earned less than before. A faster version of v7.6 (0.9 s max per call instead of 3.9 s) that needs no sell-outs first | **Simulation only, not live yet.** `seat_rivals.py`, run 10, not used for tuning (98 matches, 60 seasons): +2.1% (+0.7 to +3.9), 15 better, 7 worse, worst -9%; +34% against HospitableBeaver (\$1), +1.3% without it. If our price did not move the rival's sell-out: -2.7% (6 matches) |
| v8.1 | history | First version of the one-day-delay DP | Live 96.3% (run 10), effect not confirmed live. Same 53 follower matches: +0.7%. Replaced by v8.2 |
| **v8.0x** | `experiments/duopoly_v80x.py`, ProficientCivet | v8.0 + XGBoost forecast of the rival's sell-out | Live 95.2% (run 10), difference within noise; same 56 matches: +0.07% (-0.04 to +0.20) |
| v7.8 | history | Low price floor \$1 instead of \$5, also against rivals that seem to follow us | Test bed: +1.2% on 46 cheap-rival matches, 0.0% on 80 others. Live 96.3% (76 matches) |
| v7.8x | history | v7.8 + XGBoost sell-out forecast | Live 95.1% (126 matches), difference to v7.8 within noise; same matches: -0.04% |

### Tried after v8.8 (29.12.2026)

* Stopping a plan after 3 bad seasons instead of 6: -0.01%, 0 better, 2 worse. Rejected.
* Low test prices when a season sells almost nothing: not built; such seasons in the first 12 cost only 0.02% of our live revenue in 396 matches.

### Rules on and off (28.12.2026, `analytics/rule_study/`)

* Share of the oracle hides something: the oracle keeps the rival's prices fixed. A constant price beat our live revenue by more than 5% in 85 of 278 matches, because the rival
  follows us up or sells out. v8.7 already gets most of it in simulation.
* Perfect knowledge of the market is worth only +0.9% (0.0 to 2.2) in 29 random matches; +4.6% in the 44 hardest. The rest of the gap is the rival's future.
* Without each rule (29 random matches, against v8.7): seat plan -2.6%, follower plan -1.4%, rival price path -1.3%, rival seats -0.9%, \$18 floor -0.6%, rival sell-out -0.5%,
  reaction test -0.4%, slack mode -0.3%, uncertainty -0.2%, cooperation -0.1%, monopoly learning -0.1%, reaction today 0.0%. No rule should go.
* Low floor against cheap rivals: without it +1.4% in one sample (one match), -0.6% in the other: kept.
* Small changes on top of v8.8 (test threshold 5%, no plan check, t 3, 5 seasons of rival prices): together +0.4% (-0.2 to +1.0) on other matches, worst -8.5%: not adopted.

### Still open

Weak in the last tests: markets with less than one buyer per day, StirringWombat (4Vdpso, pvCkoE), 3VQ5EM, 3rfhGw, EsT4tC, 4QFYSj.

### Run 13 (30.12.2026, `data/v8.9 and v8.7`)

* Share of the oracle without own-account matches: v8.7 95.5% (93.8 to 96.8, 78 matches: ProficientCivet 96.0, AirborneTody 94.9), v8.9 93.7% (90.2 to 96.4, 38). Difference -1.7 points
  (-5.4 to +1.5): not significant. On the same matches in simulation v8.9 is +0.3% (-0.6 to +1.6) against v8.7. No error; slowest call 1.58 s (v8.9), 0.96 s (v8.7).
* The test seasons of v8.8/v8.9 worked live: they cost 0.07% of revenue and corrected m upwards (3tV8Sn 36 to 61, 3KCda9 53 to 79).
* New bug, also in v8.7: the limit of the follower plan was 15% above our highest earlier price, so it rose season by season up to \$100. 15 of 116 matches had at least 10 seasons with
  prices far above what buyers pay, among them the three largest losses. In 14 of 17 such matches of runs 11 to 13 the rival's price was not higher (within \$1) when we asked 1.3 times m
  than when we asked about m. Fixed in v9.0: on the logged history of Y7fDGY (m = 56) it asks \$36 to 46 in most seasons, v8.9 asks \$100.
* Test benches: simulated rivals no longer react to prices above 1.2 m.

### Run 12 (28.12.2026, `data/v8.6 and v8.3`)

* Share of the oracle without own-account matches: v8.6 96.8% (95.4 to 98.0, 48 matches: DeftDalmatian 96.6, AirborneTody 97.1), v8.3 97.4% (95.4 to 98.8, 22). Difference -0.6
  points (-2.7 to +1.6): not significant, and the accounts met different markets. No error; slowest call 0.86 s (v8.6), 1.85 s (v8.3).
* Same matches and buyers in simulation, a run not used to build v8.6: followers +4.5% (+1.4 to +8.4, 18 matches, 11 better, 2 worse), other rivals 0.0% (-0.2 to +0.2, 30 matches).
* Follower plan of v8.6: on in about half of the seasons (v8.2 in run 11: 26%). Seasons with the plan against without: 6 of 9 matches better, not randomised.
* 4QtJmU (KickassMoth): \$2,100 per season without the plan, \$3,700 with it, but it started only in season 53: jumps to \$150 and \$5 hid that the rival copies us
  (t value about 0 with them, 31 without). Fixed in v8.7.

### Run 11 (26.12.2026, `data/12-26-2026`)

* Share of the oracle: v8.3 93.9% (91.2 to 96.1), v8.0 93.3% (90.0 to 96.0), v8.2 92.7% (88.6 to 96.0); 38 to 40 matches each, no error, 2.5 s max per call.
  Lower than runs 8-10 because of many markets with 0.5-1 buyer a day (49 of 116). From the market alone 92.9 / 93.1 / 92.9 were expected, so v8.3 is
  one point above, the others on target. No difference between the versions is significant.
* Rival's seats (v8.3), seasons with the plan against without it: the rival sold out in 99% against 8% (BdETCL), 59% against 3% (EsT4tC),
  43% against 5% (3XWUgb), 61% against 28% (ipXHp4). Revenue +78%, +42%, +2%, +21%. Not randomised.
* Followers (v8.2): in 7 matches seasons with the plan earned 33% more on average, better in 6. But it was on in only 26% of the seasons: slow followers
  (12% the next day, over 80% in the end) did not pass the test, and with a steady price the last 10 seasons showed no reaction. Fixed in v8.5.
* Most money is lost in price wars in thin markets: $17-22 with 25-66 seats unsold (FierceDuck, CautiousWaxbill, SuperGoshawk, VersedJackdaw).

### External code review of v8.5 (26.12.2026): bug fixes are in v8.6

Each suggestion was tested in simulation against v8.5 on the same matches and buyers. Nothing gave a reliable gain. The bug fixes are kept in v8.6 anyway, because they are correct and cost nothing.

- **Bug fixes together** (flat price, price grid, plan recalculated after a refit, skip the seat plan when the rival cannot sell out): followers of run 11 +0.5% (-0.3 to +1.8, 42 matches, mostly one match), run 10 +0.3% (0.0 to +0.7, 39), run of 16.12. -0.3% (-0.8 to +0.1, 18), other rivals of run 11 0.0% (-0.3 to +0.4, 37). Only the recalculation changes results at all.
- **Flat price makes us forget a follower:** real, but 11 of 5,046 season checks in the logs of run 11.
- **Price grid cut in `_seat_dp_values`:** real, but only where almost nobody buys (cents per season).
- **Let the plan assume that the rival follows above the prices seen so far:** -0.5% (-3.0 to +1.6), worst match -35%. Rejected. (Simulated rivals stay within their logged prices, so this test is strict.)
- **Cooperation offers at any flat price, below $18 too:** no difference to the bug fixes alone. Rejected.
- **Not tested:** the comparison baseline in the two season audits.

### Does our price move the rival's sell-out? (25.12.2026, `analytics/sellout_response.py`)

* v7.6 was dropped because the rival's sell-out day did not seem to move with our price. That test was too simple: it did not hold the rival's own prices
  fixed. With them, in 186 matches of runs 5-10, the effect is as strong as the demand model says (factor 1.0 to 1.25; 0 = no effect), in every run.
  Placebo with our prices from other seasons: factor 0.
* The rival's sales are 0.92 of what our demand model says (sd 0.06), so its seats can be estimated without waiting for a sell-out.

### Run 10 (23.12.2026, `data/v8/Day 1`, 40 matches per account)

* DeftDalmatian v8.0 \$9.87M (96.3% of the oracle), AirborneTody v8.1 \$9.47M (96.3%), ProficientCivet v8.0x \$9.33M (95.2%).
* Of the remaining gap, 22% is in the 8 matches between our own accounts and 27% in 20 matches with rivals that react to our price
  (FierceDuck, VersedJackdaw, ChirpyPython). The oracle keeps the rival's prices fixed, so not all of this can be won.

### Where the remaining money is (23.12.2026)

* **Demand model**: the choice model with a \$150 bound is right. Fitted on seasons 1-50 and scored on 51-100 of 396 matches, a nested logit, a
  willingness to pay that moves over time and buyer segments are all worse. A curved arrival profile is only slightly better.
* **Knowing everything is worth little** (40 matches, simulation): v8.0 97.5% of the oracle, with the true demand 97.7%, with the rival's price of
  today known 98.2%. A prior learned from 198 markets fits new matches slightly better but did not earn more.
* **Rivals that follow us**: about a quarter of the matches. In 101 of 143 matches with free seats, the seasons with our highest prices earned clearly
  more than those with our lowest (4 earned less). Part of this is the rival's own movement.
* A regression tree on lagged prices predicts the rival's next price no better than yesterday's price for most rivals; it helps for the erratic ones.

## Earlier versions

| Version | Change | Result |
| :--- | :--- | :--- |
| v7.9 | Raise the price while we keep selling out | -0.3% (29 of 78 matches worse): rejected |
| v7.7 | Monopoly demand corrected by our own monopoly days | Live 95.3% and 95.8% |
| v7.6 | DP over our seats and the rival's seats | Live 94.7%, up to 3.9 s per call: dropped |
| Q-learning | Tabular agent, prices relative to the rival | Live 61.1%: dropped |
| v7.5 | Season 1 uses the demand model from day 10 with a typical-market prior; \$5 floor while a cheap rival keeps selling | Season 1 live 89.5% (before: 78-82%), whole match 95.8% |
| v7.4 | Low floor against a cheap rival that keeps selling | Live 93.5% |
| v7.3 | Statistical test whether the rival reacts to our price, replaces hand-made follower rules | Live 95.3% |
| v7.1, v7.2 | Rules for copies of ourselves and undercutting followers | Replaced by v7.3 |
| v7.0 | The DP decides the price, hand rules only before the first fit; \$5 floor in poor markets; estimate of the rival's seats left | Live 94.7% |
| v6.9 | DP plans for the days after the rival sells out; monopoly price no longer capped by hand | Live 96.6% (oracle from \$18) |
| v6.8 | Clears false copier flags, cooperative offer to end price wars | Live 95.0% |
| v6.7 | DP for monopoly days and copiers; willingness to pay bounded at \$150; prices against the spread of the rival forecast | Test bed +2.8% to +6.0%; live 93.1% |
| v6.6 | Rival price forecast (profile + AR(1)), daily price by a nonlinear solver | Live 94.6% |
| v6.5 | Value of a seat from dynamic programming instead of a hand formula | Test bed +10.9%; live 89.7% |
| v6.4 | Demand (choice) model fitted to each match; no seat plan when the market cannot fill the plane | Test bed +24.4% |
| v6.0 - v6.3 | One linear regression for the price, learned target curve, ablation study | Simulation +2% per release |
| v1 - v5 | Hand rules: hold out for a monopoly, target curve, regimes | v1 sold 10% of its seats |

## Tested and rejected (do not try again without a new reason)

| Idea | Result |
| :--- | :--- |
| No \$18 floor at all | -6.1% on cheap-rival matches (v7.5 data), one match -26% |
| Fixed floor \$10 or \$14 instead of \$18 | +0.05% / +0.01%: moves revenue between matches |
| Demand model from day 1 / day 5 of season 1, no rules | Season 1 -3.4% / -0.7% |
| No \$150 bound on the willingness to pay | Prices \$100 for 30 seasons in one match |
| Perfect knowledge of the rival's sell-out day | Only +0.2%: a better sell-out forecast cannot help much |
| XGBoost, LightGBM, random forest or a neural net as demand model | Predict worse than the choice model ([`analytics/ml/README.md`](analytics/ml/README.md)) |
