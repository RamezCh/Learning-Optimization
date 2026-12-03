# Evaluation of the current algorithm (`duopoly.py` v7.0)

> **This file always describes the current `duopoly.py`.** Part A covers v7.0: what the latest tournament (`data/v6.9`: 3 files, 60 matches × 100 seasons, all played by v6.9) showed, what changed, and how v7.0 compares with v6.9 in every check. Part B keeps the v6.9 evaluation on `data/v6.8`, and Part C the v6.8 evaluation on `data/v6.7` (210 matches). Their findings still hold. Part C's section numbers are used for the method (oracle, test bed, self-play, ablation, situations, reaction rule).
>
> Archives: [`EVALUATION_v6.9.md`](analytics/evaluations/reports/EVALUATION_v6.9.md), [`EVALUATION_v6.8.md`](analytics/evaluations/reports/EVALUATION_v6.8.md), [`EVALUATION_v6.7.md`](analytics/evaluations/reports/EVALUATION_v6.7.md). History: [`ALGORITHM_CHANGES.md`](ALGORITHM_CHANGES.md) §27. Scripts and result tables: `analytics/evaluations/v6.9/`.

# Part A — v7.0

## A1. Summary

| Question | Answer |
| :--- | :--- |
| How did v6.9 do? | It earned **96.6%** of the perfect-information DP and 102% of the fair DP over 60 matches × 100 seasons. It sold out in 31% of seasons, left 33 seats unsold per season, and was out of seats on only 0.77% of season-days. Selling out too early is solved. |
| Where is the rest? | It is concentrated: the 10 weakest matches hold 67% of the gap to the perfect-information DP. Two patterns stand out. **(1) Hand rules overrode the DP:** the \$58 hold against an \$18 dumper and the \$25 clamp held prices the DP had not chosen, for whole seasons. **(2) Dead markets at our \$18 floor:** in data/v6.7–v6.9, 32 of 300 match-files sold fewer than 3 seats a season at \$18 while the rival sold at \$0.50–\$15. Unsold seats are worth \$0, and the game has no minimum price; the \$18 floor is ours. |
| What changed in v7.0? | (a) The \$58 dumper hold applies only before the demand model is fitted, and the \$25 clamp no longer lifts the DP's price. (b) In markets whose fitted willingness to pay is below \$25, the floor is \$5 instead of \$18, unless the rival follows our price down. (c) The DP estimates the **rival's remaining seats** from the choice model, calibrated on the rival's past sell-out days, and uses that instead of the historical sell-out share. |
| Result | Better than v6.9 in every test-bed check except copier matches (flat): **+1.46%** on data/v6.9 (100 seasons; **+0.74%** without the 10 near-dead markets), +0.45% on data/v6.8, **+0.92%** on data/v6.7 days 3–4, **+1.05%** on data/v6.7, +0.83% on v6.6, +0.58% on v6.5, **+1.08%** on 206 unseen v6.4 matches, +0.8% against imperfect copiers. Self-play: **+2.1%** (interval includes 0). Head to head with v6.9: even. Simulated classmate rivals **+0.66%**; simulated rivals in low-price markets +23% (test-bed caveat applies). |
| Speed | 2.0 ms per call on average, 16 ms p99, at most 0.038 s (limits 0.2 s / 5 s). |
| Tested and not adopted | A segment demand model with hard caps at \$50/\$85/\$150 (worse in 93 of 152 matches), a random-forest rival forecast (small gain at 7–20 days ahead, none for tomorrow), a learned demand prior across matches, an earlier first fit, a daily DP rebuild, a \$10 floor, and a \$20 threshold for the low floor (A4). |
| Main caveat | The test bed uses the fitted choice model, whose demand falls off smoothly with price. Real buyers have hard willingness-to-pay caps. In near-dead markets the test bed is unreliable (N8Masp: test bed \$20,080 for v6.9, real \$1,458), so the low-floor gains there are not trusted; we quote the result without them. |

## A2. What data/v6.9 showed

![](imgs/v70_by_market.png)

| data/v6.9, 60 matches × 100 seasons | v6.9 (logs) |
| :--- | :---: |
| Revenue / perfect-information DP | 96.6% |
| Revenue / fair DP (rival on its typical path) | 102% |
| Fair DP / perfect-information DP | 94.7% |
| Seasons sold out | 31% |
| Unsold seats per season | 33 |
| Season-days out of seats | 0.77% |
| Oracle with a \$1 floor instead of \$18 | +2.2% over the \$18 oracle |
| Share of the gap in the 10 weakest matches | 67% |
| Season 1 (learning) | 7% of the gap, at 78% efficiency |

Three findings followed from looking at the weakest matches day by day (`analytics/evaluations/v6.9/sellout.py`, `analytics/oracle.py`):

- **Hand rules overrode the DP.** Against a rival at \$18–\$19.50 the \$58 hold kept running after the demand model was fitted, in markets where nobody pays \$58. In hZbibw the DP chose prices below \$25 and the clamp lifted them to \$25. Both rules are older than the DP (added in v6.5) and were never switched off for it.
- **Dead markets.** 32 of 300 match-files in data/v6.7–v6.9 sold fewer than 3 seats a season at our \$18 floor while the rival sold at \$0.50–\$15. The oracle with a \$1 floor earns 2.2% more, almost all in these markets.
- **The rival's sell-out.** v6.9 used the share of past seasons in which the rival was still selling on each day. That is the same for every season. In a season where we price high the rival sells out sooner, and in one where we price low later. The DP should know this.

## A3. The three changes

**a. The DP decides.** The \$58 dumper hold now applies only before the first fit of the demand model (season 1, before day 50). After that the DP prices against a dumper like against any rival. The \$25 clamp no longer lifts the DP's price; the DP already searches \$18–\$100.

**b. Low floor.** If the fitted willingness to pay $m$ is below \$25 (`LOW_FLOOR_M`), the DP, the daily price search and the dry-day discount go down to \$5 (`LOW_FLOOR`) instead of \$18. Before the first fit the floor stays \$18. It also stays \$18 against a rival whose reaction model says it follows our price (the test of the v6.8 cooperative offer, `LOW_FLOOR_NO_FOLLOWER`). Simulated rivals that follow showed why: in 46KznR v7.0 went to \$7, the rival followed from \$16 to \$2–\$4, and our revenue fell 63% vs v6.9. With the follower rule the loss there is 15%, and the total over 41 low-price simulated rivals rises from +22.6% to +23.4%. Against logged rivals the rule changes nothing (identical revenue on data/v6.9 and data/v6.7).

| Floor / threshold (20 seasons) | data/v6.9 | data/v6.7 (sample) | Worst match |
| :--- | :---: | :---: | :---: |
| **\$5 / \$25 (adopted)** | **+1.40%** | **+0.95%** | −9.5% (n54gfL) |
| \$10 / \$25 | +1.30% | +0.90% | −9.5% |
| \$5 / \$20 | +1.30% | +0.64% | −6.8% (v6.7) |

The \$20 threshold removes the n54gfL loss but costs 0.3 points on data/v6.7. n54gfL's fitted $m$ is just under \$25: the low floor applies, and there the lower prices do not pay (−4.9% over 100 seasons).

**c. The rival's remaining seats.** Every day the rival's expected sales come from our choice model with the roles swapped:
$$\lambda^{\text{rival}}_d = n e^{k\tau_d} \frac{e^{b(m-r_d)}}{1 + e^{b(m-p_d)} + e^{b(m-r_d)}}.$$
The sum so far is compared with the rival's real sell-out days in past seasons: if the rival sold out on day $d$, its 80 seats divided by our expected sum up to $d$ is a calibration ratio $\rho$ (median of the last 10, clipped to [0.3, 3]; capped by the seasons in which it did not sell out). Then
$$P(\text{rival still selling on day } d) = \frac{F_{\text{Pois}}(79;\ \text{past} + \rho \cdot \text{expected sales until } d)}{F_{\text{Pois}}(79;\ \text{past})}.$$
It uses the forecast rival path and our own current price, so a high price of ours makes the rival sell out sooner in the DP. It replaces the historical share once the rival has sold out in 2 seasons.

**What each part adds** (test bed, 20 seasons, vs v6.9):

| Step | data/v6.9 | data/v6.8 | data/v6.7 (sample) | Self-play |
| :--- | :---: | :---: | :---: | :---: |
| Dumper hold only before the fit | +0.08% | +0.07% | +0.04% | – |
| … plus no \$25 clamp for the DP | +0.31% | +0.24% | +0.14% | – |
| … plus \$5 floor | +1.31% | +0.20% | +0.96% | – |
| … plus rival's remaining seats (= v7.0) | **+1.40%** | **+0.35%** | **+0.95%** | **+1.1%** over the step before |

The rival-seat estimate adds little in the test bed, because there the rival's prices are replayed from the logs and do not move with ours. In a stable market such as 9n9X3H the rival sells out on about the same day every season, and the historical share is already as sharp. It pays off where the rival's sell-out depends on our price, which only self-play can show.

## A4. Tested and not adopted

| Idea | Result | Why not |
| :--- | :--- | :--- |
| Demand model with three customer segments and hard caps at \$50 / \$85 / \$150 (the game's segment structure) | Worse than the choice model on unseen seasons in 93 of 152 matches (`segment_model.py`) | Too many parameters for 0–2 sales a day; the smooth choice model fits better. |
| Random-forest rival forecast (lags, our price, day, season) | Error tomorrow \$2.17 vs current \$1.99; 7 days ahead \$2.76 vs \$3.02; 20 days \$3.41 vs \$3.88 (`rival_forecast.py`) | Small gain far ahead, worse tomorrow (where the price is set). Deferred. |
| Learned demand prior across matches | +0.19% vs +0.31% without (data/v6.9); one match −94.8% | A wrong prior traps the first fit. |
| First fit earlier in season 1 | +0.24% vs +0.31% | Too little data. |
| DP rebuilt every day (instead of every 10) | +0.25% vs +0.31% | No gain, more time. |

## A5. v7.0 vs v6.9: all checks

![](imgs/v70_results.png)

| Check | v7.0 vs v6.9 | 95% interval | Better / worse (±0.5%) | Worst / best match |
| :--- | :---: | :---: | :---: | :---: |
| data/v6.9, 100 seasons (60 matches) | **+1.46%** | +0.58% to +2.93% | 21 / 1 | -4.9% / +435.9% |
| data/v6.8, 100 seasons (30 matches) | +0.45% | -0.02% to +1.11% | 6 / 2 | -1.7% / +8.9% |
| data/v6.7 days 3-4, 20 seasons (181 matches) | **+0.92%** | +0.44% to +1.54% | 40 / 9 | -15.1% / +492.4% |
| data/v6.7, 20 seasons (206 matches) | **+1.05%** | +0.64% to +1.60% | 50 / 9 | -4.1% / +176.3% |
| data/v6.6, 20 seasons (59 matches) | **+0.83%** | +0.17% to +1.78% | 11 / 2 | -2.8% / +46.3% |
| data/v6.5, 20 seasons (89 matches) | **+0.58%** | +0.27% to +1.00% | 21 / 4 | -9.1% / +119.6% |
| data/v6.4 unseen, 10 seasons (206 matches) | **+1.08%** | +0.69% to +1.54% | 61 / 10 | -5.2% / +109.5% |
| copier matches, 100 seasons (37 matches) | -0.02% | -0.07% to +0.00% | 0 / 1 | -3.9% / +0.0% |
| lag-2 copiers (59 matches) | **+0.80%** | +0.14% to +1.76% | 11 / 3 | -2.8% / +46.3% |
| noisy copiers (59 matches) | **+0.81%** | +0.15% to +1.77% | 11 / 3 | -2.8% / +46.3% |
| partial copiers (59 matches) | **+0.83%** | +0.16% to +1.78% | 11 / 2 | -2.8% / +46.3% |
| self-play, v7.0 vs itself compared with v6.9 vs itself (9 markets) | +2.07% | -0.97% to +9.25% | 3 / 2 | -4.0% / +51.4% |
| self-play, v7.0 against v6.9 head to head (9 markets) | +0.11% | -0.82% to +1.39% | 2 / 4 | -2.9% / +6.6% |
| simulated classmate rivals (42 rivals) | **+0.66%** | +0.26% to +1.23% | 12 / 2 | -0.5% / +13.0% |
| simulated rivals, low-price markets (41 rivals) | **+23.29%** | +16.61% to +36.27% | 34 / 3 | -14.5% / +236.9% |
| Unit tests | all pass, 8 new (`tests/test_v70_floor_inventory.py`) | – | – | – |
| Time per call | 2.0 ms mean, 16 ms p99, 0.038 s max | – | – | – |

- **Near-dead markets.** On data/v6.9, 10 matches earned less than \$100 a season in the logs. There v7.0's test-bed revenue is up to 60 times v6.9's (44mqe7: \$7,409 vs \$126 over 100 seasons). These numbers are not trusted (see A1 caveat). Without them: **+0.74%** (50 matches), +0.53% in the 38 largest.
- **Losing matches.** n54gfL (−4.9%, low floor, A3b); DeftDalmatian QJUrrM and ProficientCivet 79jmya (−0.4% each). On data/v6.7 days 3–4 one match loses 15% over 20 seasons.
- **Copier matches** are flat (−0.02%): the changes do not act while the copier logic holds the price.
- **Simulated rivals** (`analytics/evaluations/v6.7/bot_eval.py`, rivals fitted to logged classmates, 30 seasons, 2 seeds): +0.66% against 42 classmate rivals (worst −0.6%). In 41 low-price markets +23.3%, worst −14.5% (46KznR, a rival that follows us down; −63.5% before the follower rule, A3b). These markets are simulated with the smooth choice model, so the same caveat as for near-dead markets applies.
- **Self-play** (9 markets where our accounts met, seasons 6–30, 2 seeds): +2.07%, mostly 4RLfco (+51%); 3AbmmC −4.0% and 4FFenv −3.0%. The interval (−1.0% to +9.3%) includes zero. Head to head v7.0 earns about the same as v6.9 (+0.1%).

## A6. What to expect in the next tournament

- **Markets where buyers will not pay \$18 and the rival dumps:** v7.0 now sells, at \$5–\$15. The test bed cannot say how much this earns, because real buyers have hard caps; it should be small in dollars (these markets are worth under \$100 a season) but no longer zero.
- **Dumpers in normal markets:** the DP's price instead of \$58.
- **Rich markets where the rival sells out:** the DP now expects the rival to sell out sooner when we price high, so it saves seats more precisely. Sell-out rate up a few points (test bed: 33% → 37% on data/v6.9), out of seats on few days.
- **Everything else:** unchanged.

---

# Part B — v6.9 (previous release, evaluation on data/v6.8)

## B1. Summary

| Question | Answer |
| :--- | :--- |
| Did v6.8 sell out too often? | **No.** It sold out in 70.2% of seasons; the perfect-information DP sells out in 72.4% of the same seasons. These are rich markets: only 7.8 seats per season went unsold. Over all 100 seasons v6.8 earned **95.0%** of the perfect-information DP and 102.2% of the fair DP. |
| But? | We **ran out earlier** than the optimum: 2.79 days sold out per season vs 1.49, and 7.5% of seasons sold out by day 90 vs 2.7%. Most of that is in a few matches where the rival sells out first (9n9X3H: 11 days sold out vs 0.6). |
| Why? | The DP assumed the rival keeps selling all season. In these markets the rival sold out in 50% of seasons, and after that we have the market alone. The DP did not save seats for those days: it priced \$33–\$36 where the optimum is \$46–\$52. |
| What changed in v6.9? | (1) The DP uses the share of seasons the rival still sells on each day. (2) The monopoly price is no longer capped at the old hand price. (3) Against an **exact** copier, one day a week in the first 15 copier seasons the price goes up \$8, so the demand model can learn. (4) The dry-day discount stops at \$6 (from the parallel review of data/v6.7 days 3–4, [`REVIEW_v6.8.md`](analytics/evaluations/reports/REVIEW_v6.8.md)): a protective guard for thin markets. |
| Result | Better than v6.8 in every check: **+0.49%** (data/v6.7 days 3–4, 186 matches no version was tuned on), **+0.62%** (data/v6.8, 100 seasons), **+0.95%** (data/v6.7), +0.12% (v6.6), +0.73% (v6.5), **+0.70%** (208 unseen v6.4 matches), +1.11% (copier matches, 100 seasons), +0.20% against imperfect copiers, +0.30% in self-play, +1.6% against simulated classmate rivals. Seven of the ten test-bed intervals exclude zero; the v6.6 data is flat. |
| Speed | 2.3 ms per call on average, at most 0.03 s (v6.8: same). |
| Tested and not adopted | Removing the rules (pure DP): −4.2% on data/v6.7. A demand model with 5 blocks of 20 days, demand classes, linear regression or gradient-boosted trees: none predicts better than the current model (B4). Copier exploration by a season-revenue search, or dithering ±\$5 / ±\$8: worse than upward-only dithering (B3). |

## B2. Selling out on data/v6.8

![](imgs/v69_sellout_v68data.png)

| Seasons 1–20, same markets | v6.8 (logs) | Perfect-information DP | Fair DP |
| :--- | :---: | :---: | :---: |
| Seasons sold out | 70.2% | 72.4% | 70.7% |
| Sold out by day 90 | 7.5% | 2.7% | 14.7% |
| Days sold out per season | 2.79 | 1.49 | 4.24 |
| Unsold seats per season | 7.9 | 6.7 | 7.3 |
| Revenue / perfect-information DP | 94.6% | 100% | 93.1% |

- All 100 seasons: sold out in 66.5% of seasons; median sell-out day 98; out of seats on 2.26% of season-days. The rival sold out in 50% of seasons.
- The test bed reproduces these markets well: v6.8 replayed earns 0.8% more than the logs and sells out in 69% of seasons (logs ~70%).
- **9n9X3H** (rival GrinningSeal sells out around day 65): v6.8 priced \$33–\$36 while the rival was selling, while the perfect-information DP prices \$46–\$52 because it knows the rival will leave. We sold out on days 80–90. v6.9 prices \$40–\$44, sells out on days 92–97 and earns 5–8% more per season.

**Why it was not fixed earlier.** Letting the DP account for the rival selling out was tested in v6.6 and rejected (−0.49 points): without a rival the demand model then priced too high, because its willingness-to-pay estimate was unbounded. v6.7 bounded it at $m \le \$150$. The cap on the monopoly price was a second guard against the same problem, and it now held prices too low in rich markets.

| Change, test bed vs v6.8 | data/v6.8 (100 s.) | v6.7 | v6.6 | v6.5 |
| :--- | :---: | :---: | :---: | :---: |
| Rival sell-out in the DP only | +0.72% | −0.01% | +0.03% | +0.09% |
| … plus no monopoly cap (adopted) | +0.60% | +0.30% | +0.20% | +0.74% |
| Monopoly cap removed only | +0.20% (20 s.) | – | – | – |

## B3. Copier dithering

The ablation (Part C, section 15) showed that copier logic sometimes stops the demand model from learning. Against a copier both prices are always equal and the held price never moves, so the model never sees new information. In 3Cn7kh (true $m \approx \$76$) the copier DP held \$43 every season.

Variants on 13 copier matches, 100 seasons (vs v6.9 without copier exploration), plus self-play in 3AbmmC (6 seeds):

| Variant | Copier matches | Worst match | Self-play 3AbmmC |
| :--- | :---: | :---: | :---: |
| Offset searched by season revenue (\$6 steps) | −2.51% | −13.0% | – |
| Same, 2-season averages, \$3 steps | −0.22% | −11.1% | – |
| Dither ±\$8 one day a week, always | +0.65% | −2.4% | – |
| Dither ±\$8 every 14 days | −0.12% | −3.1% | – |
| Dither ±\$8, first 15 copier seasons | +1.56% | −1.3% | **−3.4%** |
| Dither ±\$5, first 15 copier seasons | +0.69% | – | 0.0% |
| **Dither +\$8, first 15 seasons, only against exact copiers (≥ 95% copies)** | **+2.08%** | −0.8% | **0.0%** |

- Searching on season revenue is too noisy: a season's revenue is too random to steer the price.
- Dithering keeps the model-based price and only feeds the model information.
- Two copies of our own algorithm sometimes look like copiers to each other (≥ 80% copies). Against them ±\$8 probes disturbed the matched price; restricting probes to exact copiers removed that cost.

**Dry-day discount cap** (`DRY_DAY_CUT_MAX = 6`, from the parallel review in [`REVIEW_v6.8.md`](analytics/evaluations/reports/REVIEW_v6.8.md)). In a market with ~0.3 buyers a day, a dry streak of 10+ days is routine. The old rule cut the price \$1 for every dry day past 7, without limit, and could trap it at the \$18 floor. Measured on top of the other v6.9 changes: −0.00% on data/v6.7 days 3–4, +0.00% on data/v6.8, +0.00% (one match +2.3%) on data/v6.7 (sample). It is a guard: it changes nothing in normal markets and stops a collapse in thin ones.

## B4. Could the model be simpler or better?

**Removing the rules (pure DP).** If the demand model is good, the DP already answers dumpers optimally, so the rules might be unnecessary. Tested on top of the v6.9 sell-out fix:

| Variant (test bed) | data/v6.8 | data/v6.7 | Worst match |
| :--- | :---: | :---: | :---: |
| v6.8 + sell-out fix | +1.00% | +0.30% | −1.2% |
| No market-size check, copier logic or cooperative offer | +0.16% | **−4.18%** | −58.5% |
| Same, copier logic kept | +0.36% | −0.43% | −35.7% |

The DP assumes the rival's prices do not depend on ours. Against a copier that is false: the DP undercuts, the copier follows, and both slide down (copier matches −22%). The market-size check catches markets where the demand model has almost nothing to learn from. In eTD75S (willingness to pay ≈ \$18, rival dumping at \$18) the algorithm without it fell back to old hand prices and posted \$58 all season. **The rules are kept.**

**Other demand models.** Each was fitted on seasons 1–50 of 96 matches and scored on seasons 51–100 (472,034 days; `analytics/evaluations/v6.7/demand_compare.py`):

| Model | Pseudo-R² on unseen seasons | vs current |
| :--- | :---: | :--- |
| **Current: choice model, smooth demand trend, per match** | **0.147** | – |
| Choice model with a separate demand level for each 20-day block | 0.147 | Same; better in 17 matches, worse in 61 |
| Choice model per demand class (low / medium / high) | 0.038 | Worse in 94 of 96 |
| Multiple linear regression | −0.056 | Worse than the average |
| Gradient-boosted trees (Poisson) | 0.126 | Worse in 91 of 96; says a higher price brings more sales on 8% of days |

**Why the R² looks low.** We sell 0.64 seats a day on average: most days are 0 or 1, and no model can predict which. Ceiling test (`analytics/evaluations/v6.7/r2_ceiling.py`): take each fitted model as the truth, draw sales from it, and score the true model:

| Level | Our model | Perfect model | Share of ceiling |
| :--- | :---: | :---: | :---: |
| Daily (pseudo-R²) | 0.068 | 0.070 | **97%** |
| 10-day totals | 0.27 | 0.38 | 71% |
| Season totals, all matches | 0.89 | 0.91 | 98% |

Within a match, real season totals vary less than chance (spread 6.2 seats vs 7.9): our pricing reacts during the season and no season sells more than 80 seats. The DP re-prices daily from the seats actually left, so it does not need to predict that.

## B5. v6.9 vs v6.8: all checks

![](imgs/v69_results.png)

| Check | v6.9 vs v6.8 | 95% interval | Better / worse (±0.5%) | Worst / best match |
| :--- | :---: | :---: | :---: | :---: |
| data/v6.7 days 3–4, 186 matches no version was tuned on, 20 seasons | **+0.49%** | +0.22% to +0.83% | 18 / 8 | −8.5% / +25.8% |
| data/v6.8, 30 matches, 100 seasons | **+0.62%** | +0.06% to +1.35% | 5 / 1 | −1.4% / +7.4% |
| data/v6.7, 210 matches, 20 seasons | **+0.95%** | +0.37% to +1.60% | 27 / 14 | −3.4% / +81% |
| data/v6.6, 60 matches, 20 seasons | +0.12% | −0.07% to +0.33% | 5 / 3 | −2.5% / +4.0% |
| data/v6.5, 90 matches, 20 seasons | +0.73% | +0.09% to +1.62% | 13 / 6 | −7.2% / +13.6% |
| data/v6.4, 208 matches no version was tuned on, 10 seasons | **+0.70%** | +0.30% to +1.17% | 30 / 10 | −11.3% / +19.2% |
| data/v6.7 copier matches, 37, 100 seasons | +1.11% | +0.08% to +2.65% | 12 / 4 | −2.3% / +42.6% |
| Copiers 2 days late / with noise / half the time (v6.6) | +0.20% each | +0.04% to +0.40% | 5 / 0 | −0.4% / +4.0% |
| Self-play, 9 markets where our accounts met | +0.30% | – | 2 / 0 | 0.0% / +1.4% |
| v6.9 vs v6.8 head to head | about even (\$2,671 vs \$2,673 for the v6.9 side) | – | – | – |
| Simulated classmate rivals (24 followers, 13 non-reactive) | +1.57% (followers +1.12%, non-reactive +2.40%) | – | 10 / 0 | −0.1% / +15.9% |
| Unit tests | 70 pass | – | – | – |
| Time per call | 2.3 ms mean, 18 ms p99, 0.03 s max | – | – | – |

**The losing matches** (−11.3%, −7.2%, −6.7%) are copier matches measured over 10–20 seasons. The probes cost a little in the first 15 copier seasons and pay back afterwards. Over 100 seasons, as in a tournament, copier matches gain 1.11%. No losing match outside the copier group is worse than −5.4% (a \$1,566 market).

## B6. What to expect in the next tournament

- **Rich markets where the rival sells out first:** fewer early sell-outs and +1% to +13% in those matches.
- **Exact copiers:** a slightly lower price for one day a week in the first 15 seasons, then a better-learned held price.
- **Everything else:** unchanged from v6.8 (the changes only act when the rival sells out or copies exactly).
- **Sell-out rate:** in rich markets it should fall from ~70% toward ~62% (test bed) while revenue rises. A sell-out rate near the perfect-information DP's (72% there) is normal; what matters is not running out with many days left.

---

# Part C — v6.8 evaluation on data/v6.7 (background; section numbers below refer to this part)

## 1. Summary

| Question | Answer |
| :--- | :--- |
| How did v6.7 do online? | Ranks 2, 6, 7 (day 1) and 3, 4, 7 (day 2). Rank is noisy; the quality measure is revenue relative to what the market allowed: **93.1%** of the perfect-information DP, **96.8%** of the fair DP (section 4). |
| Is selling out in ~36% of seasons a problem? | **No.** The perfect-information DP sells out in 38.7% of the same seasons and leaves as many seats unsold (24.9 vs our 25.3). 21% of our sell-outs are on day 100; we are out of seats on 1.46% of season-days (section 4.2). |
| Was the last evaluation accurate? | Direction yes, size too low: it expected +1% to +3% over v6.6; replaying v6.6 on the new matches gives **+4.86%** for v6.7. The test bed over-predicts v6.7's own revenue on the new data by 3.2% (v6.6 data: −0.02%) (section 5). |
| Where was money lost? | **Price wars to the $18 floor** against rivals that react to us: 16 of the 28 match-files where our own accounts met sat at $18 for ~100 seasons, at about half of what a matched price earns. Plus a copier flag that could never clear (2 matches, −18% to −22% per season) and a $60 cap on the copier price (section 6). |
| What changed in v6.8? | A copier flag that clears, a copier price up to $80, and a **cooperative offer**: with evidence of a price war, each season starts at the price that is best if the rival matches us, and keeps it while the rival does not undercut (section 2). Leader pricing on the rival's reaction model was tested and **not adopted**. |
| One quality number | **Self-play** on the 9 markets where our accounts met (simulator reproduces the real logs to −0.7%): **+15.1%** revenue, floor-war markets +10% to +104%, high-demand markets 0% to +2% (section 9). |
| Cost against rivals that ignore us | Test bed with logged rivals: **+0.02%** on data/v6.7, −0.05% on data/v6.6, −0.01% on data/v6.5 (20 seasons each) (section 8). |
| Where is the money? | 96–98% of the perfect-information DP against every rival type except our own accounts (78%); medium markets between our own accounts 54% (section 12). Reaction rule: copiers, followers and non-reactors are separable, but cooperating with followers does not pay (section 13). |
| How is the price found? Ablation? | Dynamic programme over days × seats (exact for random demand), NLP for today's price, LP only to fit the rival's reaction. An LP with a capacity constraint instead of the DP: −0.12%. Without the DP: −10.5%. Rival forecasting +1%, NLP +0.5%. Copier logic mixed: the held copier price stops the demand model from learning (sections 14, 15). |
| Honest expectation | Against rivals that ignore our price: nothing changes. Against our own accounts: large gains in poor markets. Against classmates that follow us: unknown until tested online (section 11). |

## 2. The algorithm

The lecture's four steps (*A learning approach to dynamic pricing*, after Bertsimas & Perakis 2001) and what v6.8 changed:

| Step | In `duopoly.py` | Optimisation | Changed in v6.8 |
| :--- | :--- | :--- | :--- |
| 1. Estimate our demand | Choice model: buyers/day ~ Poisson$(n e^{k\tau})$, P(buy from us) $= \frac{e^{b(m-p)}}{1+e^{b(m-p)}+e^{b(m-r)}}$; Poisson ML from day 50 of season 1, $m \le \$150$ | Nonlinear | – |
| 2. Coefficients for the next period | Refit every 25 days and every season end | – | – |
| 3. Estimate the rival | Tomorrow: $r_t = a + c\,r_{t-1} + b\,p_{t-1}$ by least absolute deviations (**LP**); season path: per-day median + AR(1); last 60 forecast errors | LP + time series | The reaction slope $b/(1-c)$ is now used as **evidence of a price war** |
| 4. Our optimal price | $\max_p E[p\min(D,s) + V(t+1,s-\min(D,s))]$ by a scalar solver (**NLP**) | NLP | Posted price $= \max(\text{normal price}, \text{cooperative offer})$ while cooperation holds |
| Dynamic programme | $V(t,s)$, 100 days × 80 seats × \$18–\$100, on the forecast rival path; no rival when it is sold out; rival price = ours against copiers | DP | The **matched-price DP** (rival price = ours) also gives the cooperative offer; copier price may go to \$80 |

The four v6.8 changes (flags in `duopoly.py`):

| # | Change | Flag | Adopted |
| :---: | :--- | :--- | :---: |
| 1 | A day on which we held our price and the rival posted a different one counts against "copier" (before, only days on which our price moved were checked, so a flat copier price could never clear a false flag) | `COPIER_UNLATCH` | yes |
| 2 | Copier DP price up to \$80 (was \$60) | `COPIER_PRICE_MAX` | yes |
| 3 | **Cooperative offer.** If (a) the rival follows us (reaction slope ≥ 0.3), or (b) both of us sat at the floor last season, or (c) cooperation held last season: start the season at the matched-price DP price with 80 seats (one offer per season). Match a rival between halfway (normal price → offer) and the offer. After 3 days below halfway, best reply for the rest of the season. Cooperative seasons must earn at least as much as best-reply seasons (2 of each first), else retried every 10th season. | `COOP_PRICING` | yes |
| 4 | Leader pricing: DP and market-sized price with the rival at its reaction $r(p) = \alpha + \beta p$ when $\beta \ge 0.5$ | `LEADER_PRICING` | **no** (section 9.2) |

## 3. How we measure

| Item | Definition |
| :--- | :--- |
| Quality measure | Revenue per season. |
| Online, normalised | Revenue / revenue of the **perfect-information DP** (knows the match's fitted demand and this season's rival prices; `analytics/oracle.py`). **Fair DP**: knows the demand and the rival's typical path only. |
| Offline, rivals that ignore us | **Test bed** (`analytics/testbed.py`): each version plays every logged match against the logged rival prices, same random buyers. Measures what a change costs or gains when the rival does not react. |
| Offline, rivals that react | **Self-play** (`analytics/selfplay.py`, new): two algorithms play each other in a match's fitted market; both airlines face the same choice model, buyers by Poisson thinning, 80 seats each. The only way to measure a strategy whose value lies in the rival's reaction. |
| With / without | Each change is removed from the full version, everything else equal. |
| Prediction check | The previous evaluation's statements against the new logs (section 5). |

## 4. Online: what happened with v6.7

### 4.1 How much of the available revenue did we earn?

| All 210 matches × 100 seasons | Value |
| :--- | :---: |
| Actual / perfect-information DP | **93.1%** |
| Actual / fair DP (typical rival path) | **96.8%** |
| Fair DP / perfect-information DP (the rival's unpredictable part) | 96.2% |
| Perfect-information DP with a \$1 floor / with \$18 | 101.8% |

v6.6 reached 94.6% on data/v6.6. The two numbers are not a comparison of versions: the markets differ (section 5 replays both versions on the same markets).

### 4.2 Selling out

![](imgs/v68_sellout_vs_oracle.png)

| Seasons 1–20, same markets | v6.7 (logs) | Perfect-information DP | Fair DP |
| :--- | :---: | :---: | :---: |
| Seasons sold out | 37.6% | 38.7% | 37.8% |
| Sold out by day 90 | 2.6% | 0.3% | 3.8% |
| Days out of seats per season | 1.22 | 0.62 | 1.65 |
| Unsold seats per season | 25.3 | 24.9 | 25.3 |

- All 100 seasons: sold out in 36.2% of seasons. Median sell-out day 98; 1,603 of 7,594 sell-outs on day 100 (the last seat sold on the last day). Out of seats on 1.46% of all season-days.
- Per match, our sell-out rate tracks the perfect-information DP's with correlation **0.94**. Matches where we sell out ≥ 25 points more often than it explain 5% of the revenue gap to it; matches where we sell out ≥ 25 points less often explain 5.4%.
- Unsold seats are worth \$0 at the end; a policy that never sells out prices too high. 44% of seasons end with ≥ 20 unsold seats, and in seasons that do not sell out our median price over days 91–100 is the \$18 floor. On 96% of the days we sit at \$18 the fair DP prices ≤ \$19 too: weak demand, not bad pricing.
- The 3.4% of seasons that sell out before day 90 concentrate in 8 matches (73% of them). Two are the false copier flag (section 6).

### 4.3 Where our prices differ from the fair DP

| Situation | Our price − fair DP price |
| :--- | :--- |
| Rival selling, any day of the season | median \$0.0, mean +\$0.1 to +\$1.5 |
| Rival sold out, days 50–100 (2.5% of priced days) | about +\$10 (we ~\$48, fair DP ~\$37) |
| Seasons 1–2 (learning) | mean +\$4.1 |

The daily duopoly price is where the DP should be. The losses are in **which game** we play, not in the daily optimisation (section 6).

## 5. Was the last evaluation accurate?

| Statement in EVALUATION_v6.7.md | New evidence (data/v6.7) | Verdict |
| :--- | :--- | :--- |
| Expected tournament effect over v6.6: +1% to +3% | Test bed on the 210 new matches, 20 seasons, same rivals and buyers: v6.7 **+4.86%** over v6.6 (v6.6 better in 29 matches, worse in 75) | Direction right, size too cautious |
| The test bed reproduces real revenue (−0.02% on data/v6.6) | v6.7 replayed on data/v6.7: test bed **+3.2%** above the logs (seasons 1–20) | Weaker on new data; differences between versions are still exact (same buyers), levels are 3% optimistic |
| The copier gain needs an exact copier | 8 rivals copied exactly (slope 1.0); the copier DP held \$60 against them, the cap now lifted (+2.8% to +2.9% in 49XLgV and 3Cn7kh) | Right; the cap was too low |
| Weak point "rival reactions to our price: not identifiable from logs" | 40 of 140 matches with price variation have a rival that follows our price changes the next day (slope > 0.3); the self-play simulator measures reactions without logs | **It was the biggest loss** (section 6) |
| Rival's unpredictable part: fair / perfect DP = 96.7% | 96.2% | Held |

## 6. Where the rest was lost

| # | Flaw | How it was found | Cost in data/v6.7 |
| :---: | :--- | :--- | :--- |
| 1 | **Price war to the \$18 floor** | Gap to the fair DP by match: in the matches with the largest gaps the fit flags a "copier" (rival price = our price, both at \$18) and the fair DP earns about twice our revenue. Most of them are matches between two of our accounts. Reproduced in self-play (section 9). | 16 of 28 match-files between our accounts at \$18 for ~100 seasons, at about half of a matched price's revenue |
| 2 | **Copier flag could never clear** | Matches sitting at exactly \$60.00 for 48 days: the copier-mode cap. The rival copied only 15% (qPw7uh, FierceDuck) and 37% (3Ppuun, two v6.7s) of the informative days. | −18% to −22% per season after seasons 22 and 44 (~0.4% of all revenue) |
| 3 | **Copier price capped at \$60** | The copier DP on each copier match's fitted model wants \$64–\$67 in 4 matches | +3.3% to +5.5% in those matches inside the model; test bed +2.8% to +2.9% |
| 4 | Rival sold out: we price ~\$10 above the fair DP | Section 4.3 | 2.5% of priced days; open (section 10) |

**Why the price war happens.** After the day-50 fit, capacity is slack in these markets, so v6.7 prices at the static best reply to the rival's last price. With the fitted price sensitivity ($b \approx 0.23$–$0.27$, $m \approx 51$–$57$), the one-shot equilibrium price of the choice model lies **below \$18**: two best-repliers undercut each other to the floor within 10 days. The matched-price optimum is \$45–\$50. v6.7's own reaction model had learned that the rival follows ($r_t = -0.11 + 0.11\,r_{t-1} + 0.90\,p_{t-1}$), but the price decision ignored it. Once both prices sit at \$18, prices are flat, and the reaction model fails its own quality gate.

![](imgs/v68_floor_war.png)

## 7. Correlation or causation?

| Observation | Correlation or cause? | How we know |
| :--- | :--- | :--- |
| Matches between our own accounts earn less | **Cause: the strategy pair.** | Self-play reproduces the logged revenue of these 9 markets to −0.7% (per market −3.1% to +3.6%) with nothing but the fitted demand and two copies of v6.7. Replacing both with v6.8 changes only the code. |
| Matches with a high sell-out rate earn more | Correlation (demand). | Rich markets sell out and pay more. Per match, our sell-out rate equals the perfect-information DP's (r = 0.94), so selling out is a consequence of demand, not a lever. |
| \$18 prices go with low revenue | Mostly correlation. | On 96% of our \$18 days the fair DP also prices ≤ \$19 (weak markets). Only in the floor wars is \$18 the cause (section 6). |
| Cooperation helps against classmates who follow us | **Not shown.** | Logged rivals cannot react in the test bed; the self-play rival is a copy of our own code. |

## 8. Test bed: what v6.8 costs against rivals that ignore us

The test bed replays the logged rival prices, so a rival never answers our price. A cooperative offer can only lose here: it is the honest worst case.

| Data, 20 seasons | v6.8 vs v6.7 | Better / worse matches (beyond ±0.5%) | Worst match |
| :--- | :---: | :---: | :---: |
| data/v6.7, 210 matches | **+0.02%** (95%: −0.05% to +0.11%) | 7 / 17 | −4.4% |
| data/v6.6, 60 matches | −0.05% (95%: −0.10% to 0.00%) | 1 / 8 | −63.6% (\$198 → \$72 in 20 seasons; next −1.2%) |
| data/v6.5, 90 matches | −0.01% (95%: −0.06% to +0.06%) | 2 / 12 | −8.4% |
| data/v6.7 copier matches, 100 seasons | +0.8% (6 matches) | 2 / 0 | 0.0% |

Without the price-war evidence gate (an earlier draft), cooperation attempts cost **−2.99%** on the 12 matches most hurt and −0.23% overall; with the gate −0.44% and +0.02%. The gate is what keeps v6.8 harmless against non-reacting rivals.

## 9. Self-play: rivals that react

### 9.1 How it works and how far to trust it

Two algorithms are loaded as separate modules with separate states. Each day both post a price; each sells Poisson(rate(own price, rival price)) seats from the match's fitted choice model, capped at seats left; a sold-out airline faces no rival. Same random numbers for every pair of versions (seed per season).

**Fidelity:** two copies of v6.7 in the 9 fitted markets where our accounts met reproduce the real logged revenue (seasons 6–30) to **−0.7%** in total, −3.1% to +3.6% per market. The floor war in 3DkTAv appears in the same season as in the logs (figure in section 6).

**Limit:** the rival is our own code. Classmates' bots are not modelled.

### 9.2 Results (9 markets, seasons 6–30, 2 seeds)

![](imgs/v68_selfplay.png)

| Pair (revenue per airline and season) | Mean | vs v6.7 vs v6.7 |
| :--- | :---: | :---: |
| v6.7 vs v6.7 | \$2,331 | – |
| **v6.8 vs v6.8** | **\$2,683** | **+15.1%** |
| v6.8 without the cooperative offer | \$2,355 | +1.0% |
| v6.8 with leader pricing (not adopted) | \$2,606 | +11.8% |
| v6.8 (A) vs v6.7 (B): one side upgraded | A \$2,327, B \$2,337 | −0.2% / +0.3% |

- Floor-war markets: 3ik5DA +107%, 4FFenv +104%, 3AbmmC +83%, 3R3Xgy +12%, 4RLfco +10%, YzE7qa +9%. High-demand markets (4Q7YNo, 3NBvow, 7CK3wb): 0% to +2%.
- 3Ppuun market, 60 seasons: v6.7 vs v6.7 \$5,475, v6.8 vs v6.8 \$5,972 (**+9.1%**). This comes from the copier fixes: either one alone removes the false \$60 lock; both off brings back \$5,475.
- **Leader pricing was rejected:** it lowers the self-play gain from +15.1% to +11.8%. A leader following its reaction model drifts down with a best-replying rival and breaks the cooperative price. It had no measurable effect in the test bed.
- **Cooperation is unstable:** in 3DkTAv it breaks and re-forms (plateaus at \$25, figure in section 6). The two copies fit slightly different models, so their offers differ by \$3–\$14. Matching a rival above halfway closes most of that gap.

## 10. Weak points: how they were found, what was done

| # | Weak point | How it was found | Status in v6.8 |
| :---: | :--- | :--- | :--- |
| 1 | Price war to the \$18 floor against rivals that react | Gap to the fair DP's copier variant by match → all in matches between our accounts → reproduced in self-play | **Fixed** (cooperative offer) for copies of our code; classmates unknown |
| 2 | Copier flag never cleared | Flat \$60.00 prices for 48 days → copier cap → copy share of informative days 15% / 37% | **Fixed** |
| 3 | Copier price capped at \$60 | Copier DP on each copier match's fit | **Fixed** (\$80) |
| 4 | Cooperation unstable, partial (\$22–\$28 in some markets where the matched price is ~\$45) | Self-play traces | Open: a common focal price (e.g. rounded to \$5) could help |
| 5 | Rival sold out: ~\$10 above the fair DP on days 50–100 | Oracle day table | Open; logging those days as "no rival" was tested and rejected in v6.7 |
| 6 | Seasons 1–2: \$4 above the fair DP | Oracle day table by season | Open; learning cost |
| 7 | The test bed is 3.2% optimistic on data/v6.7 | v6.7 replayed against its own logs | Version differences remain exact; levels need care |
| 8 | No model of classmates' reactions | – | Open; only an online run can show whether followers (FierceDuck, WonderfulOxpecker, HumongousLocust, BenevolentSwan: slope 0.4–0.8) hold a matched price |

## 11. What we do not know, and what to expect

- **Against rivals that ignore our price** (most of the field): v6.8 = v6.7 (test bed +0.02%).
- **Against our own accounts:** large gains in poor markets (+10% to +100%), none in rich ones. If only one account plays per tournament, this does not apply.
- **Against classmates that follow us:** the gate lets cooperation start; it either holds (gain) or breaks after 3 days (small loss, then retried at most every 10th season if it keeps losing). Size unknown.
- DPC rank is noisy; compare revenue per match against the same rivals, not ranks.

## 12. Situations at a glance

**What the algorithm does, in one paragraph.** Every day it (1) estimates our demand from our own sales with a choice model (how many buyers come, and how they split between us, the rival and no purchase at given prices), (2) forecasts the rival's price for today and the rest of the season, (3) solves a **dynamic programme** over days left × seats left. That DP tells it what one more seat is worth tomorrow, so today's price balances selling now against keeping a seat for later. Special cases: when the rival is sold out it prices as a monopolist; when the rival copies us it prices as if the rival will match; and since v6.8, when two bots are stuck undercutting each other, it offers a matched price and keeps it while the rival does.

**Two benchmarks.** *Perfect-information DP*: knows the match's demand and this season's rival prices in advance (an upper bound nobody can reach). *Fair DP*: knows the demand and the rival's typical prices only.

![](imgs/v68_situations.png)

### 12.1 By rival type (data/v6.7, all 100 seasons; type from section 13)

| Rival type | Match-files | Share of our revenue | We earned / season | Perfect-info DP | Efficiency | Share of the gap to the fair DP | v6.8 vs v6.7 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| Ignores our price | 104 | 55.4% | \$2,316 | \$2,413 | 96.0% | −12% (we beat the fair DP) | +0.02% (test bed) |
| Follows the direction of our price | 32 | 20.4% | \$2,776 | \$2,841 | 97.7% | −6% (we beat the fair DP) | +0.04% (simulated rivals) |
| Copies our price | 14 | 7.5% | \$2,326 | \$2,420 | 96.1% | 9% | +0.8% (copier matches, 100 seasons; up to +2.9%) |
| **Our own account** | 28 | 14.0% | **\$2,170** | \$2,779 | **78.1%** | **107%** | **+15.1% (self-play)** |
| Dead market (prices hardly move) | 32 | 2.7% | \$367 | \$419 | 87.8% | 2% | ~0 |

Against every rival type except our own accounts we earn 96–98% of the perfect-information DP. The rest of the gap there is the rival's unpredictable part (fair DP / perfect DP = 96.2%). We beat the fair DP against rivals that ignore or follow us because our forecast reacts to this season's rival prices, while the fair DP only knows the typical path. The missing money is almost all in matches between our own accounts.

### 12.2 By market size (match's perfect-info revenue per season: poor < \$1,116 < medium < \$2,924 < rich)

| Market | Match-files | Share of our revenue | We earned / season | Perfect-info DP | Efficiency | Typical situation |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| Rich | 70 | 66.0% | \$4,098 | \$4,280 | 95.8% | Seats sell out late; price \$45–\$75 |
| Medium | 70 | 28.2% | \$1,753 | \$2,009 | 87.3% | Capacity slack; this is where price wars happen |
| Poor | 70 | 5.8% | \$359 | \$381 | 94.2% | Few buyers; \$18 is often optimal |

**Medium markets × our own account: 54% efficiency** (12 match-files, \$1,219 vs \$2,263 per season): the floor wars. Rich markets × our own account: 92%. Poor × our own account: 78%.

### 12.3 By time and day type

| Situation | Share | Efficiency / what happens |
| :--- | :---: | :--- |
| Season 1 | 1% of seasons | 81% of perfect-info: the demand model is fitted on day 50, guesses before that |
| Season 2 | 1% | 90% |
| Seasons 3–100 | 98% | 93–94% |
| Days 1–30 / 31–70 / 71–90 / 91–100 | revenue 22% / 43% / 25% / 11% | – |
| Rival sold out | 3.3% of days, 7.3% of revenue (avg price \$44.5) | We price ~\$10 above the fair DP on days 50–100 (open, section 10) |
| We sit at the \$18 floor | 40.8% of days, 10.0% of revenue | On 96% of those days the fair DP also prices ≤ \$19 |
| We are sold out | 1.5% of days | Sell-out rate equal to the perfect-info DP's (section 4.2) |

### 12.4 Where suggestions would pay most

1. **Our own accounts in medium markets** (54%): stabilise cooperation (section 9.2: plateaus at \$25 instead of ~\$45). Upper bound ≈ +\$1,000 per season in those 12 match-files.
2. **Season 1** (81%): an earlier or better first demand fit. Small total: one season in 100.
3. **Rival sold out** (7% of revenue, ~\$10 too high): small, and one fix was already rejected.
4. Everything else is at 96–98% of the perfect-information DP, close to the 96% ceiling set by the rival's unpredictability.

## 13. Does the rival react? (reaction rule)

**Rule** (`analytics/evaluations/v6.7/reaction_rule.py`). Only days on which our price moved by more than 2% count. On those days:
- **copy**: is the rival's next price within 2% of our price yesterday?
- **direction**: did it move the way we moved?
- **best reply**: is it within 2% of the price that maximises its own revenue against our price (match's fitted choice model)?
- **placebo**: the same checks with our price on the same day of another season. A rival that ignores us scores the placebo rate; reaction = score − placebo.

Bands of 1%, 2% and 3% were tried. Copy excess: +0.08 / +0.09 / +0.08, so 2% is used (1% misses copies through rounding).

| Type | Rivals | Copy − placebo | Direction − placebo |
| :--- | :--- | :---: | :---: |
| Exact copiers | BlueFalcon, UncoveredSwift, FlashyInchworm | +0.70 to +0.83 | +0.48 to +0.59 |
| Partial copier | StirringWombat | +0.35 | +0.22 |
| Our own accounts | AirborneTody, DeftDalmatian, ProficientCivet | +0.13 to +0.18 | +0.23 |
| Follow our direction | RealLion, SuperGoshawk, CrystalTamarin, WonderfulOxpecker, ChirpyPython, FierceDuck, CautiousWaxbill, HumongousLocust | ≈ 0 | +0.17 to +0.29 |
| Ignore us | KickassMoth, NiceFinch, DaringVole, ConvivialCrane, IntrepidBeluga, … | ≈ 0 | ≈ 0 |

- **Nobody plays the best reply:** best-reply hits equal the placebo (0.7% vs 0.8% at 1%). Under our demand model the best reply is often below \$18; no bot goes there.
- **Does acting on it pay?** Each rival was simulated from its logs: next price = f(its price, our price, our last change, day of season) plus its own residuals (`analytics/rival_bot.py`). Against these simulated rivals, v6.7 reproduces its logged revenue to a median of 2.1% per match (0.1% in total).

| Simulated rivals, seasons 6–30, 2 seeds | v6.8 now | v6.8 with the reaction rule as the cooperation gate | Cooperation always allowed |
| :--- | :---: | :---: | :---: |
| Follow our direction (24 matches) | +0.04% | −0.10% | +0.01% |
| Ignore us (13 matches) | −0.05% | −0.08% | −0.07% |

Followers move the way we move but do not hold a matched price, so a cooperative offer earns nothing against them. The rule was therefore **not added to `duopoly.py`**. It is kept as an analysis tool.

A first rival simulation that reacted only to the level of our price showed +1.24% for cooperation. That was an artifact: those simulated rivals followed our direction far less than the real ones did (0.04 vs 0.24–0.40). Adding the "our last change" term brought them to 0.15–0.25 and removed the gain.

## 14. How the optimal price is found

It is **not one linear programme**. Each step uses the optimization method that fits it:

| Step | Problem | Method | Constraints |
| :--- | :--- | :--- | :--- |
| Demand model | Choose $(n, m, b, k)$ to maximise the Poisson likelihood of our daily sales | Nonlinear optimization (Nelder–Mead) | $m \le \$150$ as a penalty; priors as a ridge penalty |
| Rival reaction | Choose $(a, c, b)$ in $r_t = a + c\,r_{t-1} + b\,p_{t-1}$ minimising $\sum \lvert \text{error} \rvert$ | **Linear programme** (`scipy.optimize.linprog`): $\min \sum D_i$ s.t. $y - Xb \le D$, $-(y - Xb) \le D$, $D \ge 0$ | $0 \le c, b \le 1.5$ |
| Price plan for the rest of the season | $V(t,s) = \max_p E[\,p\min(D,s) + V(t+1, s-\min(D,s))\,]$, $D \sim$ Poisson(rate$(p, r_t)$) | **Dynamic programme** (Bellman equation, backward induction from day 100), exhaustive search over \$18, \$19, …, \$100 in every (day, seats) state | Capacity: sales $= \min(D, s)$, seats never below 0; price bounds \$18–\$100 |
| Today's price | Same objective for today, with the rival's possible prices today | **Nonlinear programme**: bounded scalar solver within ±\$1 of the best grid price | Price bounds |
| Is capacity binding? | Expected demand at revenue-maximising prices vs seats left | Check of the capacity constraint; if slack (≤ 90%), the seat value μ = 0 and price = $\arg\max_p p \cdot \text{rate}(p)$ | – |

**Why a DP and not an LP.** The textbook LP for this problem (deterministic, "fluid" model) is:

$$\max_x \sum_{d,p} p\,\lambda_{d,p}\,x_{d,p} \quad \text{s.t.} \quad \sum_p x_{d,p} = 1 \;\; \forall d, \qquad \sum_{d,p} \lambda_{d,p}\,x_{d,p} \le \text{seats left}, \qquad x \ge 0$$

Here $\lambda_{d,p}$ is expected sales on day $d$ at price $p$. The dual value of the capacity constraint is the **seat value μ** (bid price), and today's price maximises $(p - \mu)\cdot\lambda_{\text{today},p}$. The LP replaces random demand by its expectation. The DP prices the randomness exactly: what a seat is worth depends on how many are left *after* today's random sales. In the DP, the seat value μ is $V(t+1, s) - V(t+1, s-1)$, the stochastic version of the LP's shadow price.

**Tested** (`analytics/experiments/duopoly_v68_lp.py`): the LP re-solved every day replaces the DP. It is solved through its one-variable dual, which gives the same seat value as `linprog` to \$0.01 and is about 100× faster.

| | DP (v6.8) | LP with capacity constraint |
| :--- | :---: | :---: |
| Test bed, 105 matches × 20 seasons | – | **−0.12%** (95%: −0.19% to −0.06%; 0 better / 5 worse; worst −1.0%) |
| Sell-out rate | 37.2% | 33.0% |
| Self-play, 9 markets | – | +2.1% |

The LP comes within 0.12% of the DP, as theory says it should (the re-solved fluid LP is asymptotically optimal). It sells out less because it ignores randomness: it does not price the risk of running out. The DP stays because it is never worse in the test bed. The +2.1% in self-play is within the seed-to-seed spread (one market, two seeds), but it is a candidate for a longer test.

## 15. What each part is worth (ablation)

Each rule, or a combination of rules, is switched off and the variant replays the same matches with the same buyers (`analytics/evaluations/v6.7/ablation_variants.py`). Test bed: 105 of the 210 data/v6.7 matches (every second one), 20 seasons. Self-play: the 9 markets where our accounts met (section 9), against v6.8 vs v6.8 = \$2,683 per season.

![](imgs/v68_ablation.png)

| Switched off | Test bed vs v6.8 | 95% interval | Better / worse matches | Self-play |
| :--- | :---: | :---: | :---: | :---: |
| DP and market-size check (hand rules only, ~v6.3) | **−13.39%** | −17.2% to −9.9% | 2 / 84 | −17.2% |
| Dynamic programme (hand-tuned seat value instead) | **−10.54%** | −14.5% to −6.7% | 1 / 49 | −18.9% |
| (Switched **on**:) old guards, ±rival band and late clearance on top of the DP | **−9.82%** | −13.9% to −5.8% | 1 / 48 | – |
| Monopoly DP + copier logic + cooperative offer | −4.80% | −7.7% to −2.3% | 12 / 27 | – |
| DP with a flat rival, no NLP, no forecasts (v6.5 style) | −1.81% | −2.5% to −1.2% | 2 / 46 | – |
| All rival forecasting | −1.01% | −1.6% to −0.6% | 5 / 32 | – |
| Rival's forecast path in the DP | −0.87% | −1.4% to −0.5% | 4 / 27 | – |
| Market-size check | −0.75% | −1.5% to −0.3% | 9 / 36 | −6.5% |
| NLP refinement of today's price | −0.45% | −0.7% to −0.3% | 0 / 17 | – |
| Monopoly DP (rival sold out) | −0.38% | −0.9% to −0.0% | 2 / 9 | – |
| Averaging over the rival's forecast errors | −0.06% | −0.2% to +0.1% | 3 / 4 | – |
| Reaction model for today's rival price | 0.00% | −0.0% to +0.1% | 1 / 2 | – |
| Cooperative offer | +0.03% | −0.0% to +0.1% | 8 / 2 | **−12.7%** |
| (Switched **on**:) sold-out-rival days kept in the demand data | +0.07% | −0.1% to +0.4% | 1 / 4 | – |
| Copier logic | +0.17% | −0.6% to +1.1% | 4 / 13 | −0.6% |

**What this says.**
- **The DP is the core:** without it, −10.5% (test bed) and −18.9% (self-play). Putting the old hand rules back on top of it costs almost as much (−9.8%): the guards fight the DP's price.
- **Forecasting the rival is worth about 1%,** NLP refinement 0.5%, the monopoly DP 0.4%. Two parts are worth nothing measurable and could be removed for simplicity: averaging over forecast errors and the reaction model for today's price.
- **The cooperative offer is worth nothing against logged rivals and 12.7% in self-play,** which is what it was built for.
- **Copier logic is mixed:** against perfect copiers it is worse in 4 matches, by up to 48% (4Xefup, 3xZGNH, 3Cn7kh), and better in 13 (up to 11%: YzE7qa, the floor-war markets). Cause: against a copier both prices are always equal and the held price never moves, so the demand model never learns the true willingness to pay. In 3Cn7kh (true $m \approx \$76$) the copier DP holds \$43 every season; with the copier logic off, prices move, the model learns, and the cooperative offer settles at \$65–\$68. **Fix candidate:** vary the held copier price between seasons (exploration) so the model can learn.

## 16. Reproduce

```bash
python analytics/oracle.py --data v6.7                                   # oracle efficiency, day table
python analytics/testbed.py --data v6.7 --seasons 20 --compare analytics/experiments/duopoly_v67.py
python analytics/selfplay.py duopoly.py duopoly.py --fit "AirborneTody_rank_7.csv/3DkTAv" --seasons 30 --seeds 4
python analytics/selfplay_markets.py out.csv duopoly.py:duopoly.py analytics/experiments/duopoly_v67.py:analytics/experiments/duopoly_v67.py \
    --markets "3AbmmC,4RLfco,3ik5DA,4FFenv,YzE7qa,3R3Xgy,4Q7YNo,3NBvow,7CK3wb"
python analytics/evaluations/v6.7/v67_sellout.py; python analytics/evaluations/v6.7/oracle_sellout.py   # section 4.2
python analytics/evaluations/v6.7/copycheck.py; python analytics/evaluations/v6.7/reaction.py           # sections 5, 6
python analytics/evaluations/v6.7/reaction_rule.py v6.7                                           # section 13
python analytics/evaluations/v6.7/fit_bots.py                                                     # simulated rivals
python analytics/evaluations/v6.7/bot_eval.py out.csv analytics/experiments/duopoly_v67.py duopoly.py --keys keys.txt
python analytics/evaluations/v6.7/situations.py                                                   # section 12
python analytics/evaluations/v6.7/ablation_variants.py                                            # section 15 variants
python analytics/testbed.py --data v6.7 --seasons 20 --sample 2 --compare analytics/experiments/duopoly_v68_lp.py  # section 14
```
