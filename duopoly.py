"""
duopoly.py
----------
Autonomous Dynamic Pricing Engine for Airline Duopoly Competition (v9.0: v8.9 + the follower plan never asks far more than buyers pay).
v8.0: days on which the rival is sold out are part of the demand fit (up to v7.8 they were left out, so a monopoly price
that sold nothing for 45 seasons was never corrected: run 9, 4LkEXn).
v8.2: against a rival that follows our price (first answer tomorrow, final level later), the DP plans with that answer and may
lead the price upwards (see _fit_lag_model, _lag_dp_price, _audit_lag_season); no more dry-day discount.
v8.3: dynamic programme over our seats AND the rival's estimated seats (see _seat_dp_price): a higher price sends buyers to the
rival, it sells out sooner and we are alone. v7.6 had a first version of this; logs of 186 matches now show that the rival's
sell-out day moves with our price as the demand model says.
v8.5: live, the plan against rivals that follow our price earned about 1/3 more per season, but was on in only 1 of 4 seasons. Now a rival
that copies little per day but almost everything in the end counts as a follower, and the evidence covers 30 seasons instead of 10.
v8.6: bug fixes from a code review. A known follower is kept when our price does not move at all; plans are recalculated when the demand
model is refitted; the price grid of the seat plan always contains the best price; no seat plan when the rival cannot sell out.
v8.7: some rivals copy our price but jump to $150 or $5 on some days (live 4QtJmU: the follower plan started only in season 53 and then earned
74% more). Their answer is now also measured without the jumps (see _fit_lag_model).
v9.0: the follower plan may not ask more than LAG_CAP times what buyers pay (m), and higher old prices count as that price when the rival's
answer is measured. Before, its limit rose 15% per season up to $100 (live 12-30 Y7fDGY: buyers pay $56, we asked $100 for 90 seasons).
v8.9: a rival counts as a follower if it keeps 20% of our price change in the end (before: 40%).
v8.8: while both airlines are cheap, sales only show who is cheaper, not how much buyers would pay at most (m). The fit then stayed far too low
(12-26 qChSsD: $40, really $80) and we were cheap for 100 seasons. Now a few test seasons use the highest m that the data still allow
(see _plan_test_season). The seat plan is also used against a rival that follows us, if it is worth 30% there.
Combines Closed-Form Econometric Optimization (MLR) with Microeconomic Guardrails.

Architectural Overview:
1. 3-Regime Empirical Demand Priors:
   Calibrated across 377,570 active competition periods:
   - low_demand:     β₀=0.2145, β_t=0.2931, sweet spot $22-$30, ceiling $36.
   - average_demand: β₀=0.9696, β_t=0.3998, sweet spot $32-$44, ceiling $60.
   - high_demand:    β₀=2.2329, β_t=0.8327, sweet spot $44-$52, ceiling $64.
2. In-Season & Cross-Season Low-Demand Detection:
   - In-season: sequential likelihood-ratio test (SPRT) on sales observed while we are
     cheaper than the rival at <= $55. Flags low demand when the data are 99x more likely
     under a low-demand rate than a normal rate (~4% false positives on v3/v4/v5 data).
     The in-season flag resets every season.
   - Cross-season: regime re-classified at the end of every season from that season's
     sales (< 42 seats -> low_demand). Not permanent: a good season un-latches it.
3. Closed-Form Marginal Revenue Optimization:
   Direct microeconomic first-order condition solution:
   p* = argmax_p [ (p - μ(t, c)) · (A + B·p) ] = (A - B·μ) / (2·(-B)).
   Demand model: d = β₀ + β_p·p + β_diff·(p_rival - p) + β_t·τ  (features are linearly
   independent; the old [p, p_rival, diff, τ] design had rank 3, not 4).
4. Learned Target Curve (v6.2, simplified in v6.3):
   The target booking curve is 80 * ((1 - c)*tau + c*tau^2). Its bend c starts at 0.15 and,
   after every season that sold >= 75 seats, is re-estimated from this match's own booking
   curves; the starting value 0.15 counts as 3 seasons of evidence:
       c = (3 * 0.15 + sum(season bends)) / (3 + number of such seasons), clipped to [0, 0.8].
   (v6.2 used a different starting value per demand regime, fitted on old tournament data;
   the ablation study showed it added nothing measurable, so v6.3 removed it.)
5. Continuous Capacity Opportunity Shadow Cost (μ):
   Dynamic pacing without heuristic step-ladders:
   μ(t, c) smoothly discounts when behind schedule and extracts scarcity premium when ahead.
6. Market Sizing & Copying Rivals (v6.4, from the data/v6 tournaments):
   - A choice-demand model is fitted to this match's own sales (Poisson likelihood): buyers
     arrive at n*exp(k*tau) per day and buy from us with probability
     e^{b(m-p)} / (1 + e^{b(m-p)} + e^{b(m-r)}). It learns from zero-sale days too.
   - Every day: expected demand for the rest of the season at revenue-maximising prices vs
     seats left. If demand <= 90% of seats left, a seat has no scarcity value (mu = 0): price
     = argmax p x expected seats, and the plan, the gap and the gap-driven guards are skipped.
     Otherwise v6.3 prices as before.
   - Copying rival (its price = our price yesterday on >= 80% of the days we moved): hold one
     price for the season; between seasons step it up or down and keep the direction that
     earned more per day.
7. Essential Game-Theoretic & Boundary Guardrails:
   - Monopoly Forcing vs Volume Contesting against deep dumpers.
   - High-Rival Dynamic Ceiling ($26-$48) preventing consumer dead zones.
   - Terminal Clearance Acceleration at t >= 90 (perishable $0 salvage value).
   - Monotonicity & Elasticity Guards: B <= -0.006, rival coefficient C >= 0.
8. Data-Driven Seat Value (v6.5, from the data/v6.4 tournaments):
   Once the choice model of component 6 is fitted, the hand-tuned mu of component 5 is replaced
   by dynamic programming on that model. With D ~ Poisson(choice-model rate), rival held at its
   5-day average price, prices $18-$100 in $1 steps:
       V(t, s) = max_p E[ p * min(D, s) + V(t+1, s - min(D, s)) ],   V(101, s) = 0
       mu      = V(t+1, s) - V(t+1, s-1)      (value of one more seat after today)
   and today's price is the maximising p (the DP policy), not the regression formula. The DP is
   recomputed every 10 days, each new season and whenever the model is refitted (~5 ms).
   While the DP price is active, the hand-made +$12 / -undercut band around the rival, guards
   1-2 and the late-season clearance are skipped; the monopoly rule (rival sold out) and the
   market-sizing / copier branches still apply. Switches DP_* at the end of the file;
   ALGORITHM_CHANGES.md section 22 has the on/off tests (+10.9% on the v6.4 test bed). Before the choice model
   is fitted (first season), the hand formula of component 5 is still used.
9. Learning approach with linear and nonlinear optimisation (v6.6, from the data/v6.5 tournaments;
   after Bertsimas & Perakis 2001 and the lecture "A learning approach to dynamic pricing"):
   a. Rival price forecast (lecture step 3 + time series). At the end of every season:
        profile[d] = median rival price on day d over the last 10 seasons,
        phi        = share of today's gap to the profile that is still there tomorrow (AR(1)),
        reaction   = (a, c, b) of rival_t = a + c*rival_{t-1} + b*our_{t-1}, fitted by least absolute
                     deviations as a LINEAR PROGRAMME on the last 3 seasons; used only if its error is
                     <= 70% of the error of "same price as yesterday".
      Forecast for the rest of the season: rival[d] = profile[d] + phi^(d-t) * (rival now - profile[t]).
   b. Dynamic programme on the forecast path. The DP of component 8 held the rival at its 5-day
      average until day 100; it now uses the forecast path (market sizing, component 6, too).
   c. Today's price as a NONLINEAR PROGRAMME (lecture step 4, with capacity):
        max_p E[ p*min(D, s) + V(t+1, s - min(D, s)) ],  D ~ Poisson(rate(p, rival forecast for today))
      solved every day with a bounded scalar solver; the DP table (rebuilt every 10 days) supplies V.
   d. Demand data: a sold-out rival still posts a price. Those days are now left out of the demand
      data; before, the demand models read the posted price as competition.
   e. The choice model is first fitted on day 50 of season 1 (was day 100).
   Switches at the end of the file (RIVAL_*, NLP_PRICE). Tested and NOT adopted (EVALUATION.md):
   rival sell-out share inside the DP, the lecture's linear demand model fitted by LP,
   several starting points for the choice-model fit, logging sold-out-rival days as "no rival"
   instead of leaving them out, a $10 price floor.
10. Monopoly days and copiers from the DP (v6.7, from the data/v6.6 tournaments):
   a. Rival sold out: the DP with no rival (DP_MONOPOLY) prices the remaining seats, but its price may only
      LOWER the hand-made monopoly price, never raise it. On days with a sold-out rival v6.6 priced a
      median $9.30 above the oracle; the DP alone lost 20% in one match because the fitted willingness to
      pay can be implausibly high (m = $447 there), which only matters once the rival is gone.
   b. Copier: the price comes from a DP in which the rival's price equals ours (it copies us a day later),
      while the fitted willingness-to-pay midpoint m is at most $150. Otherwise the season-to-season search
      is used, now ranking held prices by whole-season revenue: it counted revenue per day held, and days
      after selling out did not count, so selling out early at a low price looked as good as selling all
      season at a higher one (v6.6 held ~$30 against a perfect copier; the oracle says ~$50).
   c. The willingness-to-pay midpoint m of the choice model is bounded at $150 in the fit (LOGIT_M_MAX).
      With the rival present, demand depends mostly on price DIFFERENCES, so the fit often drifts to an
      m of $200-$450 ("price hardly matters"); that is harmless in a duopoly but fatal once the rival is
      gone or parked at $100: v6.6 priced $100 for ~30 seasons in data/v6.4 match 446Pbr (m = $204 after
      the day-50 fit). Reverting the day-50 fit to day 100 also fixed 446Pbr but cost 0.3 points on data/v6.6.
   d. Today's price is solved against the rival's forecast PLUS its last 60 forecast errors (expected
      revenue over these scenarios), not one point forecast.
   Tested and NOT adopted (EVALUATION.md): a DP that averages demand over the rival's past season paths,
   logging sold-out-rival days as "no rival" to pin down m, logging them with the posted price.
11. Rivals that react to us (v6.8, from the data/v6.7 tournaments):
   a. Copier flag could never clear: checks were only taken on days our price moved, and the copier price is
      flat, so a false flag (qPw7uh: rival copied 15% of the time; 3Ppuun: two copies of this algorithm)
      latched for the rest of the match and held us at $60 (-18% to -22% per season). Now a day on which we
      held our price and the rival posted a different one counts against "copier" (COPIER_UNLATCH).
   b. Copier DP price may go up to $80 (COPIER_PRICE_MAX; was $60): against real copiers the DP wants
      $64-$67 (+2.8% in 49XLgV and 3Cn7kh over 100 seasons).
   c. Leader pricing (LEADER_PRICING, tested and NOT adopted, off): if the reaction model says the rival settles
      at r(p) = alpha + beta*p with beta >= 0.5, the DP and the market-sized price use r(p). In self-play it
      lowered the gain from +15.2% to +11.7% (a leader that follows the reaction model slowly drifts down with
      a best-replying rival and breaks the cooperative price); no effect in the test bed.
   d. Cooperative offer (COOP_PRICING): when capacity is slack, two best-repliers undercut each other to the
      $18 floor (the one-shot equilibrium of the fitted choice model lies below $18). In data/v6.7 our own
      accounts met in 28 match-files and 16 of them sat at $18 for ~100 seasons. If there is evidence of a
      price war (rival follows us, both at the floor last season, or cooperation held), each season starts at
      the matched-price DP price and keeps it (matching a rival between halfway and our offer) until the
      rival undercuts 3 days; cooperative seasons must earn at least as much as best-reply seasons, else
      retried every 10th season. Self-play: +15.2% over v6.7 vs v6.7 (EVALUATION.md section 9); test bed with
      logged (non-reacting) rivals: no measurable cost (EVALUATION.md section 8).
12. Selling out and copiers (v6.9, from the data/v6.8 tournament):
   a. The DP knows the rival may sell out (RIVAL_SELLOUT_IN_DP): in rich markets the rival sold out in 50% of
      seasons; a DP that assumed it keeps selling priced too low early ($33-36 where the optimum is $46-52 in
      9n9X3H) and ran out of seats for the profitable monopoly days. Rejected in v6.6 (-0.49 points) before the
      m <= $150 bound; now +0.20% to +0.74% on data/v6.5-v6.8 together with (b).
   b. Monopoly DP price no longer capped at the hand price (MONOPOLY_DP_CAP = False); the cap was a guard
      against unbounded m (v6.7), which the bound now prevents.
   c. Copier dithering (COPIER_DITHER): one day a week during the first 15 copier seasons the price goes up $8, so
      the demand model can learn while the rival copies; only against exact copiers (>= 95% copies), since two
      copies of this algorithm also look like copiers and +-$8 probes cost -3.4% in self-play (3AbmmC).
   d. Dry-day discount capped at $6 (DRY_DAY_CUT_MAX; from the parallel review of data/v6.7 days 3-4,
      REVIEW_v6.8.md): in thin markets a 10-day dry streak is routine and the uncapped cut trapped prices at $18.
13. The DP decides, a lower floor, and the rival's seats (v7.0, from the data/v6.9 tournament):
   a. Two hand rules no longer override the DP. The $58 hold against a $18-dumping rival now applies only before
      the demand model is fitted; afterwards the DP prices against the dumper like any rival (v6.9 held $58 for
      whole seasons in markets where buyers would not pay it). The $25 clamp no longer lifts the DP's price.
   b. Low floor (LOW_FLOOR / LOW_FLOOR_M): in markets whose fitted willingness to pay m is below $25 the DP and
      the daily price search go down to $5 instead of $18. In data/v6.7-v6.9 about 1 match-file in 10 sold fewer
      than 3 seats a season at $18 while the rival sold at $0.50-$15; unsold seats are worth $0.
      Not against a rival whose reaction model says it follows our price (LOW_FLOOR_NO_FOLLOWER): simulated
      followers went down with us and both lost (one simulated market -63%, -15% with this rule).
   c. The rival's remaining seats (RIVAL_INVENTORY_IN_DP). Every day the rival's expected sales come from the
      choice model with the roles swapped; a factor rho, calibrated on the rival's past sell-out days, corrects
      their scale. P(rival still selling on day d) = PoissonCDF(79; past + rho * expected later sales) /
      PoissonCDF(79; past) replaces the historical sell-out share in the DP once 2 sell-outs were seen.
14. Rivals that react to our price (v7.3, from data/v7 and data/v7.1). Two of our own accounts pushed each other to
   $18 (data/v7 MqQ6B6: 55% of the oracle); v7.1-v7.2 recognised a copy of us by a price signature, v7.3 replaces that
   with one test for every rival: after each season, on the last 10 seasons, least squares on deviations from each
   side's day profile:  y_t = c1 y_{t-1} + c2 y_{t-2} + b x_{t-1}  (y = rival, x = us). If b is significant (t >= 4)
   the rival's long-run response to our price is s = b / (1 - c1 - c2), kept in [0, 1]. If the fits after each of the
   last two seasons find b significant with s >= 0.2 (and our own price varied), the DP and today's price assume
   rival(p, day) = forecast(day) + s * (p - our typical price(day)): s = 0 an independent rival, s = 1 one that
   matches us (s = mean of the two fits). Copiers (exact copies of yesterday's price) keep their own branch. The test
   does not change the price floor or cooperation (a spurious "follower" flag lifted the $5 floor to $18 in a cheap
   market and sold nothing that season).
   v7.2 (data/v7.1): the copier DP price is no longer lifted to $25 by the clamp (3FJLpg: 42% of the oracle against a
   copier where buyers pay ~$17; half the days at $25 sold 0.01 seats a day).
15. A low floor against a cheap rival that keeps selling (v7.4, from data/v7.3). The $5 floor also applies when the
   rival's usual price (day profile) is below $17 on the days it is still selling in >= 90% of seasons (at least 50
   such days). A cheap rival that sells out early leaves us the market, so there the $18 floor stays. In data/v7.3
   the largest losses came from rivals at $1-$15 below our floor (3DW6rt 78%, 3qowM4 50% of the oracle), and the
   fitted willingness to pay alone could not trigger the low floor: when the rival is cheaper, our zero sales at $18
   are explained by the rival, so m is not identified and stays near the $35 prior. Not against a rival that follows
   our price down (as before).
16. Season 1 and the floor (v7.5, after the presentation feedback). (a) In season 1 the choice model is fitted from
   day 10 and refitted every 5 days until day 50 (before: first fit on day 50), except against a copier. Its prior
   in season 1 is a typical market: n and k = the median of 198 fitted markets (data/v6.9-v7.4), about 1 buyer a day
   instead of 0.35 (on real season-1 sales a day-10 fit with the old prior predicted 42% too few sales, with the new
   one 5% too few; test bed season 1: +12.8% revenue). From season 2 the old prior is used again (the new one moved
   fragile low-WTP matches). (b) The $5 floor applies whenever the rival keeps selling, whatever its price: the
   v7.4 test "rival's usual price < $17" is gone, the DP decides (a floor that follows the rival's price lost 3-8%,
   because in those markets the best price is far below the rival's).
17. Learned monopoly demand (v7.7, lecture "exploit competitor out of stock"). On days after the rival sold out, our real
   sales and the choice model's monopoly forecast (rival removed: buyers choose us or nobody) are added up; the ratio,
   shrunk towards 1 by 30 seats of prior evidence and kept in [0.5, 1.5], scales the monopoly demand in the monopoly DP
   and in the DP's expectation of later monopoly days. On real data (26 matches) the model predicted 34% too many monopoly
   sales (median match +14%). Test bed with monopoly demand at 0.89x the model: +0.0% to +0.5%; with the model right:
   -0.07% / +0.11%. (v7.6, the DP over the rival's seats, is not in this file: analytics/experiments/duopoly_v76.py.)
18. Cheap rivals (v7.8, run 6: the worst matches were rivals below $18). (a) The low floor is $1 instead of $5, so the DP
   can also undercut a rival at $1-$5 or wait for it to sell out. (b) The low floor no longer waits for the "rival follows
   us" test: against RealLion at $13.50 and IndigoJackal at $9 the test kept us at $18 for the whole match. The $18 floor
   stays for every other market (removing it lost 26% on data/v7.5 CWegig). Test bed, 46 matches with a rival median below
   $25 (v7.5 / v7.6 / v7.7 data): +0.3% / +0.5% / +3.0%; 3M3ysh +31% and nKY8Nk +31% in all three seeds; the 80 other
   matches -0.01% to -0.03%. Losses in near-dead markets (3EXkBj, dXDYLs, ~$5k per match): -10%.
"""

from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
from sklearn.linear_model import LinearRegression
from scipy.optimize import linprog, minimize, minimize_scalar
from scipy.stats import poisson

# -----------------------------------------------------------------------------
# Domain Constants
# -----------------------------------------------------------------------------
MIN_PRICE: float = 25.0
MAX_PRICE: float = 100.0
LOW_DEMAND_MIN_PRICE: float = 18.0
DEFAULT_TOTAL_CAPACITY: int = 80
TOTAL_SELLING_PERIODS: int = 100
SERVER_SOLDOUT_PRICE_THRESHOLD: float = 200.0
TERMINAL_SOLDOUT_PRICE: float = 130.0
DEFAULT_NEUTRAL_PRICE: float = 65.0
DEFAULT_RIVAL_PRICE: float = 50.0
MIN_OBSERVATIONS_FOR_TRAINING: int = 80
TRAINING_WINDOW_SIZE: int = 2500
LOW_SALES_SEASON_THRESHOLD: int = 42

# v6.4: market-sized pricing. When this market cannot fill the plane, a seat has no scarcity
# value (mu = 0) and the price only has to maximise price x expected seats.
CAPACITY_SLACK: float = 0.9              # mu = 0 when expected demand <= 90% of seats left
UNCONSTRAINED_FLOOR: float = 18.0        # lowest price in market-sized mode
LOW_FLOOR: float = 1.0                    # v7.8: $1 (was $5): lowest price where buyers will not pay $18 ...
LOW_FLOOR_FROM_DAY: int = 50              # v7.5: in season 1 the m test waits for day 50, as before v7.5
LOW_FLOOR_M: float = 25.0                 # ... i.e. the fitted willingness-to-pay midpoint m is below $25
RIVAL_INVENTORY_IN_DP = True              # v7.0: P(rival still has seats) from its estimated remaining seats, not history
RIVAL_INV_MIN_SEASONS = 2                 # ... seasons of sell-out evidence needed to calibrate the estimate
RIVAL_INV_BLEND = 1.0                     # ... weight of the estimate vs the historical share (1 = estimate only)
LOW_FLOOR_NO_FOLLOWER = False             # v7.8: off (was on): the low floor also against a rival that seems to follow us
LOW_FLOOR_CHEAP_RIVAL = True              # v7.4: low floor while the rival's usual price is below ours and it keeps selling
CHEAP_RIVAL_MARGIN: float = 1.0           # ... "below" = rival's median price < UNCONSTRAINED_FLOOR - this
CHEAP_RIVAL_SELLING_SHARE: float = 0.9    # ... counted on days the rival was still selling in >= 90% of seasons
CHEAP_RIVAL_PRICE_TEST = False            # v7.5: off; v7.4 needed the rival's median price < $17
CHEAP_RIVAL_MIN_DAYS = 50                 # ... and only if there are at least 50 such days (else it sells out early)


def _price_floor(state=None, theta=None) -> float:
    """v7.0: $18 normally; $5 in markets whose fitted willingness to pay is below $25 (in data/v6.7-v6.9 ~10% of
    matches sold < 3 seats a season at our $18 floor while the rival priced $0.50-$15)."""
    if state is not None and LOW_FLOOR_NO_FOLLOWER and _rival_follows(state):
        return UNCONSTRAINED_FLOOR          # a rival that follows us down would turn the low floor into a price war
    if state is not None and LOW_FLOOR_CHEAP_RIVAL and _cheap_rival_keeps_selling(state):
        return LOW_FLOOR                    # v7.5: whenever the rival keeps selling, whatever its price (the DP decides)
    if theta is None and state is not None and state.get("logit_fitted", False):
        if state.get("last_season_seen", 1) == 1 and state.get("period_now", TOTAL_SELLING_PERIODS) < LOW_FLOOR_FROM_DAY:
            return UNCONSTRAINED_FLOOR      # v7.5: the early season-1 fits (from day 10) do not move the floor
        theta = state.get("logit_theta")
    if theta is not None and np.exp(theta[1]) < LOW_FLOOR_M:
        return LOW_FLOOR
    return UNCONSTRAINED_FLOOR


def _cheap_rival_keeps_selling(state) -> bool:
    """v7.4: the rival's day profile is below our floor on the days it is (almost) always still selling."""
    model = state.get("rival_model") or {}
    prof, share = model.get("profile"), model.get("share")
    if prof is None or share is None:
        return False
    prof, share = np.asarray(prof, dtype=float), np.asarray(share, dtype=float)
    selling = share >= CHEAP_RIVAL_SELLING_SHARE
    if selling.sum() < CHEAP_RIVAL_MIN_DAYS:
        return False
    if not CHEAP_RIVAL_PRICE_TEST:
        return True                         # v7.5: no $17 switch
    med = np.nanmedian(prof[selling])
    return bool(np.isfinite(med) and med < UNCONSTRAINED_FLOOR - CHEAP_RIVAL_MARGIN)


def _rival_follows(state) -> bool:
    """v7.0: the rival's reaction model says it follows our price (steady-state slope b / (1 - c) >= COOP_MIN_FOLLOW,
    the test of the v6.8 cooperative offer)."""
    reaction = (state.get("rival_model") or {}).get("reaction")
    return bool(reaction and reaction[1] < 0.95 and reaction[2] / (1.0 - reaction[1]) >= COOP_MIN_FOLLOW)
HIGH_RIVAL_CAP: float = 48.0             # never price above this when the rival is >= $58
# v6.4: copying rival. Rival's price today equals our price yesterday.
COPIER_TOLERANCE: float = 0.6            # $ difference counted as a copy
COPIER_WINDOW: int = 20                  # informative days kept (days our price moved)
COPIER_SHARE: float = 0.8                # share of copies needed to call the rival a copier
COPIER_PRICE_RANGE: Tuple[float, float] = (18.0, 60.0)
COPIER_FIRST_STEP: float = 3.0           # $ change of the held price between seasons
COPIER_MIN_STEP: float = 1.0
COPIER_MIN_DAYS: int = 30                # days held in a season before its revenue counts
# v6.4: choice-demand model used in market-sized mode. Each day ~ Poisson(n*exp(k*tau)) buyers
# arrive; each buys from us with probability e^{b(m-p)} / (1 + e^{b(m-p)} + e^{b(m-r)})
# (m = willingness-to-pay midpoint, b = price sensitivity). Unlike the linear model it can
# learn from days with zero sales. Weak priors (penalty weights) keep it identified early on.
LOGIT_PRIOR: Tuple[float, float, float, float] = (np.log(0.35), np.log(35.0), np.log(0.25), 0.6)
LOGIT_PRIOR_S1: Tuple[float, float, float, float] = (-0.0436, np.log(35.0), np.log(0.25), 0.6374)   # v7.5, season 1 only: n and k = median of 198 fitted markets; m, b as before
LOGIT_PRIOR_WEIGHT: Tuple[float, float, float, float] = (1.0, 1.0, 5.0, 5.0)
LOGIT_PRIOR_WEIGHT_S1: Tuple[float, float, float, float] = (0.626, 1.0, 5.0, 5.0)  # v7.5: n weight 1 / (2 sd^2) of those fits
LOGIT_WINDOW: int = 10000
EXPLORE_M = True                       # v8.8: test seasons with the highest price limit m that the data still allow
EXPLORE_FROM, EXPLORE_MAX, EXPLORE_AGAIN = 3, 4, 20      # first test season, number of tests, one more every 20 seasons
EXPLORE_STEPS = (1.1, 1.2, 1.35, 1.5)                    # ... tried as multiples of the best estimate
EXPLORE_GAP, EXPLORE_MIN_GAIN, EXPLORE_MAX_M = 2.0, 0.15, 120.0      # likelihood distance still allowed; possible gain needed; highest m tried ($)
LOGIT_REFIT_EVERY: int = 25            # in-season refit interval (days)
EARLY_FIT_FROM: int = 10                # v7.5: in season 1 fit the choice model from day 10 ...
EARLY_REFIT_EVERY: int = 5             # ... and refit every 5 days until day 50 (then every 25 as before)
LOGIT_MIN_OBS: int = 9                 # days of own data before the choice model is fitted (v6.5: 80,
                                       # i.e. not before day 100 of season 1; since v6.6 day 50 of season 1)
LOGIT_M_MAX: float = 150.0             # v6.7: bound on the willingness-to-pay midpoint m in the fit ($), see
                                       # docstring 10c. The course model's highest willingness to pay is $150.
# Zero sales at high prices cannot tell "few buyers" from "buyers won't pay this much", and only
# the second lowers the best price. So after 7 days without a sale, cut $1 per extra dry day:
# sales at lower prices then teach the model where the buyers are.
DRY_DAYS_ALLOWED: int = 7
DRY_DAY_CUT: float = 1.0
DRY_DAY_CUT_MAX: float = 0.0             # v8.2: no dry-day discount (v6.9: up to $6); in thin markets dry streaks are chance, not a signal

# Identified demand-slope guards (see _solve_closed_form_optimal_price)
MAX_OWN_SLOPE_B: float = -0.006   # own-price slope B must be at most this (demand falls with price)
MIN_RIVAL_SLOPE_C: float = 0.0    # higher rival price must not reduce our demand

# In-season low-demand SPRT (calibrated on data/v3, v4, v5 vs mlr, v5.1, poisson_logit):
# normal sale rate when cheaper than rival at <= $55 is ~0.5 + 0.9*tau per period;
# low-demand seasons convert at ~45% of that.
SPRT_NORMAL_BASE: float = 0.5
SPRT_NORMAL_SLOPE: float = 0.9
SPRT_LOW_RATIO: float = 0.45
SPRT_THRESHOLD: float = 4.6       # ln(99): latch when low demand is 99x more likely
SPRT_FLOOR: float = -3.0          # cap accumulated evidence for "normal" so the test stays responsive
SPRT_MIN_OBS: int = 8

# Learned target curve (v6.2). Bend c of TargetSold(tau) = 80 * ((1 - c)*tau + c*tau^2).
# The starting value 0.15 is the hand-chosen v6.1 bend; it is also the prior for the update.
TARGET_C_DEFAULT: float = 0.15
TARGET_PRIOR_WEIGHT: float = 3.0           # the starting value counts like 3 seasons of evidence
TARGET_C_MIN: float = 0.0
TARGET_C_MAX: float = 0.8                  # never plan a more back-loaded season than this
TARGET_LEARN_MIN_SOLD: int = 75            # only learn from seasons that (nearly) filled the plane

# Regime priors. Only the identified combinations of the original 4-feature fits are kept:
#   B = b_p - b_diff         (own-price slope of expected demand)
#   C = b_riv + b_diff       (rival-price slope of expected demand)
# These give exactly the same predictions as the original OLS fits.
# The priors are used until MIN_OBSERVATIONS_FOR_TRAINING own observations exist.
# "monopoly_band": (price at high burn rate, price at low burn rate) when the rival is sold out,
# calibrated on monopoly-period conversion in data/v4 and data/v5 (revenue/period peaks at
# $45-$55 and collapses above ~$70 in v5).
REGIME_PRESETS_MLR: Dict[str, Dict[str, Any]] = {
    "low_demand": {
        "intercept": 0.2145, "B": -0.0082, "C": 0.0080, "b_t": 0.2931,
        "sweet_spot": (22.0, 30.0), "monopoly_band": (28.0, 44.0), "avg_demand": 0.347
    },
    "average_demand": {
        "intercept": 0.9696, "B": -0.0172, "C": 0.0065, "b_t": 0.3998,
        "sweet_spot": (32.0, 44.0), "monopoly_band": (48.0, 72.0), "avg_demand": 0.477
    },
    "high_demand": {
        "intercept": 2.2329, "B": -0.0386, "C": 0.0, "b_t": 0.8327,
        "sweet_spot": (44.0, 52.0), "monopoly_band": (50.0, 66.0), "avg_demand": 0.803
    }
}
# Backward-compatibility aliases
REGIME_PRESETS_MLR["regime_1_high"] = REGIME_PRESETS_MLR["high_demand"]
REGIME_PRESETS_MLR["regime_2_medium"] = REGIME_PRESETS_MLR["average_demand"]
REGIME_PRESETS_MLR["regime_3_low"] = REGIME_PRESETS_MLR["low_demand"]


# -----------------------------------------------------------------------------
# Main Public Entrypoint (Competition Server Interface)
# -----------------------------------------------------------------------------
def p(
    current_selling_season: int,
    selling_period_in_current_season: int,
    prices_historical_in_current_season: Union[np.ndarray, List[float], None],
    demand_historical_in_current_season: Union[np.ndarray, List[int], None],
    competitor_has_capacity_current_period_in_current_season: bool,
    information_dump: Optional[Dict[str, Any]] = None
) -> Tuple[float, Dict[str, Any]]:
    """
    Main dynamic pricing decision function called by the competition simulator each period.
    Adheres strictly to Clean Code Single Responsibility and Step-down Rules.
    """
    state = _initialize_or_get_state(information_dump, current_selling_season)
    state["dp_price_today"] = False
    period = selling_period_in_current_season

    # 1. Season Boundary Transition & Online Model Refitting
    if state["last_season_seen"] != current_selling_season:
        _handle_season_transition(
            current_selling_season,
            demand_historical_in_current_season,
            state
        )

    # 2. Terminal Period Check (Period 101 Feedback Only)
    if period > TOTAL_SELLING_PERIODS:
        return _handle_end_of_season(
            prices_historical_in_current_season,
            demand_historical_in_current_season,
            state
        )

    _record_rival_capacity(period, competitor_has_capacity_current_period_in_current_season, state)
    if period == 1:
        _plan_test_season(state)

    # 3. Inventory & Capacity Status
    units_sold = _calculate_units_sold(demand_historical_in_current_season)
    remaining_capacity = max(0, state["total_capacity"] - units_sold)

    if remaining_capacity <= 0:
        return TERMINAL_SOLDOUT_PRICE, state

    remaining_periods = max(1, (TOTAL_SELLING_PERIODS + 1) - period)
    required_burn_rate = remaining_capacity / remaining_periods

    # 4. Process Environmental Feedback & Fast In-Season Signal Updates
    _update_real_time_signals(
        period,
        prices_historical_in_current_season,
        demand_historical_in_current_season,
        competitor_has_capacity_current_period_in_current_season,
        state
    )

    # 5. Inventory Pacing Position
    inventory_gap = _calculate_inventory_gap(
        period,
        remaining_capacity,
        state["total_capacity"],
        state.get("target_c_now", TARGET_C_DEFAULT)
    )

    # 5b. v6.4: refresh the demand model every 25 days, then ask whether capacity binds:
    # expected demand for the rest of the season at revenue-maximising prices vs seats left.
    if period % LOGIT_REFIT_EVERY == 0 or (current_selling_season == 1 and EARLY_FIT_FROM <= period < 50 and period % EARLY_REFIT_EVERY == 0
                                               and not _rival_is_copier(state)):
        _fit_logit_demand(state)
    state["unconstrained"] = _capacity_is_slack(period, remaining_capacity, state)
    state["seats_left_now"] = remaining_capacity
    state["period_now"] = period

    # 6. Pricing Decision Engine (Monopoly vs Duopoly Regimes)
    if not competitor_has_capacity_current_period_in_current_season:
        raw_price = _calculate_monopoly_price(
            required_burn_rate,
            remaining_capacity,
            state
        )
    else:
        raw_price = _calculate_duopoly_price(
            period,
            inventory_gap,
            required_burn_rate,
            remaining_capacity,
            state
        )
        lag = None if _rival_is_copier(state) else _lag_dp_price(period, remaining_capacity, state)
        if lag is not None:
            raw_price = lag
            state["dp_price_today"] = True
        elif (seat := None if _rival_is_copier(state) else _seat_dp_price(period, remaining_capacity, state)) is not None:
            coop = _coop_price(period, state, seat)
            raw_price = max(seat, coop) if coop is not None else seat      # v8.3: plan with the rival's seats too
            state["dp_price_today"] = True
        elif not _rival_is_copier(state):
            coop = _coop_price(period, state, raw_price)
            if coop is not None:
                raw_price = max(raw_price, coop)

    # 7. Safety Bounds & State Persistence
    final_price = _clamp_price(raw_price, state)
    _persist_decision(final_price, state)

    return final_price, state


# -----------------------------------------------------------------------------
# 1. State Management & Initialization
# -----------------------------------------------------------------------------
def _initialize_or_get_state(
    information_dump: Optional[Any],
    current_season: int
) -> Dict[str, Any]:
    """Ensures information_dump exists and contains all required tracking structures."""
    if isinstance(information_dump, dict) and "total_capacity" in information_dump:
        return information_dump

    return {
        "initialized": True,
        "total_capacity": DEFAULT_TOTAL_CAPACITY,
        "last_season_seen": current_season,
        "training_history": [],            # Stores [p_our, p_rival - p_our, norm_t, demand]
        "mlr_model": None,                 # Fitted LinearRegression instance
        "mlr_intercept": REGIME_PRESETS_MLR["average_demand"]["intercept"],
        "mlr_B": REGIME_PRESETS_MLR["average_demand"]["B"],
        "mlr_C": REGIME_PRESETS_MLR["average_demand"]["C"],
        "mlr_b_t": REGIME_PRESETS_MLR["average_demand"]["b_t"],
        "rival_season_medians": [],
        "rival_recent_prices": [],
        "rival_profile": "balanced",
        "season_sales_history": [],
        "rival_sold_out_seasons": 0,
        "failed_holdout_seasons": 0,
        "consecutive_low_sales": 0,
        "low_demand_llr": 0.0,             # in-season SPRT log-likelihood ratio
        "low_demand_obs": 0,               # number of SPRT observations this season
        "low_demand_in_season": False,     # in-season SPRT verdict (reset each season)
        "my_last_price": DEFAULT_NEUTRAL_PRICE,
        "rival_last_price": DEFAULT_NEUTRAL_PRICE,
        "rival_ema_price": DEFAULT_NEUTRAL_PRICE,
        "price_demand_stats": {},
        "detected_low_wtp": False,
        "detected_low_demand": False,
        "detected_regime": "average_demand",
        "target_c_obs": [],                # fitted bend of each season that sold >= 75 seats
        "target_c_now": TARGET_C_DEFAULT,  # bend used this season
        "unconstrained": False,            # v6.4: this market cannot fill the plane
        "copy_checks": [],                 # v6.4: 1 = rival copied our previous price
        "logit_theta": list(LOGIT_PRIOR),  # v6.4: [ln n, ln m, ln b, k] of the choice model
        "copier_hold": None,               # v6.4: held price vs a copying rival + search state
        "copier_rev": 0.0,                 # v6.4: revenue earned this season while holding
        "copier_days": 0,                  # v6.4: days held this season
        "dry_days": 0,                     # v6.4: days in a row without a sale (this season)
        "rival_cap_days": [],              # v6.6: rival had capacity on day 1..t of this season
        "rival_paths": [],                 # v6.6: rival price per day of the last seasons (nan = not selling)
        "own_paths": [],                   # v6.6: our price per day of the same seasons
        "rival_model": None,               # v6.6: fitted rival forecast (profile, phi, reaction, selling share)
    }


# -----------------------------------------------------------------------------
# 2. Season Boundary & Cross-Season Learning
# -----------------------------------------------------------------------------
def _handle_season_transition(
    new_season: int,
    demand_history: Union[np.ndarray, List[int], None],
    state: Dict[str, Any]
) -> None:
    """
    Resets per-season trackers at the first call of a new season.

    Season bookkeeping (sales history, low-sales counter, regime, refit) happens only in
    period 101 (_handle_end_of_season). In period 1 the server passes demand_history=None,
    so counting a season here would record a phantom 0-sale season every season.
    Fallback: if period 101 was never seen for the previous season, close it now without
    recording sales (they are unknown) so the regime is still re-evaluated.
    """
    if state.get("last_closed_season") != state.get("last_season_seen"):
        _classify_and_update_regime(state)
        _fit_online_regression(state)
        state["last_closed_season"] = state.get("last_season_seen")

    _close_coop_season(state)
    state["rinv_cum"] = 0.0                                              # v7.0: rival's estimated seats sold this season
    if _rival_is_copier(state):
        state["copier_seasons"] = state.get("copier_seasons", 0) + 1     # v6.9: seasons played against a copier
    state["last_season_seen"] = new_season
    if state.get("logit_ml"):
        state["logit_theta"] = list(state["logit_ml"])                   # v8.8: after a test season: back to the best estimate
    state["rival_recent_prices"] = []
    state["low_demand_llr"] = 0.0
    state["low_demand_obs"] = 0
    state["low_demand_in_season"] = False
    state["dry_days"] = 0
    state["rival_cap_days"] = []


def _handle_end_of_season(
    prices_history: Union[np.ndarray, List[float], None],
    demand_history: Union[np.ndarray, List[int], None],
    state: Dict[str, Any]
) -> Tuple[float, Dict[str, Any]]:
    """Updates cross-season learning metrics, rival medians, and low-demand flags on period 101."""
    if (
        isinstance(prices_history, np.ndarray)
        and prices_history.ndim == 2
        and prices_history.shape[0] >= 2
    ):
        rival_prices = prices_history[1, :]
        valid_prices = rival_prices[rival_prices < SERVER_SOLDOUT_PRICE_THRESHOLD]
        if len(valid_prices) > 0:
            season_med = float(np.median(valid_prices))
            state["rival_season_medians"].append(season_med)
            overall_med = float(np.median(state["rival_season_medians"]))
            state["rival_profile"] = "deep_dumper" if overall_med <= 20 else ("dumper" if overall_med <= 38 else "balanced")

    # Period 101 can be called more than once defensively; close each season only once.
    if state.get("last_closed_season") == state.get("last_season_seen"):
        return DEFAULT_NEUTRAL_PRICE, state

    units_sold = _calculate_units_sold(demand_history)
    state.setdefault("season_sales_history", []).append(units_sold)

    if units_sold < LOW_SALES_SEASON_THRESHOLD:
        state["consecutive_low_sales"] = state.get("consecutive_low_sales", 0) + 1
    else:
        state["consecutive_low_sales"] = 0

    if units_sold >= TARGET_LEARN_MIN_SOLD:
        season_bend = _fit_season_target_bend(demand_history)
        if season_bend is not None:
            state.setdefault("target_c_obs", []).append(season_bend)

    if isinstance(prices_history, np.ndarray) and prices_history.ndim == 2 and demand_history is not None:
        state.setdefault("season_revs", []).append(float(np.dot(prices_history[0, :TOTAL_SELLING_PERIODS], np.asarray(demand_history, dtype=float)[:TOTAL_SELLING_PERIODS])))
    _audit_lag_season(prices_history, demand_history, state)
    _audit_seat_season(prices_history, demand_history, state)
    state["explore_season"] = None                                       # v8.8: a test season ends here: back to the best estimate
    _fit_logit_demand(state)
    if COPIER_SEASON_REVENUE and state.get("copier_days", 0) > 0:
        _copier_revenue_from_season(prices_history, demand_history, state)
    _update_copier_hold(state)
    _store_rival_path(prices_history, state)
    _fit_rival_model(state)

    _classify_and_update_regime(state)
    _fit_online_regression(state)
    state["target_c_now"] = _current_target_bend(state)
    state["last_closed_season"] = state.get("last_season_seen")

    return DEFAULT_NEUTRAL_PRICE, state


def _classify_and_update_regime(state: Dict[str, Any]) -> None:
    """
    Classifies market into one of 3 empirical regimes based on consumer conversion:
    Decoupled from rival price: relies on sales volume and zero-conversion thresholds.
    """
    stats_dict = state.get("price_demand_stats", {})
    mid_high_buckets = [b for b in stats_dict.keys() if b >= 55]
    mid_high_periods = sum(stats_dict[b][1] for b in mid_high_buckets)
    mid_high_sales = sum(stats_dict[b][0] for b in mid_high_buckets)
    sales_hist = state.get("season_sales_history", [])
    consec_low = state.get("consecutive_low_sales", 0)

    # 1. Low-Demand Regime (re-evaluated every season, never permanently latched):
    # last season sold < 42 seats, or zero sales at >= $55 across 4+ attempts with weak volume.
    # Rival price level is deliberately NOT used: a cheap rival is not evidence of low demand
    # (and treating it as such disabled the deep-dumper holdout from season 2 on).
    weak_volume = len(sales_hist) >= 1 and sales_hist[-1] < 60
    if (
        consec_low >= 1
        or (mid_high_periods >= 4 and mid_high_sales == 0 and weak_volume)
    ):
        state["detected_regime"] = "low_demand"
        state["detected_low_demand"] = True
        state["detected_low_wtp"] = True

    # 2. High-Demand Regime (data/v5):
    # Surging arrival volume (mean sales >= 72) with truncated WTP (0 sales >= $55)
    elif (
        len(sales_hist) >= 2
        and np.mean(sales_hist[-2:]) >= 72.0
        and mid_high_sales == 0
    ):
        state["detected_regime"] = "high_demand"
        state["detected_low_wtp"] = True

    # 3. Average / Standard Demand Regime (data/v4, data/v3, data/v1):
    else:
        state["detected_regime"] = "average_demand"
        state["detected_low_demand"] = False
        state["detected_low_wtp"] = False

    if state["detected_regime"] == "high_demand":
        state["detected_low_demand"] = False

    preset = REGIME_PRESETS_MLR[state["detected_regime"]]
    # Apply prior weights if not enough online observations to fit
    if len(state.get("training_history", [])) < MIN_OBSERVATIONS_FOR_TRAINING:
        state["mlr_intercept"] = preset["intercept"]
        state["mlr_B"] = preset["B"]
        state["mlr_C"] = preset["C"]
        state["mlr_b_t"] = preset["b_t"]


def _fit_online_regression(state: Dict[str, Any]) -> None:
    """Fits an OLS regression model on accumulated transaction history with elasticity guard."""
    history = state.get("training_history", [])
    if len(history) < MIN_OBSERVATIONS_FOR_TRAINING:
        return

    try:
        hist_data = np.array(history[-TRAINING_WINDOW_SIZE:], dtype=float)
        hist_data = hist_data[hist_data[:, 0] + hist_data[:, 1] < 999.0]          # the linear model sees duopoly days only
        if hist_data.ndim != 2 or hist_data.shape[1] != 4:
            return
        feature_matrix = hist_data[:, :3]  # [p_our, p_rival - p_our, norm_t]  (full rank)
        target_demand = hist_data[:, 3]    # realized demand

        # Need actual price variation, otherwise the slopes are not identified.
        if np.std(feature_matrix[:, 0]) < 0.5 or np.std(feature_matrix[:, 1]) < 0.5:
            return

        model = LinearRegression(fit_intercept=True)
        model.fit(feature_matrix, target_demand)

        # d = b0 + b_p*p + b_diff*(r - p) + b_t*tau = (b0 + b_diff*r + b_t*tau) + (b_p - b_diff)*p
        b_p, b_diff, b_t = (float(c) for c in model.coef_)
        own_slope_B = b_p - b_diff
        rival_slope_C = b_diff

        # Monotonicity guard: demand must fall with our own price; otherwise keep the prior.
        if own_slope_B < -0.001:
            state["mlr_model"] = model
            state["mlr_intercept"] = float(model.intercept_)
            state["mlr_B"] = own_slope_B
            state["mlr_C"] = rival_slope_C
            state["mlr_b_t"] = b_t
    except Exception:
        pass


# -----------------------------------------------------------------------------
# 3. Real-Time Signal Processing & Fast In-Season Detectors
# -----------------------------------------------------------------------------
def _calculate_units_sold(demand_history: Union[np.ndarray, List[int], None]) -> int:
    """Calculates total units sold so far in the current selling season."""
    if demand_history is None or len(demand_history) == 0:
        return 0
    return int(np.sum(demand_history))


def _extract_last_demand(demand_history: Union[np.ndarray, List[int], None]) -> float:
    """Extracts realized demand from the most recent completed period."""
    if demand_history is None or len(demand_history) == 0:
        return 0.0
    return float(demand_history[-1])


def _extract_latest_rival_price(
    prices_history: Union[np.ndarray, List[float], None]
) -> Optional[float]:
    """Safely extracts the most recent valid rival price from the 2xT price array."""
    if prices_history is None:
        return None

    if isinstance(prices_history, np.ndarray) and prices_history.ndim == 2:
        if prices_history.shape[1] > 0 and prices_history.shape[0] >= 2:
            raw_price = float(prices_history[1, -1])
            if 0.0 < raw_price < SERVER_SOLDOUT_PRICE_THRESHOLD:
                return raw_price
    elif isinstance(prices_history, (list, np.ndarray)) and len(prices_history) > 0:
        raw_price = float(prices_history[-1])
        if 0.0 < raw_price < SERVER_SOLDOUT_PRICE_THRESHOLD:
            return raw_price

    return None


def _update_real_time_signals(
    period: int,
    prices_history: Union[np.ndarray, List[float], None],
    demand_history: Union[np.ndarray, List[int], None],
    has_rival_capacity: bool,
    state: Dict[str, Any]
) -> None:
    """
    Logs transactions, updates the rival EMA and runs the in-season low-demand SPRT.
    """
    if period <= 1 or prices_history is None:
        return

    latest_rival_price = _extract_latest_rival_price(prices_history)
    my_prev_price = state.get("my_last_price", DEFAULT_RIVAL_PRICE)
    last_demand = _extract_last_demand(demand_history)
    testing = state.get("explore_season") == state.get("last_season_seen")            # v8.8: a test season uses a guess, so its predictions teach nothing
    if not testing:
        _learn_monopoly_demand(period, my_prev_price, last_demand, demand_history, state)

    if latest_rival_price is not None:
        state["rival_last_price"] = latest_rival_price
        recent_prices = state.setdefault("rival_recent_prices", [])
        recent_prices.append(latest_rival_price)
        if len(recent_prices) > 15:
            recent_prices.pop(0)

        # v6.7: error of yesterday's rival forecast (only days on which the rival was selling)
        fc = state.get("rival_fc")
        if fc and fc[0] == period - 1 and _rival_was_selling(period - 1, state):
            errors = state.setdefault("rival_fc_errors", [])
            errors.append(float(latest_rival_price - fc[1]))
            del errors[:-RIVAL_ERR_WINDOW]

        # v7.0: the rival's expected sales yesterday (choice model, both prices) -> estimated seats it has sold
        if RIVAL_INVENTORY_IN_DP and state.get("logit_fitted", False) and _rival_was_selling(period - 1, state):
            ours = my_prev_price if my_prev_price < SERVER_SOLDOUT_PRICE_THRESHOLD else 1000.0
            state["rinv_cum"] = state.get("rinv_cum", 0.0) + float(
                _rival_rate(state["logit_theta"], latest_rival_price, ours, (period - 2) / float(TOTAL_SELLING_PERIODS - 1)))

        # Update EMA
        smoothing = 0.25
        current_ema = state.get("rival_ema_price", DEFAULT_NEUTRAL_PRICE)
        state["rival_ema_price"] = float(smoothing * latest_rival_price + (1.0 - smoothing) * current_ema)

        # IN-SEASON LOW-DEMAND TEST (SPRT)
        # Only periods where we were cheaper than an in-stock rival at <= $55 are informative:
        # there, a normal market sells ~0.5 + 0.9*tau seats/period to us.
        if has_rival_capacity and my_prev_price <= 55.0 and latest_rival_price > my_prev_price:
            _update_low_demand_sprt(period, last_demand, state)

        # Log training observation [p_our, p_rival - p_our, norm_t, demand]
        # (observation belongs to the previous period, period - 1)
        price_diff = latest_rival_price - my_prev_price
        norm_t = (period - 2) / float(TOTAL_SELLING_PERIODS - 1)
        # v6.6: a sold-out rival still posts a price ($0.10 to $999 in data/v6.5). On such a day we
        # were alone in the market, so its posted price is not competition: the day is left out of
        # the demand data. (Up to v6.5 it was logged as an ordinary duopoly day.)
        if not (SKIP_SOLD_OUT_RIVAL_DAYS and not _rival_was_selling(period - 1, state)):
            state.setdefault("training_history", []).append([
                my_prev_price, price_diff, norm_t, last_demand
            ])
        elif my_prev_price < TERMINAL_SOLDOUT_PRICE - 1.0:
            state.setdefault("training_history", []).append([my_prev_price, 1000.0 - my_prev_price, norm_t, last_demand])

        # v6.4 copier check: does the rival's price equal our price the day before?
        # Only days on which we changed our price are informative (two flat prices match trivially).
        if (
            isinstance(prices_history, np.ndarray) and prices_history.ndim == 2
            and prices_history.shape[1] >= 3
        ):
            own = prices_history[0, :]
            checks = state.setdefault("copy_checks", [])
            if abs(own[-2] - own[-3]) > 0.3:
                checks.append(1 if abs(latest_rival_price - own[-2]) <= COPIER_TOLERANCE else 0)
            elif COPIER_UNLATCH and has_rival_capacity and abs(latest_rival_price - own[-2]) > COPIER_TOLERANCE:
                # v6.8: we held our price and the rival did not post it: a copier would have. Without this a
                # flat copier price produced no checks at all and a false "copier" flag never cleared.
                checks.append(0)
            if len(checks) > COPIER_WINDOW:
                checks.pop(0)

        state["dry_days"] = 0 if last_demand > 0 else state.get("dry_days", 0) + 1

        if my_prev_price < SERVER_SOLDOUT_PRICE_THRESHOLD:
            state["season_rev"] = state.get("season_rev", 0.0) + my_prev_price * last_demand
        if _rival_is_copier(state):
            state["copier_rev"] = state.get("copier_rev", 0.0) + my_prev_price * last_demand
            state["copier_days"] = state.get("copier_days", 0) + 1

        # Track price-demand conversion by bucket
        bucket = int(round(my_prev_price / 5.0) * 5)
        stats = state["price_demand_stats"].get(bucket, [0.0, 0])
        stats[0] += last_demand
        stats[1] += 1
        state["price_demand_stats"][bucket] = stats


def _update_low_demand_sprt(period: int, last_demand: float, state: Dict[str, Any]) -> None:
    """
    Sequential probability ratio test: low-demand rate (45% of normal) vs normal rate.
    Each informative period adds  d*ln(r_low/r_norm) - (r_low - r_norm)  to the log-likelihood
    ratio. Latches the in-season low-demand flag once the ratio exceeds ln(99).
    Replay on the tournament CSVs: ~4% false positives in seasons that sold >= 60 seats
    (old 4-zero-day rule: ~44%).
    """
    tau = (period - 2) / float(TOTAL_SELLING_PERIODS - 1)
    rate_normal = SPRT_NORMAL_BASE + SPRT_NORMAL_SLOPE * max(0.0, tau)
    rate_low = SPRT_LOW_RATIO * rate_normal
    increment = last_demand * np.log(rate_low / rate_normal) - (rate_low - rate_normal)
    llr = max(SPRT_FLOOR, state.get("low_demand_llr", 0.0) + float(increment))
    state["low_demand_llr"] = llr
    state["low_demand_obs"] = state.get("low_demand_obs", 0) + 1

    if llr > SPRT_THRESHOLD and state["low_demand_obs"] >= SPRT_MIN_OBS:
        state["low_demand_in_season"] = True
        state["detected_low_demand"] = True
        state["detected_low_wtp"] = True
        state["detected_regime"] = "low_demand"


# -----------------------------------------------------------------------------
# 4. Inventory Pacing Calculus
# -----------------------------------------------------------------------------
def _calculate_inventory_gap(
    current_period: int,
    remaining_capacity: int,
    total_capacity: int,
    bend: float = TARGET_C_DEFAULT
) -> float:
    """
    Computes difference between actual inventory and the target booking curve:
    TargetSold(tau) = total_capacity * ((1 - bend)*tau + bend*tau^2), tau = (t - 1) / 99.
    Gap > 0: Behind pace (surplus unsold seats).
    Gap < 0: Ahead of pace (scarcity).
    """
    progress = (current_period - 1) / float(TOTAL_SELLING_PERIODS - 1)
    target_depleted = total_capacity * ((1.0 - bend) * progress + bend * (progress ** 2))
    target_remaining = total_capacity - target_depleted
    return float(remaining_capacity - target_remaining)


def _fit_season_target_bend(
    demand_history: Union[np.ndarray, List[int], None]
) -> Optional[float]:
    """
    Least-squares bend c of one season's booking shape.
    share_sold(tau) = seats sold before day t / seats sold in the season, fitted to
    (1 - c)*tau + c*tau^2. Uses the shape, not the level, so a season that sold 76 seats and
    one that sold 80 are comparable.
    """
    if demand_history is None:
        return None
    sales = np.asarray(demand_history, dtype=float)[:TOTAL_SELLING_PERIODS]
    total = float(sales.sum())
    if len(sales) < TOTAL_SELLING_PERIODS or total <= 0:
        return None
    share = np.concatenate([[0.0], np.cumsum(sales)[:-1]]) / total
    tau = np.arange(TOTAL_SELLING_PERIODS) / float(TOTAL_SELLING_PERIODS - 1)
    x = tau ** 2 - tau
    return float(np.sum((share - tau) * x) / np.sum(x * x))


def _current_target_bend(state: Dict[str, Any]) -> float:
    """
    Bend of the target curve for the next season.
    - No season of this match has sold >= 75 seats yet: keep the default 0.15.
    - Otherwise: blend the starting value 0.15 (weight 3) with this match's fitted bends.
    """
    observed = state.get("target_c_obs", [])
    if not observed:
        return TARGET_C_DEFAULT
    bend = (TARGET_PRIOR_WEIGHT * TARGET_C_DEFAULT + float(sum(observed))) / (TARGET_PRIOR_WEIGHT + len(observed))
    return float(np.clip(bend, TARGET_C_MIN, TARGET_C_MAX))


# -----------------------------------------------------------------------------
# 5. Monopoly Regime Pricing Engine
# -----------------------------------------------------------------------------
def _calculate_monopoly_price(
    required_burn_rate: float,
    remaining_capacity: int,
    state: Dict[str, Any]
) -> float:
    """
    Monopoly pricing once the rival is sold out.

    Price falls linearly with the required burn rate (seats left per day left):
      burn <= 0.30  -> top of the regime's monopoly band (few seats, plenty of time: skim)
      burn >= 1.20  -> bottom of the band (many seats, little time: clear inventory)
    Bands come from observed monopoly conversion (data/v4, data/v5): revenue per period
    peaks around $45-$55 and conversion collapses above ~$70 when WTP is truncated.
    """
    dp = _dp_monopoly_price(state.get("period_now", 1), remaining_capacity, state) if DP_MONOPOLY else None
    if dp is not None and not MONOPOLY_DP_CAP:
        return dp
    regime = state.get("detected_regime", "average_demand")
    preset = REGIME_PRESETS_MLR.get(regime, REGIME_PRESETS_MLR["average_demand"])
    p_low, p_high = preset["monopoly_band"]

    # Truncated willingness to pay (no sales observed at >= $55): cap the skim price.
    if state.get("detected_low_wtp", False) and regime != "low_demand":
        p_high = min(p_high, 60.0)

    pressure = float(np.clip((required_burn_rate - 0.30) / 0.90, 0.0, 1.0))
    hand = float(p_high - pressure * (p_high - p_low))
    # v6.7: the DP may lower the monopoly price, never raise it (see docstring component 10a).
    return min(hand, dp) if dp is not None else hand


# -----------------------------------------------------------------------------
# 6. Duopoly Regime: Closed-Form MLR Optimization
# -----------------------------------------------------------------------------
def _calculate_duopoly_price(
    period: int,
    inventory_gap: float,
    required_burn_rate: float,
    remaining_capacity: int,
    state: Dict[str, Any]
) -> float:
    """Computes asking price during active duopoly using closed-form MLR revenue maximization."""
    latest_rival_price = state.get("rival_last_price", DEFAULT_RIVAL_PRICE)
    rival_recent_avg = _get_recent_rival_average(state, latest_rival_price)
    consecutive_low_sales = state.get("consecutive_low_sales", 0)
    is_low_demand = state.get("detected_low_demand", False)
    is_low_wtp = state.get("detected_low_wtp", False)

    # Branch 0 (v6.4): market-sized pricing or a copying rival. Capacity does not bind, so the
    # plan, the gap and the gap-driven guards below do not apply.
    if _rival_is_copier(state) or _is_unconstrained(state):
        return _calculate_revenue_max_price(period, latest_rival_price, state)

    # Branch 1: Low-Sales Circuit Breaker (only against a cheap rival, v6.3)
    # After 2+ weak seasons, undercut a rival priced < $38. Against an expensive rival this
    # rule priced us just under it, above what customers would pay, so we sold nothing and
    # the weak seasons never ended (low market vs $40-$70 rival: $201/season; $917 with the fix).
    if consecutive_low_sales >= 2 and rival_recent_avg < 38.0:
        breaker_price = min(latest_rival_price - 0.5, rival_recent_avg - 0.5)
        if inventory_gap > 3.0:
            breaker_price -= min(4.0, 0.35 * inventory_gap)
        return breaker_price

    # Branch 2: Deep Dumper Handling (Monopoly Forcing vs Volume Contesting)
    # If rival <= $19.50:
    # - In standard/high demand: Hold $58 to force dumper to exhaust stock and trigger monopoly.
    # - In low demand: Dumper will never sell out! Contest volume down to $18 to prevent $0 blowout.
    if latest_rival_price <= 19.5 and rival_recent_avg <= 19.5 and not state.get("logit_fitted", False):
        min_periods_needed = int(np.ceil(remaining_capacity / 1.85))
        safe_holdout_deadline = max(55, (TOTAL_SELLING_PERIODS + 1) - min_periods_needed)
        if period < safe_holdout_deadline and not is_low_demand and consecutive_low_sales == 0:
            return 58.0
        return max(LOW_DEMAND_MIN_PRICE, min(latest_rival_price - 0.5, 24.0))

    # Branch 3: Closed-Form MLR Revenue Optimization: p* = (A - B*mu) / (2*(-B))
    # The rival's price today is forecast with YESTERDAY's price (v6.1, "A2"): on the tournament
    # logs it misses by $1.80 on average vs $2.31 for the 5-day average. The guardrails below keep
    # the steadier 5-day average so that one unusual rival day cannot switch them on and off.
    target_price = _solve_closed_form_optimal_price(
        period,
        inventory_gap,
        required_burn_rate,
        latest_rival_price,
        state
    )

    if DP_SKIP_GUARDS and state.get("dp_active"):
        if period >= 75 and not DP_SKIP_CLEARANCE:
            return _apply_late_season_clearance(period, target_price, rival_recent_avg, inventory_gap,
                                                required_burn_rate, remaining_capacity, is_low_wtp)
        return target_price

    # Guard 1: Cheap-Rival Floor
    # Against a cheap rival (< $38) we follow just below it instead of holding a $35-$44 anchor:
    # in data/v3-v5, pricing below a < $38 rival earned ~$40/period vs ~$15-$20/period when
    # holding $2-$10 above it. The floor min(rival - 0.5, 28) stops a spiral to the bottom.
    if target_price < 38.0 and rival_recent_avg < 38.0:
        target_price = max(target_price, min(rival_recent_avg - 0.5, 28.0))

    # Guard 2: High-Price Ceiling Cap & High-Rival Dynamic Exploitation
    # When rival >= $58: never price in the dead zone! Cap at $26-$48 to sweep 100% of arrivals.
    if rival_recent_avg >= 58.0:
        dyn_ceiling = float(np.clip(46.0 - 1.5 * max(0.0, inventory_gap), 26.0, 48.0))
        target_price = min(target_price, dyn_ceiling)
    else:
        duopoly_cap = 50.0 if is_low_wtp else 66.0
        if target_price > duopoly_cap and inventory_gap > 2.0:
            target_price = duopoly_cap - 2.0

    # Guard 3: Late-Season Clearance & Spoilage Ramp (t >= 75)
    if period >= 75 and not (DP_SKIP_CLEARANCE and state.get("dp_active")):
        target_price = _apply_late_season_clearance(
            period,
            target_price,
            rival_recent_avg,
            inventory_gap,
            required_burn_rate,
            remaining_capacity,
            is_low_wtp
        )

    return target_price


def _is_unconstrained(state: Dict[str, Any]) -> bool:
    """v6.4: True when capacity does not bind today (see _capacity_is_slack)."""
    return bool(state.get("unconstrained", False))


def _capacity_is_slack(period: int, remaining_capacity: int, state: Dict[str, Any]) -> bool:
    """
    v6.4: market sizing. Using the choice model fitted to this match, price every remaining day
    at its revenue-maximising price (rival assumed to keep yesterday's price) and add up the
    expected seats. If that is at most 90% of the seats left, a seat has no scarcity value
    (mu = 0). Needs a fitted model (>= 80 observations); until then v6.3 decides.
    """
    if not state.get("logit_fitted", False):
        return False
    theta = state["logit_theta"]
    rival = state.get("rival_last_price", DEFAULT_RIVAL_PRICE)
    if RIVAL_PATH_IN_SIZING:
        rival = _forecast_rival_path(period, state)[0][period:TOTAL_SELLING_PERIODS + 1][None, :]
    taus = (np.arange(period, TOTAL_SELLING_PERIODS + 1) - 1) / float(TOTAL_SELLING_PERIODS - 1)
    grid = np.arange(_price_floor(state), MAX_PRICE + 0.01, 1.0)
    rates = _logit_rate(theta, grid[:, None], rival, taus[None, :])
    best = np.argmax(grid[:, None] * rates, axis=0)
    expected_demand = float(rates[best, np.arange(len(taus))].sum())
    return expected_demand <= CAPACITY_SLACK * remaining_capacity


def _rival_is_copier(state: Dict[str, Any]) -> bool:
    """v6.4: True when the rival set its price to our previous price on >= 80% of recent checks."""
    checks = state.get("copy_checks", [])
    return len(checks) >= 10 and float(np.mean(checks)) >= COPIER_SHARE


def _logit_rate(theta: List[float], price, rival, tau):
    """Expected seats per day for us under the choice model (vectorised)."""
    ln_n, ln_m, ln_b, k = theta
    b, m = np.exp(ln_b), np.exp(ln_m)
    ours = np.exp(np.clip(b * (m - price), -50.0, 50.0))
    theirs = np.exp(np.clip(b * (m - rival), -50.0, 50.0))
    return np.exp(ln_n + k * tau) * ours / (1.0 + ours + theirs)


def _fit_logit_demand(state: Dict[str, Any]) -> None:
    """v6.4: Poisson maximum likelihood fit of the choice model on our own sales history.
    v6.6: days on which the rival was sold out are not in the history (see _update_real_time_signals)."""
    history = state.get("training_history", [])
    if len(history) < LOGIT_MIN_OBS:
        return
    try:
        data = np.array(history[-LOGIT_WINDOW:], dtype=float)
        price, rival, tau, sold = data[:, 0], data[:, 0] + data[:, 1], data[:, 2], data[:, 3]
        first = state.get("last_season_seen", 1) == 1          # v7.5: a typical market as prior in season 1 only
        prior = np.array(LOGIT_PRIOR_S1 if first else LOGIT_PRIOR)
        weight = np.array(LOGIT_PRIOR_WEIGHT_S1 if first else LOGIT_PRIOR_WEIGHT)

        def neg_log_lik(theta):
            lam = _logit_rate(theta, price, rival, tau) + 1e-12
            over = max(0.0, theta[1] - np.log(LOGIT_M_MAX))         # v6.7: m <= $150
            return float(-(sold * np.log(lam) - lam).sum() + (weight * (theta - prior) ** 2).sum() + 1e4 * over ** 2)

        start = np.array(state.get("logit_ml", state.get("logit_theta", LOGIT_PRIOR)), dtype=float)
        result = minimize(neg_log_lik, start, method="Nelder-Mead",
                          options={"maxiter": 400, "xatol": 1e-4, "fatol": 1e-3})
        if np.all(np.isfinite(result.x)):
            state["logit_theta"] = state["logit_ml"] = [float(v) for v in result.x]
            state["logit_fitted"] = True
            if EXPLORE_M and state.get("explore_season") == state.get("last_season_seen"):       # v8.8: a test season keeps the highest price limit
                high = _highest_price_limit(neg_log_lik, result)                                 # that today's data still allow
                if high is not None:
                    state["logit_theta"] = high
    except Exception:
        pass


def _highest_price_limit(neg_log_lik, result):
    """v8.8: when both prices are far below what buyers would pay, sales only show who is cheaper; how much they would pay (m) stays open.
    Highest m whose likelihood is within EXPLORE_GAP of the best fit (n, b, k refitted), or None if m is known within 10%."""
    best, high = np.array(result.x, dtype=float), None
    x = best[[0, 2, 3]]
    for f in EXPLORE_STEPS:
        m = best[1] + np.log(f)
        if m > np.log(EXPLORE_MAX_M):
            break
        fit = minimize(lambda z: neg_log_lik(np.array([z[0], m, z[1], z[2]])), x, method="Nelder-Mead", options={"maxiter": 150, "xatol": 1e-3, "fatol": 1e-2})
        if fit.fun - result.fun > EXPLORE_GAP:
            break
        x, high = fit.x, [float(fit.x[0]), float(m), float(fit.x[1]), float(fit.x[2])]
    return high


def _plan_test_season(state):
    """v8.8: at the start of a season: is it worth testing higher prices? Only if m is still open upwards and, were it that high,
    this season could earn EXPLORE_MIN_GAIN more than the last ones. At most EXPLORE_MAX tests, plus one every EXPLORE_AGAIN seasons."""
    season = state.get("last_season_seen", 1)
    if not EXPLORE_M or season < EXPLORE_FROM or not state.get("logit_fitted", False) or not state.get("rival_model") or _rival_is_copier(state):
        return
    if state.get("explored", 0) >= EXPLORE_MAX + season // EXPLORE_AGAIN:
        return
    recent = state.get("season_revs", [])[-5:]
    if len(recent) < 2:
        return
    before = state["logit_theta"]
    state["explore_season"] = season
    _fit_logit_demand(state)
    high = state["logit_theta"]
    try:
        path = _forecast_rival_path(1, state)[0]; floor = _price_floor(state)
        value = _seat_dp_values(np.array(high), path, _seat_rho(state), 1, np.arange(floor, 100.01, SEAT_STEP), _mono_scale(state))[1][DEFAULT_TOTAL_CAPACITY, DEFAULT_TOTAL_CAPACITY]
        if high != state.get("logit_ml") and value > (1.0 + EXPLORE_MIN_GAIN) * np.mean(recent):
            state["explored"] = state.get("explored", 0) + 1
            return
    except Exception:
        pass
    state["explore_season"] = None; state["logit_theta"] = before


def _copier_revenue_from_season(prices_history, demand_history, state: Dict[str, Any]) -> None:
    """
    v6.7: the copier search measured revenue per day held, but days after selling out were never counted
    (p() returns before logging them), so a low price that sells out early looked as good as a higher
    price that sells all season. Use the whole season's revenue instead: rate = season revenue / 100 days.
    """
    if not (isinstance(prices_history, np.ndarray) and prices_history.ndim == 2) or demand_history is None:
        return
    own = np.asarray(prices_history[0, :TOTAL_SELLING_PERIODS], dtype=float)
    sold = np.asarray(demand_history, dtype=float)[:TOTAL_SELLING_PERIODS]
    n = min(len(own), len(sold))
    season_rev = float(np.dot(np.where(own[:n] < TERMINAL_SOLDOUT_PRICE - 1.0, own[:n], 0.0), sold[:n]))
    state["copier_rev"] = season_rev * state["copier_days"] / float(TOTAL_SELLING_PERIODS)


def _update_copier_hold(state: Dict[str, Any]) -> None:
    """
    v6.4: season-to-season search for the best price to hold against a copying rival.
    Each season's revenue per day at the held price is a direct measurement (the rival always
    matches us), so no demand model is needed: keep moving in the direction that earned more,
    turn around and take smaller steps when it earned less.
    """
    hold = state.get("copier_hold")
    days, rev = state.get("copier_days", 0), state.get("copier_rev", 0.0)
    state["copier_rev"], state["copier_days"] = 0.0, 0
    if hold is None or days < COPIER_MIN_DAYS:
        return
    rate = rev / days
    if hold["best_rev"] is None or rate >= hold["best_rev"]:
        hold["best_rev"], hold["best_price"] = rate, hold["price"]
    else:
        hold["direction"] = -hold["direction"]
        hold["step"] = max(COPIER_MIN_STEP, hold["step"] * 0.6)
    hold["price"] = float(np.clip(hold["best_price"] + hold["direction"] * hold["step"], *COPIER_PRICE_RANGE))


def _close_coop_season(state: Dict[str, Any]) -> None:
    """v6.8: season revenue goes to the cooperative or the best-reply record (only seasons with a fitted model)."""
    rev, tried, eligible = state.get("season_rev", 0.0), state.get("coop_tried", False), state.get("coop_eligible", False)
    state["coop_held_last"] = bool(tried and not state.get("coop_broken", False))
    if eligible:
        state.setdefault("coop_revs" if tried else "br_revs", []).append(float(rev))
    state["season_rev"], state["coop_tried"], state["coop_eligible"] = 0.0, False, False
    state["coop_broken"], state["coop_undercut"] = False, 0


def _price_war_evidence(state: Dict[str, Any]) -> bool:
    """
    v6.8: is there a price war that cooperation could end? Yes if (1) the rival follows our price: steady-state
    slope b / (1 - c) >= 0.3 in the reaction model, or (2) last season both of us sat at the floor (flat prices
    give the reaction model nothing to fit), or (3) cooperation held through last season. Against a rival that
    ignores us none of these holds, so no attempt is made (test bed: attempts cost ~3% there).
    """
    if _rival_follows(state):
        return True
    own, riv = state.get("own_paths", []), state.get("rival_paths", [])
    if own and riv:
        o, r = np.asarray(own[-1], dtype=float), np.asarray(riv[-1], dtype=float)
        o, r = o[o < TERMINAL_SOLDOUT_PRICE - 1.0], r[np.isfinite(r)]
        if len(o) and len(r) and np.median(o) <= UNCONSTRAINED_FLOOR + 1.0 and np.median(r) <= UNCONSTRAINED_FLOOR + 1.0:
            return True
    return bool(state.get("coop_held_last", False))


def _coop_allowed(state: Dict[str, Any]) -> bool:
    """Try cooperation unless cooperative seasons have earned less than best-reply seasons (then every 10th)."""
    if not _price_war_evidence(state):
        return False
    coop, br = state.get("coop_revs", []), state.get("br_revs", [])
    if len(coop) < 2:
        return True
    if len(br) < 2:
        return False                                   # two best-reply seasons as the baseline
    if np.mean(coop[-5:]) >= np.mean(br[-5:]):
        return True
    return state.get("last_season_seen", 0) % COOP_RETRY == 0


def _coop_price(period: int, state: Dict[str, Any], normal_price: float) -> Optional[float]:
    """
    v6.8: offer the price that maximises revenue if the rival matches us (the copier DP, which also prices
    scarce seats); the caller posts the higher of this offer and its normal price. Keep it while the rival does not undercut by more than $3; after 3 undercut
    days return to the best reply for the rest of the season. Two copies of this algorithm start at the same price
    and stay there; against a rival that ignores us an attempt costs at most 3 days.
    """
    if not COOP_PRICING or not state.get("logit_fitted", False) or np.exp(state["logit_theta"][1]) > COPIER_DP_MAX_M:
        return None
    state["coop_eligible"] = True
    if state.get("coop_broken", False) or not (state.get("coop_tried", False) or _coop_allowed(state)):
        return None
    if state.get("coop_offer_season") != state.get("last_season_seen"):
        # One offer per season: the matched-price DP price with all 80 seats on day 1. Scarcity later in the season
        # is priced by the normal DP (the caller takes the higher price), so two copies with different seats left
        # still post the same offer.
        _, POL = _dp_values(np.array(state["logit_theta"]), 0.0, 1, copier=True)
        state["coop_offer"] = float(np.clip(POL[1][DEFAULT_TOTAL_CAPACITY], COPIER_PRICE_RANGE[0], COPIER_PRICE_MAX))
        state["coop_offer_season"] = state.get("last_season_seen")
    offer = state["coop_offer"]
    if offer <= normal_price:
        return None                                    # no price war today
    rival = state.get("rival_last_price", offer)
    if state.get("coop_tried", False) and period > 1 and _rival_was_selling(period - 1, state):
        # Undercut: the rival is below halfway between our normal price and our offer. Above that we match it
        # (two copies of this algorithm fit slightly different models and meet at the lower offer).
        accept = normal_price + 0.5 * (offer - normal_price)
        state["coop_undercut"] = state.get("coop_undercut", 0) + 1 if rival < accept else 0
        if state["coop_undercut"] >= COOP_PATIENCE:
            state["coop_broken"] = True
            return None
        offer = min(offer, max(rival, accept))
    state["coop_tried"] = True
    return offer


def _calculate_revenue_max_price(period: int, rival_price: float, state: Dict[str, Any]) -> float:
    """
    v6.4: price that maximises price x expected seats when capacity does not bind (mu = 0),
    using the choice model fitted to this match. Against a copying rival the rival's price
    equals ours, so we maximise p x seats(p, r = p) and hold that price.
    """
    theta = state.get("logit_theta", list(LOGIT_PRIOR))
    tau = (period - 1) / float(TOTAL_SELLING_PERIODS - 1)
    grid = np.arange(_price_floor(state), MAX_PRICE + 0.01, 0.5)
    if _rival_is_copier(state):
        if COPIER_DP and state.get("logit_fitted", False) and np.exp(state["logit_theta"][1]) <= COPIER_DP_MAX_M:
            # v6.9: against a copier both prices are always equal and the held price never moves, so the demand model
            # stops learning and the DP price can stay far off (3Cn7kh: $43 held, true optimum ~$67). One day a week
            # during the first 15 copier seasons the price goes up $8; the model sees variation and learns. Only against
            # an exact copier: two copies of this algorithm also look like copiers, and probes disturb them.
            offset = 0.0
            exact = float(np.mean(state.get("copy_checks", [0]))) >= COPIER_DITHER_EXACT
            if (COPIER_DITHER and exact and state.get("copier_seasons", 0) < COPIER_DITHER_SEASONS and period % 7 == 3
                    and period < TOTAL_SELLING_PERIODS - 5):
                offset += COPIER_DITHER
            state["dp_price_today"] = True     # v7.2: a DP price; the $25 clamp must not lift it
            return float(np.clip(_dp_copier_price(period, state) + offset, COPIER_PRICE_RANGE[0], COPIER_PRICE_MAX))
        hold = state.get("copier_hold")
        if hold is None:
            # First season against a copier: start from the choice model's best common price.
            revenue = grid * _logit_rate(theta, grid, grid, 0.5)
            start = float(np.clip(grid[int(np.argmax(revenue))], *COPIER_PRICE_RANGE))
            hold = {"price": start, "best_price": None, "best_rev": None,
                    "direction": -1.0, "step": COPIER_FIRST_STEP}
            state["copier_hold"] = hold
        return float(hold["price"])
    follower = _rival_follower(state)
    if follower is not None:
        # v6.8 leader price: the rival will follow to r(p), so maximise p x seats(p, r(p)).
        alpha, beta, lo, hi = follower
        if np.ndim(alpha):
            alpha = alpha[min(int(period), TOTAL_SELLING_PERIODS)]
        revenue = grid * _logit_rate(theta, grid, np.clip(alpha + beta * grid, lo, hi), tau)
        return float(grid[int(np.argmax(revenue))])
    rival_price = _rival_today(state, rival_price, period)
    revenue = grid * np.mean(_logit_rate(theta, grid[:, None], np.atleast_1d(rival_price)[None, :], tau), axis=1)
    price = float(grid[int(np.argmax(revenue))])
    if NLP_PRICE:
        # Lecture step 4: one-dimensional revenue maximisation with a standard solver.
        res = minimize_scalar(lambda q: -q * float(np.mean(_logit_rate(theta, q, rival_price, tau))),
                              bounds=(max(_price_floor(state), price - 0.5), min(MAX_PRICE, price + 0.5)),
                              method="bounded", options={"xatol": 0.02})
        if np.isfinite(res.x):
            price = round(float(res.x), 1)
    # v6.9 (parallel review, REVIEW_v6.8.md): cap the dry-day discount at $6. In thin markets (~0.3 buyers/day) a
    # 10-day dry streak is routine; an uncapped $1/day cut trapped the price at the $18 floor.
    dry_cut = min(DRY_DAY_CUT_MAX, DRY_DAY_CUT * max(0, state.get("dry_days", 0) - DRY_DAYS_ALLOWED))
    return max(_price_floor(state), price - dry_cut)


def _get_recent_rival_average(state: Dict[str, Any], fallback: float) -> float:
    """Returns average of the last 5 observed competitor prices (used by the guardrails)."""
    recent = state.get("rival_recent_prices", [])
    if len(recent) > 0:
        return float(np.mean(recent[-5:]))
    return fallback


def _compute_capacity_shadow_cost(
    inventory_gap: float,
    required_burn_rate: float,
    is_low_wtp: bool = False
) -> float:
    """
    Computes capacity opportunity cost mu(t, c):
    - Higher when inventory is scarce (burn rate low, negative gap) -> raises asking price.
    - Lower when inventory is surplus (burn rate high, positive gap) -> aggressively discounts
      to guarantee liquidation before seats expire at $0 value.
    """
    base_mu = 26.0
    burn_penalty = 16.0 * (required_burn_rate - 0.80)
    gap_penalty = 2.4 * inventory_gap
    min_mu = 2.0 if is_low_wtp else 10.0
    return float(np.clip(base_mu - burn_penalty - gap_penalty, min_mu, 56.0))


def _solve_closed_form_optimal_price(
    period: int,
    inventory_gap: float,
    required_burn_rate: float,
    rival_price: float,
    state: Dict[str, Any]
) -> float:
    """
    Solves the quadratic surplus optimization problem:
    p* = argmax_p [ (p - μ(t, c)) · (A + B·p) ]
    where B = β_p - β_diff (< 0) is the own-price slope and
          A = β₀ + C·p_rival + β_t·τ with rival slope C = β_diff (>= 0).
    Guards act on the identified quantities B and C directly.
    rival_price is the rival's price from yesterday (v6.1 "A2"); the band is centred on it.
    """
    prior = REGIME_PRESETS_MLR["average_demand"]
    beta_0 = state.get("mlr_intercept", prior["intercept"])
    B = min(MAX_OWN_SLOPE_B, state.get("mlr_B", prior["B"]))
    C = max(MIN_RIVAL_SLOPE_C, state.get("mlr_C", prior["C"]))
    beta_t = state.get("mlr_b_t", prior["b_t"])

    norm_t = (period - 1) / float(TOTAL_SELLING_PERIODS - 1)
    A = beta_0 + C * rival_price + beta_t * norm_t

    # Dynamic capacity shadow cost mu(t, c)
    is_low_wtp = state.get("detected_low_wtp", False)
    mu = _compute_capacity_shadow_cost(inventory_gap, required_burn_rate, is_low_wtp)
    mu_dp = _dp_seat_value(period, state.get("seats_left_now", 0), rival_price, state)
    if mu_dp is not None:
        mu = mu_dp

    optimal_p = (A - B * mu) / (2.0 * (-B))
    state["dp_active"] = mu_dp is not None
    if mu_dp is not None and "dp_price" in state:
        optimal_p = state["dp_price"]
        if not DP_BAND:
            return float(optimal_p)

    # Margin-Preserving Undercut Boundary:
    max_cap = 8.50 if is_low_wtp else 7.50
    max_undercut = min(max_cap, 1.20 + 0.35 * max(0.0, inventory_gap - 1.5))
    return float(np.clip(optimal_p, rival_price - max_undercut, rival_price + 12.0))


def _apply_late_season_clearance(
    period: int,
    current_target: float,
    rival_recent_avg: float,
    inventory_gap: float,
    required_burn_rate: float,
    remaining_capacity: int,
    is_low_wtp: bool = False
) -> float:
    r"""
    Handles late clearance ($t \ge 75$):
    - Exploits late rival price spikes by pricing just below them, capped at $52 (low WTP)
      or $58 (normal WTP).
    - Accelerates clearance when inventory lags to prevent seat spoilage.
    """
    # Late-season revenue per period vs rivals >= $54 falls above ~$58 (data/v3-v5).
    late_cap = 52.0 if is_low_wtp else 58.0
    if rival_recent_avg >= 54.0 and required_burn_rate <= 1.15:
        return min(late_cap, rival_recent_avg - 2.0)

    if inventory_gap > 2.5 or (period >= 90 and remaining_capacity >= 2):
        urgency = (period - 74) / 26.0
        spoilage_discount = urgency * max(0.0, (required_burn_rate - 0.75) * 12.0)
        return min(current_target, rival_recent_avg - 1.5) - spoilage_discount

    return current_target


# -----------------------------------------------------------------------------
# 7. Bounds Enforcement & Decision Persistence
# -----------------------------------------------------------------------------
def _clamp_price(price: float, state: Optional[Dict[str, Any]] = None) -> float:
    """Clamps asking price strictly within permissible competition boundaries ($18–$100)."""
    min_p = (
        LOW_DEMAND_MIN_PRICE
        if (state and (state.get("detected_low_demand", False) or state.get("consecutive_low_sales", 0) >= 1))
        else MIN_PRICE
    )
    if state and _is_unconstrained(state) and not _rival_is_copier(state):
        min_p = min(min_p, _price_floor(state))
    if state and (state.get("dp_active", False) or state.get("dp_price_today", False)):
        min_p = min(min_p, _price_floor(state))      # v7.0: the DP searches floor-$100; do not lift its price to $25
        # v7.2: also the copier DP price (data/v7.1, 3FJLpg: against a copier in a market where buyers pay
        # about $17, the $25 clamp lifted the copier DP's $18 on half the days: 0.01 seats a day at $25, 0.61 at $18)
    return float(np.clip(price, min_p, MAX_PRICE))


def _persist_decision(price: float, state: Dict[str, Any]) -> None:
    """Records the chosen price in state dictionary."""
    state["my_last_price"] = price


# -----------------------------------------------------------------------------
# v6.5: seat value from dynamic programming on the fitted choice model
# Switches below were tested on/off on the v6.4 test bed (ALGORITHM_CHANGES.md section 22).
# -----------------------------------------------------------------------------
DP_PRICE_GRID = np.arange(LOW_FLOOR, 100.01, 1.0)       # v7.0: from $5; prices below _price_floor are masked
DP_KMAX = 7
DP_REFRESH_DAYS = 10
DP_BAND = False            # True: clip the DP price to [rival - undercut, rival + 12]
DP_SKIP_GUARDS = True      # True: skip guards 1-2 when the DP price is active
DP_SKIP_CLEARANCE = True   # True: skip the late-season clearance when the DP price is active
DP_MONOPOLY = True         # v6.7: DP price (no rival) when the rival is sold out ...
MONOPOLY_DP_CAP = False     # ... capped at the hand-made monopoly price (v6.5 tested it uncapped: rejected)


def _dp_values(theta, rival, start_day, selling_share=None, copier=False, react=None, floor=None, mono=1.0):
    """V[t][s] = expected revenue from day t to 100 with s seats, pricing optimally each day.
    Demand per day ~ Poisson(choice-model rate), capped at seats left.
    rival: one price held for all days, or an array indexed by day (the forecast rival path).
    copier: the rival's price equals ours (v6.7, copying rival).
    selling_share: optional array indexed by day, P(rival still sells on that day); on the other
    days we are alone in the market."""
    fact = np.array([1, 1, 2, 6, 24, 120, 720, 5040, 40320, 362880], dtype=float)[:DP_KMAX + 1]
    if floor is None:
        floor = _price_floor(theta=theta)                   # v7.0: prices below the market's floor are not allowed
    S = DEFAULT_TOTAL_CAPACITY
    seats = np.arange(S + 1)
    k = np.arange(DP_KMAX + 1)
    sold = np.minimum(k[None, :], seats[:, None])            # (S+1, K+1)
    idx = seats[:, None] - sold
    rival_by_day = np.broadcast_to(np.asarray(rival, dtype=float), (TOTAL_SELLING_PERIODS + 2,)) \
        if np.ndim(rival) == 0 else np.asarray(rival, dtype=float)
    V = np.zeros((TOTAL_SELLING_PERIODS + 2, S + 1))
    POL = np.zeros((TOTAL_SELLING_PERIODS + 2, S + 1))
    for t in range(TOTAL_SELLING_PERIODS, start_day - 1, -1):
        tau = (t - 1) / float(TOTAL_SELLING_PERIODS - 1)
        rival_today = DP_PRICE_GRID if copier else rival_by_day[t]
        if react is not None:                                  # v6.8: rival follows our price
            a0 = react[0][t] if np.ndim(react[0]) else react[0]    # v7.3: intercept by day
            rival_today = np.clip(a0 + react[1] * DP_PRICE_GRID, react[2], react[3])
        rate = _logit_rate(theta, DP_PRICE_GRID, rival_today, tau)
        if np.ndim(rival_today) == 0 and rival_today >= 999.0:
            rate = mono * rate                                  # v7.7: learned monopoly demand correction
        pmf = _poisson_pmf(rate, k, fact)
        if selling_share is not None and selling_share[t] < 0.999:
            alone = _poisson_pmf(mono * _logit_rate(theta, DP_PRICE_GRID, 1000.0, tau), k, fact)
            pmf = selling_share[t] * pmf + (1.0 - selling_share[t]) * alone
        exp_sold = pmf @ sold.T                               # (P, S+1)
        cont = pmf @ V[t + 1][idx].T                          # (P, S+1)
        tot = DP_PRICE_GRID[:, None] * exp_sold + cont
        tot[DP_PRICE_GRID < floor] = -np.inf
        V[t] = tot.max(axis=0); POL[t] = DP_PRICE_GRID[tot.argmax(axis=0)]
    return V, POL


# -----------------------------------------------------------------------------
# Rivals that answer our price ONE DAY LATER: r_t = profile_t + c (r_{t-1} - profile) + b (p_{t-1} - our profile).
# v7.3 plans as if such a rival moved on the same day, so undercutting never pays. With the delay in the DP (state: day,
# seats, the rival price we expect today) today's price sells against a rival that has not answered yet, and its effect on
# tomorrow's rival price is priced in.
# -----------------------------------------------------------------------------
LAG_DP = True
LAG_JUMP, LAG_JUMP_SD, LAG_JUMP_T = 15.0, 5.0, 8.0     # v8.7: a jump is a rival price further than this from its usual price of the day ($, robust sd); t value needed without jumps
LAG_KEEP = 30
LAG_MIN_B, LAG_MIN_T, LAG_MIN_LONG_RUN = 0.04, 4.0, 0.2     # share of our move the rival copies the next day; its t value;
                                                          # its final move per $1 of ours if we hold the new price
LAG_CAP = 1.3                                                 # v9.0: our highest price in this plan, as a multiple of what buyers would pay (m)
LAG_LEVELS = 15
LAG_PAUSE = 12


def _fit_lag_model(own, riv, prev):
    """v8.7: a rival that copies us but jumps to $150 or $5 on some days looks unpredictable. So the answer is also measured without those days;
    that result counts only with much stronger evidence than usual (t >= LAG_JUMP_T)."""
    whole, calm = _fit_lag_once(own, riv, prev, False), _fit_lag_once(own, riv, prev, True)
    if calm and calm["sig"] and calm["t"] >= LAG_JUMP_T and (not whole or not whole["sig"] or calm["t"] > 2.0 * whole["t"]):
        return calm
    return whole


def _fit_lag_once(own, riv, prev, calm):
    try:
        own, riv = np.asarray(own, dtype=float), np.asarray(riv, dtype=float)
        if own.shape != riv.shape or own.shape[0] < 3:
            return None
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore"); py, px = np.nanmedian(riv, axis=0), np.nanmedian(own, axis=0)
        days = np.arange(len(py)); f = lambda v: np.interp(days, days[np.isfinite(v)], v[np.isfinite(v)])
        py, px = f(py), f(px)
        y, x = riv - py, own - px
        Y, y1, y2, x1, x2 = y[:, 2:].ravel(), y[:, 1:-1].ravel(), y[:, :-2].ravel(), x[:, 1:-1].ravel(), x[:, :-2].ravel()
        ok = np.isfinite(Y) & np.isfinite(y1) & np.isfinite(y2) & np.isfinite(x1) & np.isfinite(x2)
        if calm:
            far = max(LAG_JUMP, LAG_JUMP_SD * 1.4826 * float(np.nanmedian(np.abs(y))))
            with np.errstate(invalid="ignore"):
                near = (np.abs(Y) <= far) & (np.abs(y1) <= far) & (np.abs(y2) <= far)
            if near[ok].all():
                return None                                              # no jumps: nothing new
            ok &= near
        if ok.sum() < 150 or np.std(x1[ok]) < 0.5:
            return None
        X = np.c_[y1[ok], y2[ok], x1[ok], x2[ok]]; G = X.T @ X; inv = np.linalg.inv(G + 1e-4 * np.trace(G) / 4 * np.eye(4)); k = inv @ X.T @ Y[ok]   # tiny ridge: an exact follower makes the columns equal
        e = Y[ok] - X @ k
        total = float(k[2] + k[3])                              # v8.5: test its whole answer; the first day alone is too noisy for slow followers
        tval = max(k[2] / np.sqrt(max(1e-9, e.var()) * inv[2, 2]) - 2.0, total / np.sqrt(max(1e-9, e.var()) * (inv[2, 2] + inv[3, 3] + 2 * inv[2, 3])))
        if k[2] < LAG_MIN_B <= total: k[2], k[3] = total, 0.0
        long_run = float(np.clip((k[2] + k[3]) / max(0.05, 1.0 - k[0] - k[1]), 0.0, 1.0))      # rival's final move per $1 of ours
        sig = bool(k[2] >= LAG_MIN_B and tval >= LAG_MIN_T and long_run >= LAG_MIN_LONG_RUN)
        coef = np.array([1.0 - k[2] / max(long_run, 1e-9), k[2]])            # one lag with the same first answer and the same end point
        return {"py": py.tolist(), "px": px.tolist(), "c": float(np.clip(coef[0], 0.0, 0.95)), "b": float(np.clip(coef[1], 0.0, 1.0)),
                "e": np.quantile(e, [0.1, 0.3, 0.5, 0.7, 0.9]).tolist(), "lo": float(np.nanmin(riv)), "hi": float(np.nanquantile(riv, 0.95)),
                "top": 1.15 * float(np.nanquantile(own, 0.98)),          # may go 15% above prices we have charged, never further
                "t": float(tval), "sd": float(np.std(x1[ok])), "sig": sig, "use": bool(sig and prev and prev.get("sig"))}
    except Exception:
        return None


def _audit_lag_season(prices, sold, state):
    """After each season: does planning with the rival's delayed answer really earn more? Its last 6 seasons are compared with
    the last 8 without it; if they earned less by more than one standard error, 12 seasons without it follow, then a new try."""
    try:
        revenue = float(np.dot(np.asarray(prices, dtype=float)[0, :TOTAL_SELLING_PERIODS], np.asarray(sold, dtype=float)[:TOTAL_SELLING_PERIODS]))
        used = state.get("lag_days", 0) >= 50
        state["lag_days"] = 0
        state.setdefault("lag_on" if used else "lag_off", []).append(revenue)
        on, off = state.get("lag_on", [])[-6:], state.get("lag_off", [])[-8:]
        if used and len(on) == 6 and len(off) >= 4:
            if np.mean(on) < np.mean(off) - np.sqrt(np.var(on) / len(on) + np.var(off) / len(off)):
                state["lag_pause"] = state.get("last_season_seen", 1) + LAG_PAUSE
                state["lag_on"] = []
    except Exception:
        pass


def _lag_dp_price(period, seats_left, state):
    lm = state.get("lag_model")
    if not (LAG_DP and lm and lm["use"] and state.get("logit_fitted", False)) or state.get("last_season_seen", 1) <= state.get("lag_pause", 0):
        return None
    try:
        T, S = TOTAL_SELLING_PERIODS, DEFAULT_TOTAL_CAPACITY
        py, px = np.r_[lm["py"][0], lm["py"], lm["py"][-1]], np.r_[lm["px"][0], lm["px"], lm["px"][-1]]
        b, c, e = lm["b"], lm["c"], np.array(lm["e"]); lo, hi = lm["lo"], max(lm["hi"], lm["lo"] + 1.0)
        theta, floor = np.array(state["logit_theta"]), _price_floor(state)
        fact = np.array([1, 1, 2, 6, 24, 120, 720, 5040], dtype=float); K = np.arange(8); seats = np.arange(S + 1)
        levels = np.linspace(lo, hi, LAG_LEVELS)
        def table(grid, R, t, Vn):                            # value of every (price, expected rival price, seats)
            tau = (t - 1) / float(T - 1)
            lam = _logit_rate(theta, grid[:, None, None], np.maximum(0.1, R[None, :, None] + e[None, None, :]), tau).mean(axis=2)
            pmf = np.exp(-lam)[..., None] * lam[..., None] ** K / fact; pmf[..., -1] = np.maximum(0.0, 1.0 - pmf[..., :-1].sum(-1))
            nxt = np.clip(py[t + 1] + c * (R[None, :] - py[t]) + b * (grid[:, None] - px[t]), lo, hi)
            pos = (nxt - lo) / (hi - lo) * (LAG_LEVELS - 1); i = np.minimum(pos.astype(int), LAG_LEVELS - 2); w = (pos - i)[..., None]
            V = (1 - w) * Vn[i] + w * Vn[i + 1]
            tot = np.zeros(V.shape)
            for k in K:
                sold = np.minimum(k, seats); tot += pmf[..., k, None] * (grid[:, None, None] * sold + V[..., seats - sold])
            return tot
        cache = state.get("lag_cache"); key = (state.get("last_season_seen"), period >= 50, floor, tuple(state["logit_theta"]), round(float(_mono_scale(state)), 3))
        if cache is None or cache["key"] != key:
            grid = np.arange(floor, max(lm["top"], floor + 10.0) + 0.01, 2.0)
            share = np.ones(T + 2) if state.get("last_season_seen", 1) < 3 else np.asarray(_forecast_rival_path(period, state)[1], dtype=float)
            V = np.zeros((T + 2, LAG_LEVELS, S + 1)); Vm = np.zeros((T + 2, S + 1))
            if share[T] < 0.999:
                Vm = _dp_values(theta, 1000.0, period, floor=floor, mono=_mono_scale(state))[0]
            for t in range(T, period, -1):
                v = table(grid, levels, t, V[t + 1]).max(axis=0)
                gone = 1.0 - min(1.0, share[t] / max(share[t - 1], 1e-9))
                V[t] = (1 - gone) * v + gone * Vm[t][None, :]
            cache = {"key": key, "V": V, "from": period}; state["lag_cache"] = cache
        if period < cache["from"]:
            return None
        if period == 1 or not state.get("rival_recent_prices"):
            R = py[period]
        else:
            mine = state.get("my_last_price", px[period - 1]); mine = min(mine, lm.get("cap", 1e9)) if mine < TERMINAL_SOLDOUT_PRICE - 1 else px[period - 1]
            R = py[period] + c * (state.get("rival_last_price", py[period - 1]) - py[period - 1]) + b * (mine - px[period - 1])
        fine = np.arange(floor, max(lm["top"], floor + 10.0) + 0.01, 0.5)
        val = table(fine, np.array([np.clip(R, lo, hi)]), period, cache["V"][period + 1])[:, 0, seats_left]
        state["lag_days"] = state.get("lag_days", 0) + 1
        return float(fine[int(np.argmax(val))])
    except Exception:
        return None


def _poisson_pmf(lam, k, fact):
    """P(D = k) for k = 0..K with the tail lumped into K. lam: array of rates (one per price)."""
    lam = np.atleast_1d(np.asarray(lam, dtype=float))
    pmf = np.exp(-lam)[:, None] * lam[:, None] ** k[None, :] / fact[None, :]
    pmf[:, -1] = np.maximum(0.0, 1.0 - pmf[:, :-1].sum(axis=1))
    return pmf


def _dp_copier_price(period, state):
    """v6.7 copier: DP price with the rival's price equal to ours (it copies us one day later)."""
    seats = int(state.get("seats_left_now", 0))
    cache = state.get("dp_copier_cache")
    if cache is None or cache["theta"] != state["logit_theta"]:
        _, POL = _dp_values(np.array(state["logit_theta"]), 0.0, 1, copier=True)
        cache = {"theta": list(state["logit_theta"]), "POL": POL}
        state["dp_copier_cache"] = cache
    return float(cache["POL"][min(max(period, 1), TOTAL_SELLING_PERIODS)][max(seats, 1)])


def _dp_monopoly_price(period, seats_left, state):
    """Rival sold out: DP price with no rival (it stays sold out for the rest of the season)."""
    if not state.get("logit_fitted", False) or seats_left <= 0:
        return None
    cache = state.get("dp_mono_cache")
    mono = _mono_scale(state)
    if cache is None or cache["season"] != state.get("last_season_seen") or cache["theta"] != state["logit_theta"] \
            or cache.get("mono") != mono:
        V, POL = _dp_values(np.array(state["logit_theta"]), 1000.0, period, mono=mono)
        cache = {"season": state.get("last_season_seen"), "theta": list(state["logit_theta"]), "POL": POL, "mono": mono}
        state["dp_mono_cache"] = cache
    return float(cache["POL"][period][seats_left])


def _rival_follower(state):
    """
    v6.8: (alpha, beta, lo, hi) when the rival follows our price, else None.
    From the reaction model  rival_t = a + c * rival_{t-1} + b * our_{t-1}:  if we hold price p, the rival
    settles at  r(p) = a / (1 - c) + b / (1 - c) * p  (kept inside the range of rival prices seen).
    A follower is a rival with steady-state slope b / (1 - c) >= LEADER_MIN_BETA.
    """
    if _rival_is_copier(state):
        return None
    response = _rival_response(state)
    if response is not None:
        return response                     # v7.3: tested reaction of the rival's price to ours
    if not LEADER_PRICING:
        return None
    model = state.get("rival_model") or {}
    reaction = model.get("reaction")
    if not reaction:
        return None
    a, c, b = reaction
    if c >= 0.95:
        return None
    beta = b / (1.0 - c)
    if beta < LEADER_MIN_BETA:
        return None
    lo, hi = model["range"]
    return (a / (1.0 - c), beta, lo, hi)


def _dp_seat_value(period, seats_left, rival_price, state):
    """mu = value of keeping one more seat after today: V[t+1][s] - V[t+1][s-1].
    Also sets state["dp_price"], today's price."""
    if not state.get("logit_fitted", False) or seats_left <= 0:
        return None
    cache = state.get("dp_cache")
    follower = _rival_follower(state)
    fkey = None if follower is None else (tuple(np.round(np.atleast_1d(follower[0]), 3).tolist()),) + tuple(follower[1:])
    stale = (cache is None or cache["season"] != state.get("last_season_seen") or period - cache["day"] >= DP_REFRESH_DAYS
             or cache["theta"] != state["logit_theta"] or cache.get("follower") != fkey
             or cache.get("floor") != _price_floor(state) or cache.get("mono") != _mono_scale(state))
    if stale:
        if RIVAL_PATH_IN_DP:
            rival, share = _forecast_rival_path(period, state)
            if not RIVAL_SELLOUT_IN_DP:
                share = None
        else:
            recent = state.get("rival_recent_prices", [])
            rival, share = (float(np.mean(recent[-5:])) if recent else float(rival_price)), None
        floor = _price_floor(state)
        mono = _mono_scale(state)
        V, POL = _dp_values(np.array(state["logit_theta"]), rival, period, share, react=follower, floor=floor, mono=mono)
        cache = {"season": state.get("last_season_seen"), "day": period, "theta": list(state["logit_theta"]), "V": V, "POL": POL,
                 "follower": fkey, "floor": floor, "mono": mono}
        state["dp_cache"] = cache
    V = cache["V"]
    state["dp_price"] = float(cache["POL"][period][seats_left])
    if NLP_PRICE and follower is None:
        today = _rival_today(state, rival_price, period)
        state["dp_price"] = _solve_price_today(period, seats_left, today, V[period + 1], state)
    return float(V[period + 1][seats_left] - V[period + 1][seats_left - 1])


def _solve_price_today(period, seats_left, rival_today, value_tomorrow, state):
    """
    Lecture step 4 with capacity: today's price as a one-dimensional nonlinear programme
        max_p  E[ p * min(D, s) + V(t+1, s - min(D, s)) ],   D ~ Poisson(rate(p, rival today))
    The $1 grid finds the right hill, a bounded scalar solver then finds its top. Unlike the cached
    DP policy (rebuilt every DP_REFRESH_DAYS days) this uses today's forecast of the rival price.
    v6.7: rival_today may be several scenarios (forecast + recent forecast errors); the expectation is
    then also taken over them.
    """
    theta = state["logit_theta"]
    tau = (period - 1) / float(TOTAL_SELLING_PERIODS - 1)
    fact = np.array([1, 1, 2, 6, 24, 120, 720, 5040, 40320, 362880], dtype=float)[:DP_KMAX + 1]
    k = np.arange(DP_KMAX + 1)
    sold = np.minimum(k, seats_left)
    future = value_tomorrow[seats_left - sold]

    rivals = np.atleast_1d(np.asarray(rival_today, dtype=float))     # one or more rival scenarios for today

    def pmf_of(prices):
        prices = np.atleast_1d(prices)
        lam = _logit_rate(theta, prices[:, None], rivals[None, :], tau).ravel()
        return _poisson_pmf(lam, k, fact).reshape(len(prices), len(rivals), -1).mean(axis=1)

    def value(price):
        return float(pmf_of(price)[0] @ (price * sold + future))

    on_grid = np.einsum("pk,pk->p", pmf_of(DP_PRICE_GRID), DP_PRICE_GRID[:, None] * sold[None, :] + future[None, :])
    on_grid[DP_PRICE_GRID < _price_floor(state)] = -np.inf
    start = float(DP_PRICE_GRID[int(np.argmax(on_grid))])
    try:
        res = minimize_scalar(lambda q: -value(float(q)), method="bounded", options={"xatol": 0.02},
                              bounds=(max(DP_PRICE_GRID[0], start - 1.0), min(DP_PRICE_GRID[-1], start + 1.0)))
        if np.isfinite(res.x) and -res.fun >= on_grid.max() - 1e-9:
            return round(float(res.x), 1)
    except Exception:
        pass
    return start


# -----------------------------------------------------------------------------
# v6.6: rival price forecast (time series + linear programme), after Bertsimas & Perakis (2001)
# -----------------------------------------------------------------------------
RIVAL_PATH_SEASONS = 10        # seasons of rival prices kept for the per-day profile
RIVAL_MIN_SEASONS = 2          # seasons needed before the forecast replaces the 5-day average
RIVAL_REACT_SEASONS = 3        # seasons used to fit the one-day-ahead reaction model
RIVAL_REACT_MAX_RATIO = 0.7    # reaction model is used only if its error is <= 70% of "yesterday's price"
RIVAL_PATH_IN_DP = True        # DP uses the forecast rival path instead of one held price
RIVAL_SELLOUT_IN_DP = True    # DP also uses the share of seasons the rival was still selling
RIVAL_PATH_IN_SIZING = True    # market sizing uses the forecast path
RIVAL_REACTION_TODAY = True    # today's rival price from the reaction model (else yesterday's)
NLP_PRICE = True               # today's price from a scalar solver on today's forecast
SKIP_SOLD_OUT_RIVAL_DAYS = True  # days on which the rival was sold out are left out of the demand data
COPIER_SEASON_REVENUE = True   # v6.7: copier search ranks held prices by whole-season revenue
COPIER_DP = True               # v6.7: copier price from the DP with rival price = our price ...
COPIER_DP_MAX_M = 150.0        # ... while the fitted willingness-to-pay midpoint m <= $150 (else the search)
RIVAL_UNCERTAINTY_TODAY = True # v6.7: today's price maximises revenue averaged over the rival's recent forecast errors
RIVAL_ERR_WINDOW = 60          # forecast errors kept (days)
RIVAL_ERR_MIN = 20             # errors needed before they are used
COPIER_UNLATCH = True          # v6.8: on days we held our price, a rival price != our price counts against "copier"
COPIER_PRICE_MAX = 80.0        # v6.8: copier DP may price up to $80 (v6.7: $60)
COPIER_DITHER = 8.0            # v6.9: one day a week the copier price goes up $8 so the demand model sees variation ...
COPIER_DITHER_SEASONS = 15     # ... during the first 15 seasons against a copier (then the model has learned)
COPIER_DITHER_EXACT = 0.95     # ... only against an exact copier (>= 95% of checks are copies; our own algorithm is not)
LEADER_PRICING = False         # v6.8, NOT adopted: price as the leader on a following rival's reaction
LEADER_MIN_BETA = 0.5          # ... steady-state slope of the rival's price on ours needed to count as a follower
COOP_PRICING = True            # v6.8: when capacity is slack, offer the price that is best if the rival matches us
COOP_PATIENCE = 3              # ... undercut days before we return to the best reply for the rest of the season
COOP_RETRY = 10                # ... if cooperative seasons earned less than the others, retry every 10 seasons
COOP_MIN_FOLLOW = 0.3          # ... only against a rival that follows our price (reaction slope), or in a floor war


# -----------------------------------------------------------------------------
# v7.3: does the rival's price react to ours? (replaces v7.1-v7.2 mirror signature and follower checks)
# -----------------------------------------------------------------------------
REACT_TEST = True              # v7.3: test the rival's reaction to our price after each season
REACT_SEASONS = 10             # ... seasons used (all kept; with 3, a rival that pushed us to the floor left nothing to learn from)
REACT_MIN_DAYS = 100           # ... paired days needed (rival selling both days, both prices real)
REACT_MIN_T = 4.0              # ... t-statistic of b needed
REACT_MIN_S = 0.2              # ... long-run slope s below this is treated as "no reaction"
REACT_MIN_X_SD = 1.0           # ... our own price must have varied (sd of deviations >= $1), else nothing to learn from


def _reaction_test(own, riv):
    """
    own, riv: (seasons, 100) price paths, NaN where the rival was not selling / our price not real.
    Deviations from each side's median day profile, then least squares  y_t = c1 y_{t-1} + c2 y_{t-2} + b x_{t-1}.
    Returns dict(s, b, c, t, n) or None. The rival's own lag absorbs our reaction to it: if we follow the rival,
    x_{t-1} carries no extra information about y_t, and b is not significant.
    """
    own = np.asarray(own, dtype=float); riv = np.asarray(riv, dtype=float)
    if own.shape != riv.shape or own.ndim != 2:
        return None
    with np.errstate(all="ignore"):
        py = np.nanmedian(riv, axis=0); px = np.nanmedian(own, axis=0)
    y = riv - py[None, :]; x = own - px[None, :]
    yt, yl, yl2, xl = y[:, 2:].ravel(), y[:, 1:-1].ravel(), y[:, :-2].ravel(), x[:, 1:-1].ravel()
    ok = np.isfinite(yt) & np.isfinite(yl) & np.isfinite(yl2) & np.isfinite(xl)
    n = int(ok.sum())
    if n < REACT_MIN_DAYS:
        return None
    if float(np.std(xl[ok])) < REACT_MIN_X_SD:
        return None
    X = np.c_[yl[ok], yl2[ok], xl[ok]]; Y = yt[ok]
    XtX = X.T @ X
    if np.linalg.cond(XtX) > 1e8:
        return None
    coef = np.linalg.solve(XtX, X.T @ Y)
    resid = Y - X @ coef
    sigma2 = float(resid @ resid) / max(1, n - 3)
    se_b = float(np.sqrt(max(sigma2, 1e-12) * np.linalg.inv(XtX)[2, 2]))
    c, b = float(coef[0] + coef[1]), float(coef[2])
    tstat = float(np.clip(b / se_b, -1e6, 1e6))     # an exact rule (rival = our price - $2) gives a huge t
    s = float(np.clip(b / max(0.05, 1.0 - min(c, 0.95)), 0.0, 1.0))
    return {"s": s, "b": b, "c": c, "t": float(tstat), "n": n}


def _rival_response(state):
    """(alpha_by_day, s, lo, hi) for the DP: rival(p, day) = forecast(day) + s * (p - our typical price(day)),
    kept within the rival's observed range; None when the rival does not react (or REACT_TEST is off)."""
    if not REACT_TEST:
        return None
    model = state.get("rival_model") or {}
    resp, prev = model.get("response"), model.get("response_prev")
    sig = lambda r: bool(r) and r["t"] >= REACT_MIN_T and r["s"] >= REACT_MIN_S
    if not (sig(resp) and sig(prev)):
        return None                                      # significant in the last two seasons' fits, not just one
    resp = dict(resp, s=0.5 * (resp["s"] + prev["s"]))
    prof, own_prof = model.get("profile"), model.get("own_profile")
    if prof is None or own_prof is None:
        return None
    a = np.full(TOTAL_SELLING_PERIODS + 2, np.nan)
    a[1:TOTAL_SELLING_PERIODS + 1] = np.asarray(prof, float) - resp["s"] * np.asarray(own_prof, float)
    a[0], a[-1] = a[1], a[TOTAL_SELLING_PERIODS]
    lo, hi = model.get("range", [UNCONSTRAINED_FLOOR, MAX_PRICE])
    return (a, float(resp["s"]), float(lo), float(hi))


def _rival_was_selling(day, state):
    """True if the rival had capacity on that day of this season (unknown days count as selling)."""
    days = state.get("rival_cap_days", [])
    return bool(days[day - 1]) if 1 <= day <= len(days) else True


def _record_rival_capacity(period, has_capacity, state):
    """Remembers for every day of this season whether the rival was selling."""
    if period > TOTAL_SELLING_PERIODS:
        return
    days = state.setdefault("rival_cap_days", [])
    if period == 1:
        del days[:]
    while len(days) < period - 1:
        days.append(True)
    if len(days) == period - 1:
        days.append(bool(has_capacity))


def _store_rival_path(prices_history, state):
    """End of season: keep the rival's and our price per day (nan where the rival was not selling)."""
    if not (isinstance(prices_history, np.ndarray) and prices_history.ndim == 2
            and prices_history.shape[0] >= 2 and prices_history.shape[1] >= TOTAL_SELLING_PERIODS):
        return
    own = np.asarray(prices_history[0, :TOTAL_SELLING_PERIODS], dtype=float)
    rival = np.asarray(prices_history[1, :TOTAL_SELLING_PERIODS], dtype=float)
    days = list(state.get("rival_cap_days", []))[:TOTAL_SELLING_PERIODS]
    days += [True] * (TOTAL_SELLING_PERIODS - len(days))
    selling = np.array(days, dtype=bool) & (rival > 0.0) & (rival < SERVER_SOLDOUT_PRICE_THRESHOLD)
    _calibrate_rival_inventory(own, rival, selling, state)
    state.setdefault("rival_paths", []).append(np.where(selling, rival, np.nan).tolist())
    state.setdefault("own_paths", []).append(own.tolist())
    del state["rival_paths"][:-RIVAL_PATH_SEASONS]
    del state["own_paths"][:-RIVAL_PATH_SEASONS]


def _least_absolute_fit(X, y, bounds):
    """
    min sum |y - X b|  as a linear programme (lecture step 1 / 3):
        min sum(D)   s.t.   y - X b <= D,   -(y - X b) <= D,   D >= 0
    """
    n, m = X.shape
    cost = np.r_[np.zeros(m), np.ones(n)]
    A = np.block([[-X, -np.eye(n)], [X, -np.eye(n)]])
    res = linprog(cost, A_ub=A, b_ub=np.r_[-y, y], bounds=list(bounds) + [(0, None)] * n, method="highs")
    return res.x[:m] if res.status == 0 else None


def _fit_rival_model(state):
    """
    Fits the rival forecast on the stored seasons of this match:
    1. profile[d]  = median rival price on day d (the least-absolute-deviation level per day),
    2. phi         = how much of today's gap to the profile is still there tomorrow (AR(1), in [0, 1]),
    3. share[d]    = share of seasons in which the rival was still selling on day d,
    4. reaction    = (a, c, b) of  rival_t = a + c * rival_{t-1} + b * our_{t-1}, least absolute
                     deviations by linear programming on the last 3 seasons (c, b >= 0).
    """
    paths = np.array(state.get("rival_paths", []), dtype=float)
    if paths.ndim != 2 or paths.shape[0] < RIVAL_MIN_SEASONS:
        return
    try:
        seen = np.isfinite(paths)
        share = seen.mean(axis=0)
        days = np.arange(paths.shape[1])
        has = seen.any(axis=0)
        if has.sum() < 10:
            return
        med = np.array([np.median(paths[seen[:, d], d]) if has[d] else np.nan for d in days])
        profile = np.interp(days, days[has], med[has])
        gap = paths - profile[None, :]
        x, y = gap[:, :-1].ravel(), gap[:, 1:].ravel()
        ok = np.isfinite(x) & np.isfinite(y)
        phi = float(np.clip((x[ok] * y[ok]).sum() / max(1e-9, (x[ok] ** 2).sum()), 0.0, 1.0)) if ok.sum() > 20 else 0.0

        reaction = None
        own = np.array(state.get("own_paths", []), dtype=float)[-RIVAL_REACT_SEASONS:]
        riv = paths[-RIVAL_REACT_SEASONS:]
        r_now, r_prev, p_prev = riv[:, 1:].ravel(), riv[:, :-1].ravel(), own[:, :-1].ravel()
        ok = np.isfinite(r_now) & np.isfinite(r_prev) & (p_prev < TERMINAL_SOLDOUT_PRICE - 1.0)
        if ok.sum() >= 60:
            X = np.c_[np.ones(ok.sum()), r_prev[ok], p_prev[ok]]
            coef = _least_absolute_fit(X, r_now[ok], [(None, None), (0.0, 1.5), (0.0, 1.5)])
            if coef is not None and np.all(np.isfinite(coef)):
                # Keep it only if it clearly beats "same price as yesterday" on these seasons.
                miss_model = np.abs(r_now[ok] - X @ coef).mean()
                miss_naive = np.abs(r_now[ok] - r_prev[ok]).mean()
                if miss_model <= RIVAL_REACT_MAX_RATIO * miss_naive:
                    reaction = [float(v) for v in coef]
        lo, hi = float(np.nanmin(paths)), float(np.nanmax(paths))
        response, own_profile = None, None
        own_all = np.array(state.get("own_paths", []), dtype=float)
        if own_all.ndim == 2 and own_all.shape == paths.shape:
            own_all = np.where(own_all < TERMINAL_SOLDOUT_PRICE - 1.0, own_all, np.nan)
            with np.errstate(all="ignore"):
                op = np.nanmedian(own_all, axis=0)
            if np.isfinite(op).any():
                own_profile = np.interp(days, days[np.isfinite(op)], op[np.isfinite(op)]).tolist()
            response = _reaction_test(own_all[-REACT_SEASONS:], paths[-REACT_SEASONS:])
        lo_, lr_ = state.setdefault("lag_own", []), state.setdefault("lag_riv", [])      # v8.5: a longer memory than the price profile
        lo_.append(list(state["own_paths"][-1])); lr_.append(list(state["rival_paths"][-1])); del lo_[:-LAG_KEEP], lr_[:-LAG_KEEP]
        lo_ = np.array(lo_, dtype=float)
        cap = LAG_CAP * float(np.exp(state.get("logit_ml", state.get("logit_theta", LOGIT_PRIOR))[1])) if LAG_CAP else 1e9
        old, new = state.get("lag_model"), _fit_lag_model(np.minimum(np.where(lo_ < TERMINAL_SOLDOUT_PRICE - 1.0, lo_, np.nan), cap), np.array(lr_, dtype=float), state.get("lag_model"))
        if new is None and old and old.get("use") and len(lo_) >= 3:
            new = old                                                      # v8.6: our price did not move at all: nothing to fit, keep what we know
        elif old and old.get("use") and new and not new["use"] and new["t"] < LAG_MIN_T and new["sd"] < 2.0:
            new = dict(old, py=new["py"], px=new["px"])                    # our price hardly moved: no new evidence, keep what we know
        if new:
            new = dict(new); new["cap"] = cap; new["top"] = min(new["top"], cap)       # v9.0: above what buyers pay nobody buys and the rival does not follow
        state["lag_model"] = new
        prev = (state.get("rival_model") or {}).get("response")
        state["rival_model"] = {"profile": profile.tolist(), "phi": phi, "share": share.tolist(), "response_prev": prev,
                                "reaction": reaction, "range": [lo, hi], "response": response,
                                "own_profile": own_profile}
    except Exception:
        pass


def _rival_today(state, fallback, period):
    """
    Rival price(s) for today's price decision. v6.6: one forecast (reaction model or yesterday's price).
    v6.7: the forecast plus each of the last 60 forecast errors, so that today's price maximises expected
    revenue over what the rival may really charge. Against an unpredictable rival a single guess is often
    far off (data/v6.4 LvrJkv: a rival at a random $5-$87 every day); against a predictable one the errors
    are ~0 and nothing changes.
    """
    today = _forecast_rival_today(state, fallback) if RIVAL_REACTION_TODAY else float(fallback)
    if not RIVAL_UNCERTAINTY_TODAY:
        return today
    state["rival_fc"] = [int(period), float(today)]
    errors = state.get("rival_fc_errors", [])
    if len(errors) < RIVAL_ERR_MIN:
        return today
    return np.clip(today + np.asarray(errors[-RIVAL_ERR_WINDOW:], dtype=float), 0.1, SERVER_SOLDOUT_PRICE_THRESHOLD - 1.0)


def _forecast_rival_today(state, fallback):
    """Rival price today: reaction model on yesterday's two prices; else yesterday's rival price."""
    model = state.get("rival_model")
    if not model or not model.get("reaction"):
        return float(fallback)
    a, c, b = model["reaction"]
    guess = a + c * state.get("rival_last_price", fallback) + b * state.get("my_last_price", fallback)
    lo, hi = model["range"]
    return float(np.clip(guess, lo, hi))


def _rival_rate(theta, r, p, tau):
    """v7.0: the rival's expected sales per day in our choice model (same buyers, same m and b, roles swapped)."""
    n, m, b = np.exp(theta[0]), np.exp(theta[1]), np.exp(theta[2])
    eo = np.exp(np.clip(b * (m - np.asarray(p, dtype=float)), -50, 50))
    er = np.exp(np.clip(b * (m - np.asarray(r, dtype=float)), -50, 50))
    return n * np.exp(theta[3] * np.asarray(tau, dtype=float)) * er / (1.0 + eo + er)


def _calibrate_rival_inventory(own, rival, selling, state):
    """
    v7.0, end of season: how far off was the estimate of the rival's sales? If the rival sold out on day d, it sold
    80 seats by then: ratio = 80 / estimated sales before d. If it never sold out it sold fewer than 80: an upper
    bound 80 / estimated season sales. The scale factor rho multiplies all later estimates.
    """
    if not (RIVAL_INVENTORY_IN_DP and state.get("logit_fitted", False)):
        return
    T = TOTAL_SELLING_PERIODS
    tau = np.arange(T) / float(T - 1)
    ours = np.where(own < SERVER_SOLDOUT_PRICE_THRESHOLD, own, 1000.0)
    rate = np.where(selling, _rival_rate(state["logit_theta"], np.where(selling, rival, 1000.0), ours, tau), 0.0)
    out = np.where(~selling)[0]
    gone = out[out > 0]
    if len(gone) and selling[:gone[0]].all() and not selling[gone[0]:].any():
        cum = rate[:gone[0]].sum()
        if cum > 5.0:
            state.setdefault("rinv_ratios", []).append(float(DEFAULT_TOTAL_CAPACITY / cum))
    elif selling.all():
        cum = rate.sum()
        if cum > 5.0:
            state.setdefault("rinv_bounds", []).append(float(DEFAULT_TOTAL_CAPACITY / cum))
    for key in ("rinv_ratios", "rinv_bounds"):
        if key in state:
            del state[key][:-10]


def _rival_still_selling(period, path, state):
    """
    v7.0: P(rival still has seats on day d | it has seats today) for every day d, from its estimated remaining
    seats: sold so far ~ Poisson(rho * estimated sales), later sales at its forecast prices against our current
    price. None until the estimate is calibrated on RIVAL_INV_MIN_SEASONS seasons in which the rival sold out.
    """
    ratios = state.get("rinv_ratios", [])
    if not (RIVAL_INVENTORY_IN_DP and state.get("logit_fitted", False) and len(ratios) >= RIVAL_INV_MIN_SEASONS):
        return None
    rho = float(np.clip(np.median(ratios), 0.3, 3.0))
    bounds = state.get("rinv_bounds", [])
    if len(bounds) >= 2:
        rho = min(rho, float(np.clip(np.median(bounds), 0.3, 3.0)))
    T = TOTAL_SELLING_PERIODS
    days = np.arange(T + 2)
    tau = np.clip((days - 1) / float(T - 1), 0.0, 1.0)
    ours = float(state.get("my_last_price", DEFAULT_RIVAL_PRICE))
    ours = ours if ours < SERVER_SOLDOUT_PRICE_THRESHOLD else 1000.0
    rate = _rival_rate(state["logit_theta"], path, ours, tau)
    rate[: max(period, 0)] = 0.0
    later = np.concatenate([[0.0], np.cumsum(rate)[:-1]])          # expected sales from today up to day d - 1
    past = rho * state.get("rinv_cum", 0.0)
    cap = DEFAULT_TOTAL_CAPACITY - 1
    now = max(poisson.cdf(cap, past), 1e-6)
    share = np.clip(poisson.cdf(cap, past + rho * later) / now, 0.0, 1.0)
    share[: period + 1] = 1.0
    return share


def _forecast_rival_path(period, state):
    """
    Forecast of the rival's price for every day (array indexed by day 1..100; entries before
    `period` are unused) and the share of seasons the rival was still selling, given it sells today.
        rival[d] = profile[d] + phi^(d - t) * (rival today - profile[t])
    Before RIVAL_MIN_SEASONS seasons are stored: the 5-day average held flat (as in v6.5).
    """
    T = TOTAL_SELLING_PERIODS
    recent = state.get("rival_recent_prices", [])
    last = float(state.get("rival_last_price", DEFAULT_RIVAL_PRICE))
    model = state.get("rival_model")
    path = np.full(T + 2, float(np.mean(recent[-5:])) if recent else last)
    share = np.ones(T + 2)
    if not model:
        return path, share
    profile = np.r_[np.nan, model["profile"], model["profile"][-1]]      # index = day
    today = last if (recent and period > 1) else float(profile[min(max(period, 1), T)])
    days = np.arange(T + 2)
    ahead = np.maximum(0, days - period)
    here = min(max(period - 1, 1), T) if (recent and period > 1) else min(max(period, 1), T)
    path = profile + model["phi"] ** np.maximum(1, days - here) * (today - profile[here])
    path[0] = path[1]
    path = np.clip(path, 0.1, SERVER_SOLDOUT_PRICE_THRESHOLD - 1.0)
    sell = np.r_[1.0, model["share"], model["share"][-1]]
    base = max(sell[min(max(period, 1), T)], 1e-6)
    share = np.where(ahead > 0, np.clip(sell / base, 0.0, 1.0), 1.0)
    est = _rival_still_selling(period, path, state)
    if est is not None:
        share = RIVAL_INV_BLEND * est + (1.0 - RIVAL_INV_BLEND) * share
    return path, share


# -----------------------------------------------------------------------------
# v7.7: monopoly demand learned from our own monopoly days (lecture "exploit competitor out of stock")
# -----------------------------------------------------------------------------
MONO_LEARN = True
MONO_PRIOR_SALES = 30.0        # the model's monopoly demand counts like 30 seats of evidence
MONO_SCALE_RANGE = (0.5, 1.5)


def _learn_monopoly_demand(period, my_prev_price, last_demand, demand_history, state):
    """Yesterday the rival had sold out: add our real sales and the choice model's monopoly forecast
    (rival removed, buyers choose us or nobody) to running totals. Days when seats ran short are left out."""
    if not (MONO_LEARN and state.get("logit_fitted", False)) or last_demand is None or _rival_was_selling(period - 1, state):
        return
    if my_prev_price >= SERVER_SOLDOUT_PRICE_THRESHOLD or demand_history is None:
        return
    before = DEFAULT_TOTAL_CAPACITY - float(np.sum(np.asarray(demand_history, dtype=float)[:-1]))
    if before < 3:
        return
    tau = (period - 2) / float(TOTAL_SELLING_PERIODS - 1)
    state["mono_sold"] = state.get("mono_sold", 0.0) + float(last_demand)
    state["mono_pred"] = state.get("mono_pred", 0.0) + float(_logit_rate(np.array(state["logit_theta"]), my_prev_price, 1000.0, tau))


def _mono_scale(state):
    """Real / forecast monopoly sales, shrunk towards 1 (the model) by MONO_PRIOR_SALES, rounded to 0.05."""
    if not MONO_LEARN:
        return 1.0
    s = (state.get("mono_sold", 0.0) + MONO_PRIOR_SALES) / (state.get("mono_pred", 0.0) + MONO_PRIOR_SALES)
    return float(np.round(np.clip(s, *MONO_SCALE_RANGE) * 20) / 20)


# -----------------------------------------------------------------------------
# v8.3: dynamic programme over OUR seats and the RIVAL's seats. We never see its seats, but its sales follow from the demand model:
# real sales / model sales = 0.92 on average, sd 0.06 (186 matches, estimated from its sell-out days), so the estimate works from the first
# seasons on. Not against copiers and rivals that follow our price (they have their own plans).
# -----------------------------------------------------------------------------
SEAT_DP = True
SEAT_FOLLOWER_GAIN = 0.30                                    # v8.8: against a rival that follows us only if they are worth 30% (None: never)
SEAT_FROM_SEASON = 3                                         # two seasons give the rival's usual price per day
SEAT_RHO, SEAT_RHO_WEIGHT, SEAT_RHO_SD = 0.93, 4.0, 0.06      # prior of real / model sales of the rival, its weight in seasons, its spread
SEAT_STEP = 2.5                                              # $ price steps of the plan; today's price is then searched in $0.5 steps
SEAT_REPLAN_DAY = 50
SEAT_PAUSE = 12
SEAT_MIN_GAIN = 0.03                                         # only if the rival's limited seats are worth at least 3% of our revenue; else as v8.2


def _seat_rho(state):
    ratios = [float(np.clip(x, 0.6, 1.3)) for x in state.get("rinv_ratios", [])]
    rho = (SEAT_RHO * SEAT_RHO_WEIGHT + sum(ratios)) / (SEAT_RHO_WEIGHT + len(ratios))
    bounds = state.get("rinv_bounds", [])                     # seasons in which it did not sell out: its sales stayed below 80
    return min(rho, max(0.5, float(np.median(bounds)))) if len(bounds) >= 2 else rho


def _seat_dp_values(theta, rival, rho, start, grid, mono):
    """V[t][x, y]: expected revenue from day t on with x of our seats and y of the rival's seats left (y = 0: we are alone)."""
    S, K = DEFAULT_TOTAL_CAPACITY, DP_KMAX
    fact = np.array([1, 1, 2, 6, 24, 120, 720, 5040, 40320, 362880], dtype=float)[:K + 1]
    k = np.arange(K + 1); seats = np.arange(S + 1); sold = np.minimum(k[:, None], seats[None, :]).astype(float)
    alone = _dp_values(theta, 1000.0, start, floor=float(grid[0]), mono=mono)[0]
    V = np.zeros((TOTAL_SELLING_PERIODS + 2, S + 1, S + 1), dtype=np.float32)
    for t in range(TOTAL_SELLING_PERIODS, start - 1, -1):
        tau = (t - 1) / float(TOTAL_SELLING_PERIODS - 1); r = float(rival[t]); N = V[t + 1]
        lam = _logit_rate(theta, grid, r, tau); myopic = grid * lam
        last = max(int(np.argmax(myopic)), int(np.sum(lam > 0.004)))                # prices at which nobody buys are all the same: keep the first
        g = grid[:last + 1]
        pu = _poisson_pmf(_logit_rate(theta, g, r, tau), k, fact).astype(np.float32)
        pr = _poisson_pmf(rho * _rival_rate(theta, r, g, tau), k, fact).astype(np.float32)
        W = pr[:, 0, None, None] * N[None]
        for d in range(1, K + 1):
            W[:, :, d + 1:] += pr[:, d, None, None] * N[None, :, 1:S + 1 - d]        # the rival sells d and still has seats
            W[:, :, 1:d + 1] += pr[:, d, None, None] * N[None, :, :1]                 # it sells its last seat
        tot = pu[:, 0, None, None] * W
        for d in range(1, K + 1):
            tot[:, d:, :] += pu[:, d, None, None] * W[:, :S + 1 - d, :]
            tot[:, :d, :] += pu[:, d, None, None] * W[:, :1, :]
        tot += (g[:, None] * (pu @ sold))[:, :, None].astype(np.float32)
        V[t] = tot.max(axis=0); V[t][:, 0] = alone[t]
    return V


def _seat_dp_price(period, seats_left, state):
    if not SEAT_DP or seats_left <= 0 or not state.get("logit_fitted", False) or state.get("last_season_seen", 1) < SEAT_FROM_SEASON \
            or state.get("last_season_seen", 1) <= state.get("seat_pause", 0) or not state.get("rival_model") or (SEAT_FOLLOWER_GAIN is None and _rival_follower(state) is not None):
        return None
    try:
        T, S, K = TOTAL_SELLING_PERIODS, DEFAULT_TOTAL_CAPACITY, DP_KMAX
        theta, floor, rho = np.array(state["logit_theta"]), _price_floor(state), _seat_rho(state)
        key = (state.get("last_season_seen"), period >= SEAT_REPLAN_DAY, floor, tuple(state["logit_theta"]), round(float(_mono_scale(state)), 3))
        cache = state.get("seat_cache")
        if cache is None or cache["key"] != key:
            path = _forecast_rival_path(period, state)[0]
            most = rho * (state.get("rinv_cum", 0.0) + sum(float(_rival_rate(theta, float(path[t]), np.array([100.0]), (t - 1) / float(T - 1))[0]) for t in range(period, T + 1)))
            if most + 3.0 * np.sqrt(most + (SEAT_RHO_SD * most) ** 2) < S:
                state["seat_cache"] = {"key": key, "worth": False}           # v8.6: it cannot sell out even with us at $100: no plan needed
                return None
            cache = {"key": key, "V": _seat_dp_values(theta, path, rho, period, np.arange(floor, 100.01, SEAT_STEP), _mono_scale(state))}
            never = _dp_values(theta, path, period, floor=floor)[0][period][seats_left]
            y0 = int(np.clip(round(S - rho * state.get("rinv_cum", 0.0)), 1, S))
            cache["worth"] = bool(cache["V"][period][seats_left, y0] > (1.0 + (SEAT_MIN_GAIN if _rival_follower(state) is None else SEAT_FOLLOWER_GAIN)) * never)
            state["seat_cache"] = cache
        if not cache["worth"]:
            return None
        N = cache["V"][period + 1]
        k = np.arange(K + 1); fact = np.array([1, 1, 2, 6, 24, 120, 720, 5040, 40320, 362880], dtype=float)[:K + 1]
        gone = rho * state.get("rinv_cum", 0.0); sd = np.sqrt(gone + (SEAT_RHO_SD * gone) ** 2 + 0.05)
        y = np.arange(1, S + 1); w = np.exp(-0.5 * ((S - gone - y) / sd) ** 2) if gone < S + 2 * sd else (y == 1).astype(float)
        w /= w.sum()                                                         # how likely y rival seats are, given that it still sells
        after = np.stack([N[:, np.maximum(y - d, 0)] @ w for d in k])         # value of tomorrow [rival sells d today, our seats]
        grid = np.arange(floor, 100.01, 0.5); tau = (period - 1) / float(T - 1)
        riv = np.atleast_1d(np.asarray(_rival_today(state, state.get("rival_last_price", DEFAULT_RIVAL_PRICE), period), dtype=float))
        if len(riv) > 9: riv = np.quantile(riv, np.linspace(0.05, 0.95, 9))
        sold = np.minimum(k, seats_left); tot = np.zeros(len(grid))
        for r in riv:
            pu = _poisson_pmf(_logit_rate(theta, grid, r, tau), k, fact); pr = _poisson_pmf(rho * _rival_rate(theta, r, grid, tau), k, fact)
            tot += grid * (pu @ sold) + ((pr @ after[:, seats_left - sold]) * pu).sum(axis=1)
        state["seat_days"] = state.get("seat_days", 0) + 1
        return float(grid[int(np.argmax(tot))])
    except Exception:
        return None


def _audit_seat_season(prices, sold, state):
    """As _audit_lag_season: if the last 6 seasons with this plan earned less than the last 8 without it by more than one standard error,
    12 seasons without it follow, then a new try."""
    try:
        revenue = float(np.dot(np.asarray(prices, dtype=float)[0, :TOTAL_SELLING_PERIODS], np.asarray(sold, dtype=float)[:TOTAL_SELLING_PERIODS]))
        used = state.get("seat_days", 0) >= 20
        state["seat_days"] = 0
        if state.get("last_season_seen", 1) == 1:
            return                                             # season 1 is still learning the market
        state.setdefault("seat_on" if used else "seat_off", []).append(revenue)
        on, off = state.get("seat_on", [])[-6:], state.get("seat_off", [])[-8:]
        if used and len(on) == 6 and len(off) >= 4 and np.mean(on) < np.mean(off) - np.sqrt(np.var(on) / len(on) + np.var(off) / len(off)):
            state["seat_pause"] = state.get("last_season_seen", 1) + SEAT_PAUSE
            state["seat_on"] = []
    except Exception:
        pass
