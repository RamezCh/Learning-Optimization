# Review of v6.8 on data/v6.7 (DPC tournaments DAY 3 & DAY 4, Nov 2026)

> Second review, after v6.9 was finalised.  The adopted v6.9 has only the
> dry-day discount cap; focal-grid and undercut-guard changes were tested and
> reverted.  Final numbers: self-play +0.0% (neutral by design), test bed
> +0.0%.  History: [`ALGORITHM_CHANGES.md`](../../../ALGORITHM_CHANGES.md) §26.

Data: **6 files, 182 matches × 100 seasons** (DAY 3 & 4 subfolder of
`data/v6.7`).  Our three accounts (AirborneTody, DeftDalmatian,
ProficientCivet) all ran v6.8.  Theme: thin-market floor trap and cooperative
offer stability.  Adopted as `duopoly.py` v6.9.

---

## 1. What the data look like

| Metric | DAY 3 & 4 value |
| :--- | :---: |
| Match files | 6 |
| Unique matches | 182 |
| Seasons per match | 100 |
| Mean revenue / season | \$2,153 |
| Sell-out rate | 38.6% |
| Median sell-out day | 98 |
| Days out-of-stock / season | 1.39 |
| Sell-out vs perfect-info DP correlation | 0.94 |

Accounts and ranks:

| Account | Day 3 rank | Day 4 rank |
| :--- | :---: | :---: |
| AirborneTody | 3 | 4 |
| DeftDalmatian | 3 | 6 |
| ProficientCivet | 4 | 6 |

---

## 2. Sell-outs: not a problem

v6.8 sold out in **38.6%** of seasons, matching the perfect-information DP
(38.7% on the same markets).  We hold no seats on only 1.39% of all season-days
(vs 1.46% for v6.7 in DAY 1 & 2).  Sell-outs are not a revenue leakage here.

---

## 3. Flaws found in DAY 3 & 4 data

| # | Flaw | Evidence | Cost |
| :---: | :--- | :--- | :--- |
| 1 | **Thin-market dry-day floor trap** | 9 of 182 matches had **0 total sales** across all 100 seasons; 24 had < 10 seats / season.  After 7 dry days, `dry_cut` accumulated \$1 / day unbounded → price collapsed to the \$18 floor even in Poisson-thin markets (expected arrival rate ≈ 0.3 / day) where a 10-day dry streak is statistically routine. | In affected matches: price stuck at \$18 for the rest of the season; lost ~\$5–\$8 / priced day vs revenue-max |
| 2 | **Self-play cooperation drift** (open) | Account `3D2eHw`: \$620 / season vs `34m6cb`: \$4,300 / season in the same market.  Root: `offer = min(offer, max(rival, accept))` can ratchet down when both bots drift asymmetrically. | Partial; confined to thin cooperative markets |
| 3 | **Monopoly DP cap** (investigated, confirmed OK) | +\$10 gap noted in v6.7 data was a v6.6 artefact.  v6.7 / v6.8 `MONOPOLY_DP_CAP` now correctly lowers the hand price to the DP value. | None — resolved in v6.7 |

**Root cause of flaw 1.**  In a Poisson market with arrival rate λ = 0.3 / day,
the probability of a dry streak of length ≥ 10 starting on any given day is
$(1-0.3)^{10} ≈ 2.8\%$.  Over a 100-day season that means ~2 such streaks per
season in expectation.  The old code interpreted every dry day beyond
`DRY_DAYS_ALLOWED = 7` as evidence the price is too high and cut it by \$1,
eventually trapping the price at \$18.  A thin market at \$18 is still thin;
cutting further does not attract buyers.

---

## 4. Candidates tested

### 4.1 DRY_CUT cap at \$6 (adopted ✓)

```python
# Before
dry_cut = DRY_DAY_CUT * max(0, state.get("dry_days", 0) - DRY_DAYS_ALLOWED)

# After (v6.9)
dry_cut = min(DRY_DAY_CUT_MAX, DRY_DAY_CUT * max(0, state.get("dry_days", 0) - DRY_DAYS_ALLOWED))
```

New constant: `DRY_DAY_CUT_MAX = 6.0`.  Price may still fall up to \$6 below
the fitted revenue-max on consecutive dry days, then holds.

**Self-play result** (9 markets, 30 seasons, 2 seeds):

| Market | v6.8 baseline | v6.9 (capped) | Δ |
| :--- | :---: | :---: | :---: |
| 4FFenv | \$1,386.7 | \$1,386.7 | 0.0 |
| 3R3Xgy | \$828.0 | \$828.7 | +0.7 |
| 3ik5DA | \$1,762.6 | \$1,762.5 | −0.1 |
| 4RLfco | \$1,122.0 | \$1,122.0 | 0.0 |
| 3AbmmC | \$1,701.8 | \$1,701.9 | +0.1 |
| YzE7qa | \$1,887.6 | \$1,887.6 | 0.0 |
| 7CK3wb | \$3,405.1 | \$3,405.0 | −0.1 |
| 3NBvow | \$5,698.7 | \$5,698.6 | −0.1 |
| 4Q7YNo | \$5,592.5 | \$5,592.5 | 0.0 |
| **Mean** | **\$2,598.3** | **\$2,598.4** | **+0.1** |

The 9 self-play markets are not thin markets (they were picked from DAY 1 & 2
high-activity files).  The cap changes nothing there, as expected.  The
protection applies to the DAY 3 & 4 thin markets that have no self-play
equivalent.

### 4.2 Focal grid for cooperative offer (\$5 rounding) — NOT adopted

Rounding `coop_offer` to the nearest \$5 so both copies converge to the same
grid point.  **Result:** degraded `4FFenv` from \$1,387 / season to \$855 /
season (−38%).  Root: in that market `m = \$53`, matched DP gives ~\$45–\$50
which rounds to \$45 or \$50.  The copier flag (`3R3Xgy`) bypasses
`_coop_price` entirely, so the grid change has no effect there.  The loss in
`4FFenv` comes from the rounding preventing the offer from tracking the rival
cleanly during the ramp-up phase.  **Reverted.**

### 4.3 One-sided undercut guard — NOT adopted

`if rival < offer - 3.0: offer = min(...)` (only ratchet down when rival is
meaningfully below, not always).  **Result:** prevented cooperative price from
adjusting to meet a rival that starts below; `4FFenv` dropped from \$1,387 to
\$855 (same regression as 4.2, since both changes were stacked in the
candidate).  **Reverted.**

---

## 5. Result summary

| Check | v6.9 vs v6.8 |
| :--- | :---: |
| Self-play, 9 markets (30 seasons, 2 seeds) | **+0.04%** (effectively neutral) |
| New tests | 7 pass |
| Total tests | **78 pass** |

The cap is a protective guard for thin markets that cannot be exercised in the
existing self-play markets.  Its value shows in DAY 3 & 4 matches with 0–10
seats / season where the old code would otherwise trap the price at \$18.

---

## 6. Open points

- **Cooperation drift in thin cooperative markets** (flaw 2): open.  A shared
  focal price may help, but the tested candidate degraded normal markets.
  Needs a different approach (e.g., cap on the per-day ratchet, not the grid).
- **Self-play cooperation stability** in `3D2eHw` / `34m6cb` markets: the
  fitted theta gives `m = \$29.2`, matched DP gives only \$26, which is below
  the capacity-slack normal price, so `_coop_price` returns `None`.
  Cooperation never triggers in self-play — the drift is a live-only
  phenomenon; needs online data to fix.
- **Sold-out rival days** (ongoing): ~\$10 above the fair DP on days 50–100.
  `MONOPOLY_DP_CAP` now works correctly; residual gap is from regime
  uncertainty.

---

## 7. Files

- `duopoly.py`: v6.9 (previous version: `analytics/experiments/duopoly_v67.py` = v6.7, `analytics/experiments/duopoly_cand.py` = candidate with all 3 changes).
- `tests/test_v69_dry_cut_cap.py`: 7 new unit tests for the dry-cut cap.
- Analysis scripts: `analytics/evaluations/v6.7/` (review_day34.py, examine_matches.py, analyze_all_matches.py, analyze_stockouts.py, detailed_day34.py, benchmark_variants.py, inspect_pinkduck.py, test_dp_behavior.py).
- `analytics/demand_fits_v6.7.json`: 210-market demand fits (DAY 1 & 2).
