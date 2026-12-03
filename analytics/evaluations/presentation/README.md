# Presentation evaluation (December 2026)

Numbers and figures for the 15-minute presentation. In the slides the current `duopoly.py` (v7.3) is **v7**;
every earlier version is **v6**. Run 1 = `data/v7`, run 2 = `data/v7.1`, DeftDalmatian only, matches against
our own accounts (ProficientCivet, AirborneTody) left out: 21 matches (14 + 7).

| File | What it is | Result |
| :--- | :--- | :--- |
| `dp_offline.py`, `dp_offline.csv` | Same fitted demand model and rival forecast, with DP vs best single-day price every day; exact expected revenue against each season's logged rival prices | +8.9% with DP; better in 45% of seasons, worse in 1%; 12 matches equal |
| `nodp73.py`, `tb_nodp73_*.csv` | Test bed: v7.3 vs v7.3 with only the DP switched off | +6.3%, no match worse, gains in 6 of 21 |
| `s1_UbkncK.csv` | Season 1 of UbkncK replayed through the algorithm (which part set each price) | 75% of the oracle; 65 seats sold vs about 78 for the oracle |

Figures: `analytics/evaluations/v6.9/deck_figures.py deck16` writes `imgs/deck/*_v7.png`, `dp_offline.png`, `with_without_v7.png`.
Oracle shares (21 matches): 93.9% of the oracle ($1 floor), 97.6% of the fair oracle, 94.1% from season 2, 72.0% in season 1.
