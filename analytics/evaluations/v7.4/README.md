# Run 4 (`data/v7.4`): v7.4 live

| File | What |
| :--- | :--- |
| `oracle_v7.4.csv`, `oracle_days_v7.4.csv.gz`, `oracle_v7.4.log` | Oracle per match/season (`analytics/oracle.py --data v7.4`) |
| `demand_fits_v7.4.json` | Demand model fitted on all 100 seasons of each match (test-bed buyers) |
| `replay_lowfloor_vs_18.csv` | DeftDalmatian matches replayed with v7.3 ($18 floor) vs v7.4 (lower floor), same buyers |

DeftDalmatian, 7 matches (2 against our own accounts left out): 96.1% of the oracle (run 3: 95.6%), season 1 71% (run 3: 85%, same season-1 rules). Rival at $2 that kept selling (CherubicAgama): 90% and 97% (run 3, cheap rivals at the $18 floor: 1-78%). Replay with the same buyers: holding $18 would have earned $62k instead of $81k (i6mPKf) and $21k instead of $22k (3p9F8x). No errors, slowest day 0.21 s.
