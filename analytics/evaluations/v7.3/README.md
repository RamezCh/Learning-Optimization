# Run 3 (`data/v7.3`, played by v7.3) and v7.4

| File | What it is |
| :--- | :--- |
| `oracle_v7.3.csv`, `oracle_days_v7.3.csv.gz`, `demand_fits_v7.3.json` | Oracle per match-season and fitted demand per match (`analytics/oracle.py --data v7.3`) |
| `replay_v73_run3.*` | Test bed replay of v7.3 on run 3: $9.20M vs $9.08M real (+1.35%) |
| `demand_calibration_v73dd.py`, `demand_oos_v73dd.csv.gz` | Demand model fitted on seasons 1-50, tested on 51-100 (DeftDalmatian): R² per day 0.167, best possible 0.170, bias -0.9% |
| `floor_trace.py`, `ftrace_uCtFmD.csv` | Floor and fitted m per season: uCtFmD's m jumps from $12 to the $35 prior, floor back to $18, 0 sales |
| `resp_trace.py`, `rtrace_494U5Y.csv` | Reaction test active in 2% of seasons in 494U5Y |
| `v74_*` | v7.4 (cheap-rival low floor) vs v7.3: test beds on v7.3 / v7.1 / v7 / v6.9, simulated rivals, undercutting rival |
| `equiv.py` | Checks that `duopoly.py` v7.4 gives the same prices as the tested variant |

Live result, DeftDalmatian, 10 matches (own accounts left out): 95.6% of the oracle, season 1 85% (runs 1-2 with v6: 93.9%, 72%).
See `ALGORITHM_CHANGES.md` §31.
