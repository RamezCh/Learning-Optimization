# Hand-off, 30 December 2026

## Where we are
- **Live in run 13:** v8.9 on DeftDalmatian, v8.7 on AirborneTody and ProficientCivet.
- **Ready to upload:** v9.0, `upload_run14/v9.0_new/duopoly.py` (same as `experiments/duopoly_v90.py`).
- **Suggested:** v9.0 on DeftDalmatian and AirborneTody, v8.7 stays on ProficientCivet for comparison.

## Next steps
1. New results: put the folder in `data/`, run `python analytics/evaluate_run.py "<folder>"`, compare v9.0 with v8.7.
2. Check that no match has many days above 1.3 times what buyers pay.
3. Still weak: small markets (under 1 buyer a day), StirringWombat (4Vdpso, pvCkoE), 3VQ5EM, 3rfhGw, EsT4tC, 4QFYSj.
4. Presentation (19 January): nothing open.

## Tools
- `analytics/rule_study/rules.py`: switch rules on and off. `constant_price.py`: where a constant price beats us. `summary.py`: table. Needs Linux and gcc. Set `OMP_NUM_THREADS=1`: much faster.
- `analytics/evaluate_run.py`, `followers.py`, `seat_rivals.py`: evaluation and test benches.
