# Hand-off, 29 December 2026

## Where we are
- **Live now:** v8.7 on ProficientCivet and AirborneTody, v8.6 on DeftDalmatian (uploaded 28 December).
- **Ready to upload:** v8.9, `upload_run13/v8.9_new/duopoly.py` (same as `experiments/duopoly_v89.py`). It is v8.8 plus one small change. All tests pass.
- **Suggested:** v8.9 on DeftDalmatian (replaces v8.6 or v8.8), v8.7 stays on the other two. Then v8.9 can be compared live with v8.7.

## What v8.8 and v8.9 change
While both airlines are cheap, sales only show who is cheaper, not how much buyers would pay at most. The estimate stayed far too low (qChSsD: $40, really about $80).
v8.8 plays a few test seasons with higher prices and usually finds the real limit after one of them. Numbers and limits: `CHANGELOG.md`.

## Next steps
1. When new results arrive: put the folder in `data/`, run `python analytics/evaluate_run.py "<folder>"`, compare v8.9 with v8.7. Check whether test seasons (from season 3 on) paid off.
2. Still weak in simulation: 3VQ5EM and 3rfhGw (worse than v8.7), EsT4tC and 4QFYSj (less than a constant price).
3. Not explained yet: StirringWombat (4Vdpso, pvCkoE).
4. Presentation (19 January): slide 21 is corrected (29 December). Nothing open.

## Tools
- `analytics/rule_study/rules.py`: switch rules on and off. `constant_price.py`: where a constant price beats us. `summary.py`: table. Needs Linux and gcc. Set `OMP_NUM_THREADS=1`: much faster.
- `analytics/evaluate_run.py`, `followers.py`, `seat_rivals.py`: evaluation and test benches.
