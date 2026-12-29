# Hand-off, 29 December 2026

## Where we are
- **Live now:** v8.7 on ProficientCivet and AirborneTody, v8.6 on DeftDalmatian (uploaded 28 December).
- **Ready to upload:** v8.8, `upload_run13/v8.8_new/duopoly.py` (same as `experiments/duopoly_v88.py`). All tests pass, 0.7 s max per call.
- **Suggested:** v8.8 on DeftDalmatian (replaces v8.6), v8.7 stays on the other two. Then v8.8 can be compared live with v8.7.

## What v8.8 changes
While both airlines are cheap, sales only show who is cheaper, not how much buyers would pay at most. The estimate stayed far too low (qChSsD: $40, really about $80).
v8.8 plays a few test seasons with higher prices and usually finds the real limit after one of them. Numbers and limits: `CHANGELOG.md`.

## Next steps
1. When new results arrive: put the folder in `data/`, run `python analytics/evaluate_run.py "<folder>"`, compare v8.8 with v8.7. Check whether test seasons (from season 3 on) paid off.
2. Matches where v8.8 is still weak in simulation: 3YUber (-11%), 3rfhGw (-7%), 3VQ5EM (-9%). EsT4tC and 4QFYSj still earn less than a constant price.
3. Not explained yet: StirringWombat (4Vdpso, pvCkoE).
4. Presentation (19 January): slide 21 says our model does not need price tests. That holds for its point (XGBoost asking $95), but v8.8 now tests higher prices too. Adjust the sentence before the talk.

## Tools
- `analytics/rule_study/rules.py`: switch rules on and off. `constant_price.py`: where a constant price beats us. `summary.py`: table. Needs Linux and gcc. Set `OMP_NUM_THREADS=1`: much faster.
- `analytics/evaluate_run.py`, `followers.py`, `seat_rivals.py`: evaluation and test benches.
