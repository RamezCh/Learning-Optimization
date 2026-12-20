# Run 8 (20.12.2026): v7.8 (DeftDalmatian), v7.8x with the model retrained on run 7 (AirborneTody, ProficientCivet)

24 matches per account, different rivals (6 of 20 rivals met by more than one account). Revenue / oracle (O1, $1 floor):

| Account (version) | Whole match | Season 1 | Seasons 2-100 |
| :--- | :---: | :---: | :---: |
| DeftDalmatian (v7.8) | 96.8% | 79.3% | 97.0% |
| ProficientCivet (v7.8x) | 95.4% | 87.4% | 95.5% |
| AirborneTody (v7.8x) | 94.3% | 76.7% | 94.4% |

Runs 7 + 8 pooled: v7.8 96.6% (50 matches), v7.8x 95.2% (74), v7.7 95.8% (26). Seasons 2-100 with a rival sell-out:
v7.8 98.8%, v7.8x 96.5%.

Is the difference the XGBoost forecast? No:
* Test bed on the same 72 run-8 matches (50 seasons, `tb_ml_run8.*`): v7.8x vs v7.8 -0.06%, worst match -1.2%, 70 matches
  within +-1%. The run-7 test bed gave -0.04 to +0.11%. The live gap comes from the matches each account drew:
  AirborneTody's largest gap, i5eMCA (SaffronDolphin, $103k), is identical in the test bed with and without the model.
* The forecast itself, live and out of sample (model trained on runs up to run 7, scored on run 8): Brier 0.0216 -> 0.0162
  (-25%); decision day <= 30: -21%, >= 50: -22%.

Largest gaps: i5eMCA (we priced ~$51 while SaffronDolphin was still selling, the oracle ~$63; it sells out every season),
3VP6nK (NoisyMammoth, 38%), 3rp5rq (ActiveTrout again, 82%).
