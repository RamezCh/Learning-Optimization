# Run 7 (16.12.2026): v7.8 (DeftDalmatian), v7.8x = v7.8 + XGBoost rival sell-out forecast (AirborneTody), v7.7 (ProficientCivet)

26 matches per account, one tournament each, different rivals (no rival faced by all three; DeftDalmatian and
AirborneTody met each other in sw2t4f). Revenue / oracle (O1, $1 floor); `run7_eval.csv` from `../run6_eval.py 16_12_2026`.

| Account (version) | Whole match | Season 1 | Seasons 2-100 | Cheap-rival matches (rival median < $25) | Seasons with a rival sell-out (2-100) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| DeftDalmatian (v7.8) | 96.4% | 86.8% | 96.5% | 84.7% (6) | 98.2% |
| AirborneTody (v7.8x) | 95.9% | 81.1% | 96.1% | 89.0% (12) | 98.3% |
| ProficientCivet (v7.7) | 95.8% | 83.7% | 95.9% | 94.4% (8) | 93.2% |

Largest gap: ProficientCivet 4JhPdc (ActiveTrout at ~$80, $113k = 15% of that match): we priced ~$82 and sold out on
day ~99 in 76 of 100 seasons; the offline fit puts the willingness to pay at $1,179 (the algorithm caps m at $150) and the
oracle prices $100. We never priced near $100 there, so the data cannot confirm that buyers would pay it.
