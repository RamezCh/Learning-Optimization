set -x
cd /home/claude/lo
V68=analytics/experiments/duopoly_v68.py
python3 analytics/testbed.py --data v6.8 --out analytics/evaluations/v6.8/e69_tb68.csv --compare $V68 > analytics/evaluations/v6.8/e69_tb68.log 2>&1
python3 analytics/testbed.py --data v6.7 --seasons 20 --out analytics/evaluations/v6.8/e69_tb67.csv --compare $V68 > analytics/evaluations/v6.8/e69_tb67.log 2>&1
python3 analytics/testbed.py --data v6.6 --seasons 20 --out analytics/evaluations/v6.8/e69_tb66.csv --compare $V68 > analytics/evaluations/v6.8/e69_tb66.log 2>&1
python3 analytics/testbed.py --data v6.5 --seasons 20 --out analytics/evaluations/v6.8/e69_tb65.csv --compare $V68 > analytics/evaluations/v6.8/e69_tb65.log 2>&1
python3 analytics/testbed.py --data v6.4_rest --seasons 10 --out analytics/evaluations/v6.8/e69_tb64.csv --compare $V68 > analytics/evaluations/v6.8/e69_tb64.log 2>&1
for m in lag2 noise partial; do python3 analytics/testbed.py --data v6.6 --seasons 20 --copier-mode $m --out analytics/evaluations/v6.8/e69_cop_$m.csv --compare $V68 > analytics/evaluations/v6.8/e69_cop_$m.log 2>&1; done
python3 analytics/selfplay_markets.py analytics/evaluations/v6.8/e69_sp.csv duopoly.py:duopoly.py duopoly.py:$V68 $V68:$V68 --markets "AirborneTody_rank_7.csv/3AbmmC,AirboneTody_rank_7.csv/4RLfco,ProficientCivet_rank_6.csv/3ik5DA,AirborneTody_rank_7.csv/4FFenv,AirborneTody_rank_7.csv/YzE7qa,ProficientCivet_rank_6.csv/3R3Xgy,AirborneTody_rank_7.csv/4Q7YNo,AirboneTody_rank_7.csv/3NBvow,AirborneTody_rank_7.csv/7CK3wb" --seasons 30 --seeds 2 > analytics/evaluations/v6.8/e69_sp.log 2>&1
C=$(cat analytics/evaluations/v6.8/copier_keys.txt); python3 analytics/testbed.py --data v6.7 --match $C --out analytics/evaluations/v6.8/e69_cop100.csv --compare $V68 --compare analytics/experiments/duopoly_v68.py > analytics/evaluations/v6.8/e69_cop100.log 2>&1
python3 analytics/evaluations/v6.7/bot_eval.py analytics/evaluations/v6.8/e69_bots.csv duopoly.py $V68 --keys analytics/evaluations/v6.8/keys_simulated_rivals.txt --seasons 30 --seeds 2 > analytics/evaluations/v6.8/e69_bots.log 2>&1

