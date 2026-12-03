set -x
cd /home/claude/lo
V69=analytics/experiments/duopoly_v69.py
O=analytics/evaluations/v6.9
python3 analytics/testbed.py --data v6.9 --out $O/e70_tb69.csv --compare $V69 > $O/e70_tb69.log 2>&1
python3 analytics/testbed.py --data v6.8 --out $O/e70_tb68.csv --compare $V69 > $O/e70_tb68.log 2>&1
python3 analytics/testbed.py --data v6.7d34 --seasons 20 --out $O/e70_tb67d34.csv --compare $V69 > $O/e70_tb67d34.log 2>&1
python3 analytics/testbed.py --data v6.7 --seasons 20 --out $O/e70_tb67.csv --compare $V69 > $O/e70_tb67.log 2>&1
python3 analytics/testbed.py --data v6.6 --seasons 20 --out $O/e70_tb66.csv --compare $V69 > $O/e70_tb66.log 2>&1
python3 analytics/testbed.py --data v6.5 --seasons 20 --out $O/e70_tb65.csv --compare $V69 > $O/e70_tb65.log 2>&1
python3 analytics/testbed.py --data v6.4_rest --seasons 10 --out $O/e70_tb64.csv --compare $V69 > $O/e70_tb64.log 2>&1
for m in lag2 noise partial; do python3 analytics/testbed.py --data v6.6 --seasons 20 --copier-mode $m --out $O/e70_cop_$m.csv --compare $V69 > $O/e70_cop_$m.log 2>&1; done
C=$(cat analytics/evaluations/v6.8/copier_keys.txt); python3 analytics/testbed.py --data v6.7 --match $C --out $O/e70_cop100.csv --compare $V69 > $O/e70_cop100.log 2>&1
python3 analytics/selfplay_markets.py $O/e70_sp.csv duopoly.py:duopoly.py duopoly.py:$V69 $V69:$V69 --markets "AirborneTody_rank_7.csv/3AbmmC,AirboneTody_rank_7.csv/4RLfco,ProficientCivet_rank_6.csv/3ik5DA,AirborneTody_rank_7.csv/4FFenv,AirborneTody_rank_7.csv/YzE7qa,ProficientCivet_rank_6.csv/3R3Xgy,AirborneTody_rank_7.csv/4Q7YNo,AirboneTody_rank_7.csv/3NBvow,AirborneTody_rank_7.csv/7CK3wb" --seasons 30 --seeds 2 > $O/e70_sp.log 2>&1
python3 analytics/evaluations/v6.7/bot_eval.py $O/e70_bots.csv duopoly.py $V69 --keys analytics/evaluations/v6.8/keys_simulated_rivals.txt --seasons 30 --seeds 2 > $O/e70_bots.log 2>&1
python3 analytics/evaluations/v6.7/bot_eval.py $O/e70_bots_lowm.csv duopoly.py $V69 --keys $O/keys_lowm.txt --seasons 30 --seeds 2 > $O/e70_bots_lowm.log 2>&1
echo DONE > $O/e70_done
