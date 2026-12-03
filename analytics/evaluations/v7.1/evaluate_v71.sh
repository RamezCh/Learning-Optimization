cd "$(dirname "$0")/../.."
V70=analytics/experiments/duopoly_v70.py; O=analytics/evaluations/v7.1/results
python3 analytics/testbed.py --data v7 --out $O/tb7.csv --compare $V70 > $O/tb7.log 2>&1
python3 analytics/testbed.py --data v6.9 --out $O/tb69.csv --compare $V70 > $O/tb69.log 2>&1
python3 analytics/selfplay_markets.py $O/sp_mirror.csv duopoly.py:duopoly.py --data v7 --markets DeftDalmatian_2.csv/MqQ6B6,DeftDalmatian_2.csv/43FGLC,DeftDalmatian_2.csv/4EFnAM,DeftDalmatian_2.csv/swD6LR,DeftDalmatian_2.csv/3Jikgy --seasons 20 --seeds 2 > $O/sp_mirror.log 2>&1
python3 analytics/selfplay_markets.py $O/sp_follow.csv duopoly.py:analytics/experiments/bot_undercut.py --data v7 --markets DeftDalmatian_2.csv/MqQ6B6,DeftDalmatian_2.csv/4EFnAM,DeftDalmatian_2.csv/swD6LR,DeftDalmatian_2.csv/35T2ke --seasons 15 --seeds 2 > $O/sp_follow.log 2>&1
python3 analytics/evaluations/v7.1/bot_followers.py > $O/bot_follow.log 2>&1
python3 analytics/selfplay_markets.py $O/sp9.csv duopoly.py:duopoly.py duopoly.py:$V70 --markets "AirborneTody_rank_7.csv/3AbmmC,AirboneTody_rank_7.csv/4RLfco,ProficientCivet_rank_6.csv/3ik5DA,AirborneTody_rank_7.csv/4FFenv,AirborneTody_rank_7.csv/YzE7qa,ProficientCivet_rank_6.csv/3R3Xgy,AirborneTody_rank_7.csv/4Q7YNo,AirboneTody_rank_7.csv/3NBvow,AirborneTody_rank_7.csv/7CK3wb" --seasons 30 --seeds 2 > $O/sp9.log 2>&1
python3 analytics/evaluations/v6.7/bot_eval.py $O/bots.csv duopoly.py --keys analytics/evaluations/v6.8/keys_simulated_rivals.txt --seasons 30 --seeds 1 > $O/bots.log 2>&1
python3 analytics/evaluations/v6.7/bot_eval.py $O/bots_lowm.csv duopoly.py --keys analytics/evaluations/v6.9/keys_lowm.txt --seasons 30 --seeds 1 > $O/bots_lowm.log 2>&1
echo DONE > $O/done
