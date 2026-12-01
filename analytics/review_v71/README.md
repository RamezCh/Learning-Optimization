# v7.1 evaluation (copy of ourselves, undercutting followers)

Results summarised in `ALGORITHM_CHANGES.md` §28.

| File | What it does |
| :--- | :--- |
| `evaluate_v71.sh` | Runs every check: test bed on data/v7 and data/v6.9, self-play, scripted undercutter, follower bots, simulated rivals |
| `selfplay_trace.py` | Two copies on one market's fitted demand, per-season prices and mirror/follower flags (`python selfplay_trace.py duopoly.py DeftDalmatian_2.csv/MqQ6B6 10`) |
| `follower_scan.py` | How often logged rivals land $1-$3 below our new price, per match (window, minimum checks, share as arguments) |
| `mirror_behaviour_scan.py` | How close logged rivals price to us on the same day: why behaviour alone cannot identify a copy of us |
| `fit_bot.py`, `bot_followers.py` | Fit a reacting bot to a logged follower (3tAJfD, 36xQfo) and play v7.1 / v7.0 against it |
| `results/` | `tb7`, `tb69`: test bed; `sp_mirror`, `sp_follow` (+ `_v70`): self-play and undercutter; `sp9`: 9 markets; `bots`, `bots_lowm`: simulated rivals |
