"""
duopoly_ql.py - tabular Q-learning for the airline duopoly (learning experiment, after the article
"Dynamic Pricing with Reinforcement Learning from Scratch: Q-Learning", adapted to seats and a deadline).

No demand model: the agent learns the value Q(state, price) of each price in each situation by trying prices
and seeing the revenue, with the Bellman update
    Q(s, a) <- Q(s, a) + alpha * (revenue today + max_a' Q(s', a') - Q(s, a))
State  = (10-day block of the season, our seats left vs a straight-line plan [5 levels],
          rival selling or sold out)                                       -> 10 x 5 x 2 = 100 states
Action = our price as a multiple of the rival's last price (0.6x ... 1.5x); after it sells out, of its last price.  Episode = one season (100 days), unsold seats are worth 0.
Exploration: epsilon-greedy, epsilon = 0.3 * 0.95^(season - 1), at least 0.02.
After every season the last 5 seasons' transitions are replayed 3 times (experience replay: learns faster).
Start values: a rough guess (expected revenue if ~0.6 * e^(-price/40) seats sell per day), so the first
greedy choices are not the cheapest price.
"""
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np

MULT = np.array([0.6, 0.75, 0.85, 0.92, 0.97, 1.0, 1.05, 1.15, 1.3, 1.5])   # price = multiple of the rival's last price
PRICES = MULT                                                                     # (kept for the shared code)
CAPACITY, T = 80, 100
ALPHA, EPS0, EPS_DECAY, EPS_MIN = 0.1, 0.3, 0.95, 0.02
REPLAY_SEASONS, REPLAY_PASSES = 5, 3
N_BLOCK, N_GAP, N_RIVAL = 10, 5, 2


def _state(t: int, seats: int, rival: Optional[float], rival_selling: bool) -> int:
    block = min((t - 1) // 10, N_BLOCK - 1)
    gap = seats - CAPACITY * (1.0 - (t - 1) / T)
    g = int(np.digitize(gap, [-15, -5, 5, 15]))
    r = 1 if rival_selling else 0
    return (block * N_GAP + g) * N_RIVAL + r


def _init_q() -> np.ndarray:
    q = np.zeros((N_BLOCK * N_GAP * N_RIVAL, len(PRICES)))
    for s in range(q.shape[0]):
        block = s // (N_GAP * N_RIVAL)
        days_left = T - 10 * block
        q[s] = days_left * 40.0 * MULT * 0.6 * np.exp(-1.5 * (MULT - 1.0)) * 0.5   # guess: around the rival's price
    return q


def _update(q, s, a, r, s_next):
    target = r + (0.0 if s_next is None else q[s_next].max())
    q[s, a] += ALPHA * (target - q[s, a])


def p(current_selling_season: int, selling_period_in_current_season: int,
      prices_historical_in_current_season: Union[np.ndarray, List, None],
      demand_historical_in_current_season: Union[np.ndarray, List, None],
      competitor_has_capacity_current_period_in_current_season: bool,
      information_dump: Optional[Dict[str, Any]] = None) -> Tuple[float, Dict[str, Any]]:
    st = information_dump if isinstance(information_dump, dict) and "q" in information_dump else \
        {"q": _init_q(), "rng": np.random.default_rng(12345), "last": None, "season_tr": [], "memory": []}
    t = selling_period_in_current_season
    q = st["q"]
    demand = np.asarray(demand_historical_in_current_season if demand_historical_in_current_season is not None else [], dtype=float)
    sold = int(demand.sum()) if t > 1 else 0
    seats = CAPACITY - sold
    rival = None
    if prices_historical_in_current_season is not None and t > 1:
        ph = np.asarray(prices_historical_in_current_season, dtype=float)
        rival = float(ph[1][-1]) if ph.ndim == 2 and ph.shape[1] else None
        if rival is not None and rival >= 200:
            rival = None

    # reward for yesterday's price and the Bellman update
    last = st["last"]
    if last is not None and t > 1 and last[2] == current_selling_season:
        s_prev, a_prev, _ = last
        r = st["last_price"] * float(demand[-1]) if len(demand) else 0.0
        end = t > T or seats <= 0
        s_now = None if end else _state(t, seats, rival, bool(competitor_has_capacity_current_period_in_current_season))
        _update(q, s_prev, a_prev, r, s_now)
        st["season_tr"].append((s_prev, a_prev, r, s_now))
        st["last"] = None

    if t > T or seats <= 0:                                   # season over (or sold out): replay and wait
        if st["season_tr"]:
            st["memory"].append(st["season_tr"]); st["memory"] = st["memory"][-REPLAY_SEASONS:]; st["season_tr"] = []
            for _ in range(REPLAY_PASSES):
                for season in st["memory"]:
                    for (s0, a0, r0, s1) in season:
                        _update(q, s0, a0, r0, s1)
        return 100.0, st

    if t == 1:
        st["season_tr"] = []
    s = _state(t, seats, rival, bool(competitor_has_capacity_current_period_in_current_season))
    eps = max(EPS_MIN, EPS0 * EPS_DECAY ** (current_selling_season - 1))
    a = int(st["rng"].integers(len(PRICES))) if st["rng"].random() < eps else int(np.argmax(q[s]))
    ref = rival if rival is not None else st.get("ref", 45.0)
    if rival is not None:
        st["ref"] = rival
    price = float(np.clip(MULT[a] * ref, 5.0, 100.0))
    st["last"] = (s, a, current_selling_season); st["last_price"] = price
    return price, st
