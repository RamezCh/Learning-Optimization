"""Scripted follower for tests: posts $2 below our price of yesterday (never below $15); $50 on day 1."""
GAP, FLOOR, START = 2.0, 15.0, 50.0
def p(season, day, prices, demand, rival_has_capacity, info=None):
    if prices is None or len(prices[1]) == 0:
        return START, info
    ours = float(prices[1][-1])
    return max(FLOOR, (ours if ours < 200 else START) - GAP), info
