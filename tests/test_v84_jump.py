"""v8.4: XGBoost forecast of the next price, only against jumpy rivals (experiments/duopoly_v84.py)."""
import importlib.util, os
import numpy as np
S = importlib.util.spec_from_file_location("duopoly_v84", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "experiments", "duopoly_v84.py")); D = importlib.util.module_from_spec(S); S.loader.exec_module(D)


def _state(rival, seasons=12):
    st, rng = {}, np.random.default_rng(0)
    for s in range(seasons):
        st.setdefault("rival_paths", []).append(rival(rng)); st.setdefault("own_paths", []).append((30 + rng.normal(0, 3, 100)).tolist())
        D._fit_jump_model(st)
    return st


def test_used_when_the_jumps_have_a_pattern():
    st = _state(lambda rng: [20.0 if t % 4 else 60.0 for t in range(100)])
    assert st["jump_model"] and st["jump_check"][0] < 0.5 * st["jump_check"][1]
    st.update(period_now=9, rival_recent_prices=[20.0], rival_cap_days=[True] * 9, jump_today=[[30.0, 30.0], [20.0, 20.0]])
    assert abs(D._jump_forecast(st) - 60.0) < 8      # day 9 = index 8: a $60 day


def test_not_used_against_steady_rivals():
    assert not _state(lambda rng: (30 + rng.normal(0, 0.5, 100)).tolist()).get("jump_model")
