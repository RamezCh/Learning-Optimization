"""v8.3: planning with the rival's seats (experiments/duopoly_v83.py)."""
import importlib.util, os, sys, time, unittest
import numpy as np
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
spec = importlib.util.spec_from_file_location("duopoly_v83", os.path.join(ROOT, "experiments", "duopoly_v83.py")); D = importlib.util.module_from_spec(spec); spec.loader.exec_module(D)
TH = np.array([np.log(1.8), np.log(45.0), np.log(0.2), 0.6]); GRID = np.arange(18.0, 100.01, 2.5)


class TestSeatDP(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rival = np.full(102, 25.0); cls.V = D._seat_dp_values(TH, cls.rival, 0.93, 1, GRID, 1.0)

    def test_fewer_rival_seats_are_worth_more(self):
        self.assertTrue(np.all(np.diff(self.V[1][80, :]) <= 1e-2))
        self.assertGreater(self.V[1][80, 20], 1.05 * self.V[1][80, 80])

    def test_no_seats_no_value_and_more_seats_never_hurt(self):
        self.assertAlmostEqual(float(self.V[1][0].max()), 0.0, places=4)
        self.assertTrue(np.all(np.diff(self.V[1], axis=0) >= -1e-2))

    def test_without_sell_out_it_equals_the_normal_dp(self):
        poor = np.array([np.log(0.2), np.log(45.0), np.log(0.2), 0.6])          # about 25 buyers: the rival cannot sell out
        a = D._seat_dp_values(poor, self.rival, 0.93, 1, GRID, 1.0)[1][80, 80]; b = D._dp_values(poor, self.rival, 1, floor=18.0)[0][1][80]
        self.assertLess(abs(a / b - 1), 0.02)

    def test_rho_needs_no_sell_out(self):
        self.assertAlmostEqual(D._seat_rho({}), 0.93, places=6)
        self.assertLess(D._seat_rho({"rinv_bounds": [0.7, 0.72]}), 0.8)

    def test_fast_enough(self):
        t = time.time(); D._seat_dp_values(TH, self.rival, 0.93, 1, np.arange(1.0, 100.01, 2.5), 1.0); self.assertLess(time.time() - t, 3.0)


if __name__ == "__main__":
    unittest.main()
