import unittest

import numpy as np

from kelly import (breakeven_fraction, expected_multiplier, growth_rate,
                   kelly_fraction, simulate_log_wealth, summarize)


class FormulaTests(unittest.TestCase):
    def test_kelly_fraction_known_values(self):
        self.assertAlmostEqual(kelly_fraction(0.55, 1.0), 0.10)
        self.assertAlmostEqual(kelly_fraction(0.4, 2.0), 0.10)   # (2*0.4 - 0.6) / 2
        self.assertEqual(kelly_fraction(0.5, 1.0), 0.0)          # no edge
        self.assertEqual(kelly_fraction(0.4, 1.0), 0.0)          # negative edge

    def test_growth_rate_is_zero_without_betting(self):
        self.assertEqual(float(growth_rate(0.0, 0.55, 1.0)), 0.0)

    def test_growth_rate_peaks_at_kelly(self):
        p, b = 0.55, 1.0
        f_star = kelly_fraction(p, b)
        best = growth_rate(f_star, p, b)
        for delta in (0.005, 0.02, 0.05):
            self.assertGreater(best, growth_rate(f_star + delta, p, b))
            self.assertGreater(best, growth_rate(f_star - delta, p, b))

    def test_growth_rate_peaks_at_kelly_for_other_odds(self):
        p, b = 0.4, 2.0
        f_star = kelly_fraction(p, b)
        grid = np.linspace(0, 0.9, 9001)
        self.assertAlmostEqual(grid[np.argmax(growth_rate(grid, p, b))], f_star, places=2)

    def test_breakeven_fraction(self):
        p, b = 0.55, 1.0
        f_break = breakeven_fraction(p, b)
        self.assertGreater(f_break, kelly_fraction(p, b))
        self.assertAlmostEqual(float(growth_rate(f_break, p, b)), 0.0, places=8)
        with self.assertRaises(ValueError):
            breakeven_fraction(0.5, 1.0)

    def test_expected_multiplier_matches_direct_average(self):
        p, b, f = 0.55, 1.0, 0.2
        direct = p * (1 + b * f) + (1 - p) * (1 - f)
        self.assertAlmostEqual(expected_multiplier(f, p, b), direct)

    def test_growth_rate_accepts_arrays_of_p(self):
        out = growth_rate(0.1, np.array([0.5, 0.55, 0.6]), 1.0)
        self.assertEqual(out.shape, (3,))
        self.assertTrue(np.all(np.diff(out) > 0))   # more edge, more growth


class SimulationTests(unittest.TestCase):
    def test_each_step_has_only_two_possible_sizes(self):
        p, b, f = 0.55, 1.0, 0.1
        lw = simulate_log_wealth(p, b, f, 200, 50, seed=1)
        steps = np.diff(lw, axis=1).ravel()
        up, down = np.log1p(b * f), np.log1p(-f)
        self.assertTrue(np.all(np.isclose(steps, up) | np.isclose(steps, down)))

    def test_zero_bet_never_changes_wealth(self):
        lw = simulate_log_wealth(0.55, 1.0, 0.0, 100, 20, seed=2)
        self.assertTrue(np.all(lw == 0))

    def test_simulated_growth_matches_theory(self):
        for f in (0.05, 0.10, 0.20):
            lw = simulate_log_wealth(0.55, 1.0, f, 500, 2000, seed=3)
            per_path = lw[:, -1] / 500
            se = per_path.std(ddof=1) / np.sqrt(per_path.size)
            theory = float(growth_rate(f, 0.55, 1.0))
            self.assertLess(abs(per_path.mean() - theory), 5 * se)

    def test_betting_three_times_kelly_loses_money_over_time(self):
        f = 3 * kelly_fraction(0.55, 1.0)
        lw = simulate_log_wealth(0.55, 1.0, f, 500, 2000, seed=4)
        self.assertLess(np.median(lw[:, -1]), 0)

    def test_same_seed_reproducible_and_different_seed_differs(self):
        a = simulate_log_wealth(0.55, 1.0, 0.1, 100, 10, seed=5)
        b = simulate_log_wealth(0.55, 1.0, 0.1, 100, 10, seed=5)
        c = simulate_log_wealth(0.55, 1.0, 0.1, 100, 10, seed=6)
        np.testing.assert_array_equal(a, b)
        self.assertFalse(np.array_equal(a, c))

    def test_invalid_inputs_raise(self):
        with self.assertRaises(ValueError):
            simulate_log_wealth(0.55, 1.0, 1.0, 10, 10)     # betting everything
        with self.assertRaises(ValueError):
            simulate_log_wealth(1.2, 1.0, 0.1, 10, 10)      # impossible probability
        with self.assertRaises(ValueError):
            kelly_fraction(0.0)


class MetricsTests(unittest.TestCase):
    def test_summary_values_are_consistent(self):
        p, b, f = 0.55, 1.0, 0.1
        lw = simulate_log_wealth(p, b, f, 300, 1000, seed=7)
        s = summarize(lw, p, b, f)
        self.assertLessEqual(s["p10_wealth"], s["median_wealth"])
        self.assertLessEqual(s["median_wealth"], s["p90_wealth"])
        self.assertTrue(0 <= s["prob_loss"] <= 1)
        self.assertTrue(0 <= s["median_max_drawdown"] <= 1)
        # Mean wealth is dragged up by lucky paths, so it exceeds the median.
        self.assertGreater(s["mean_wealth"], s["median_wealth"])


if __name__ == "__main__":
    unittest.main()
