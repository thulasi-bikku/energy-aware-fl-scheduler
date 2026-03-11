"""Unit tests for code/pfts.py"""

import unittest
import numpy as np
from code.pfts import PFTSScheduler, PFTSConfig, EnergyPatternPredictor


def make_cost(n, tasks):
    cost = np.zeros((n, tasks + 1))
    for i in range(n):
        cost[i] = [1.0 + 0.5 * x for x in range(tasks + 1)]
    return cost


class TestEnergyPatternPredictor(unittest.TestCase):

    def setUp(self):
        self.n = 5
        self.config = PFTSConfig(history_window=5, prediction_method='moving_average')
        self.predictor = EnergyPatternPredictor(self.n, self.config)

    def test_no_history_returns_prior(self):
        pred = self.predictor.predict_next_energy(0)
        self.assertAlmostEqual(pred, 0.5)

    def test_predict_all_devices_length(self):
        preds = self.predictor.predict_all_devices()
        self.assertEqual(len(preds), self.n)

    def test_record_round_stores_history(self):
        energy = np.full(self.n, 0.7)
        self.predictor.record_round(0, energy)
        self.assertEqual(len(self.predictor.history[0]), 1)

    def test_moving_average_prediction(self):
        for round_id in range(10):
            energy = np.full(self.n, 0.8)
            self.predictor.record_round(round_id, energy)
        pred = self.predictor.predict_next_energy(0)
        self.assertAlmostEqual(pred, 0.8, places=5)

    def test_linear_regression_prediction(self):
        config = PFTSConfig(history_window=10, prediction_method='linear_regression')
        predictor = EnergyPatternPredictor(self.n, config)
        # Stable flat signal at 0.7
        for round_id in range(10):
            predictor.record_round(round_id, np.full(self.n, 0.7))
        pred = predictor.predict_next_energy(0)
        self.assertAlmostEqual(pred, 0.7, places=2)

    def test_prediction_clipped_to_unit_interval(self):
        # Force a very low reading to test clipping
        for round_id in range(5):
            energy = np.full(self.n, 0.01)
            self.predictor.record_round(round_id, energy)
        pred = self.predictor.predict_next_energy(0)
        self.assertGreaterEqual(pred, 0.0)
        self.assertLessEqual(pred, 1.0)

    def test_energy_trend_positive(self):
        for i, val in enumerate([0.3, 0.4, 0.5, 0.6, 0.7]):
            self.predictor.record_round(i, np.full(self.n, val))
        trend = self.predictor.get_energy_trend(0)
        self.assertGreater(trend, 0.0)

    def test_energy_trend_negative(self):
        for i, val in enumerate([0.9, 0.7, 0.5, 0.3, 0.1]):
            self.predictor.record_round(i, np.full(self.n, val))
        trend = self.predictor.get_energy_trend(0)
        self.assertLess(trend, 0.0)

    def test_energy_trend_no_history(self):
        trend = self.predictor.get_energy_trend(0)
        self.assertEqual(trend, 0.0)


class TestPFTSScheduler(unittest.TestCase):

    def setUp(self):
        self.n = 10
        self.tasks = 100
        self.cost = make_cost(self.n, self.tasks)
        self.lower = np.full(self.n, 2, dtype=int)
        self.upper = np.full(self.n, self.tasks, dtype=int)
        self.pfts = PFTSScheduler(
            n_devices=self.n,
            pfts_config=PFTSConfig(history_window=5),
        )

    def test_identify_low_usage_periods_no_history(self):
        low_usage = self.pfts.identify_low_usage_periods()
        # No history → prior 0.5 < default threshold 0.7 → list may be empty
        self.assertIsInstance(low_usage, list)

    def test_identify_low_usage_after_high_energy(self):
        energy = np.full(self.n, 0.9)
        for r in range(5):
            self.pfts.predictor.record_round(r, energy)
        low_usage = self.pfts.identify_low_usage_periods()
        self.assertEqual(len(low_usage), self.n)

    def test_proactive_assignment_sums_to_tasks(self):
        energy = np.full(self.n, 0.8)
        a = self.pfts.get_proactive_assignment(
            self.tasks, self.cost, self.lower, self.upper,
            current_energy=energy
        )
        self.assertEqual(int(np.sum(a)), self.tasks)

    def test_assignment_non_negative(self):
        energy = np.full(self.n, 0.5)
        a = self.pfts.get_proactive_assignment(
            self.tasks, self.cost, self.lower, self.upper,
            current_energy=energy
        )
        self.assertTrue(np.all(a >= 0))

    def test_assignment_shape(self):
        energy = np.full(self.n, 0.6)
        a = self.pfts.get_proactive_assignment(
            self.tasks, self.cost, self.lower, self.upper,
            current_energy=energy
        )
        self.assertEqual(a.shape, (self.n,))

    def test_proactive_uses_fallback_when_no_history(self):
        energy = np.full(self.n, 0.5)
        a = self.pfts.get_proactive_assignment(
            self.tasks, self.cost, self.lower, self.upper,
            current_energy=energy
        )
        self.assertEqual(int(np.sum(a)), self.tasks)


if __name__ == '__main__':
    unittest.main()
