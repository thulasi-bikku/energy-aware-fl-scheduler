"""Integration tests for code/smart_fleat.py (full pipeline)."""

import unittest
import numpy as np
from code.smart_fleat import SmartFLEATScheduler, SmartFLEATConfig, RoundResult
from code.deta_ps import DETAConfig
from code.epga import EPGAConfig
from code.pfts import PFTSConfig


def make_cost(n, tasks):
    cost = np.zeros((n, tasks + 1))
    for i in range(n):
        cost[i] = [1.0 + 0.5 * x for x in range(tasks + 1)]
    return cost


class TestSmartFLEATScheduler(unittest.TestCase):

    def setUp(self):
        self.n = 10
        self.tasks = 100
        self.n_rounds = 5
        self.cost = make_cost(self.n, self.tasks)
        self.lower = np.full(self.n, 2, dtype=int)
        self.upper = np.full(self.n, self.tasks, dtype=int)
        self.config = SmartFLEATConfig(
            n_devices=self.n,
            n_tasks=self.tasks,
            n_rounds=self.n_rounds,
            base_scheduler='marin',
            energy_monitor_seed=42,
            deta_config=DETAConfig(min_participants=2),
            epga_config=EPGAConfig(momentum=0.9),
            pfts_config=PFTSConfig(history_window=5)
        )
        self.scheduler = SmartFLEATScheduler(self.config)

    def test_run_round_returns_round_result(self):
        result = self.scheduler.run_round(
            0, self.cost, self.lower, self.upper
        )
        self.assertIsInstance(result, RoundResult)

    def test_run_round_assignment_sums_to_tasks(self):
        result = self.scheduler.run_round(
            0, self.cost, self.lower, self.upper
        )
        self.assertEqual(int(np.sum(result.assignment)), self.tasks)

    def test_run_round_cost_is_finite(self):
        result = self.scheduler.run_round(
            0, self.cost, self.lower, self.upper
        )
        self.assertTrue(np.isfinite(result.total_cost))
        self.assertGreater(result.total_cost, 0.0)

    def test_run_round_gradient_shape(self):
        result = self.scheduler.run_round(
            0, self.cost, self.lower, self.upper
        )
        self.assertEqual(result.aggregated_gradient.shape, (32,))

    def test_run_round_active_deferred_partition(self):
        result = self.scheduler.run_round(
            0, self.cost, self.lower, self.upper
        )
        all_devices = set(result.active_devices) | set(result.deferred_devices)
        self.assertEqual(len(set(result.active_devices) & set(result.deferred_devices)), 0)
        self.assertEqual(len(all_devices), self.n)

    def test_run_round_metrics_valid(self):
        result = self.scheduler.run_round(
            0, self.cost, self.lower, self.upper
        )
        self.assertGreaterEqual(result.metrics.participation_rate, 0.0)
        self.assertLessEqual(result.metrics.participation_rate, 1.0)
        self.assertGreater(result.metrics.energy_efficiency, 0.0)
        self.assertGreaterEqual(result.metrics.mean_battery, 0.0)

    def test_run_simulation_correct_length(self):
        results = self.scheduler.run_simulation(
            self.cost, self.lower, self.upper, base_rng_seed=0
        )
        self.assertEqual(len(results), self.n_rounds)

    def test_run_simulation_all_valid(self):
        results = self.scheduler.run_simulation(
            self.cost, self.lower, self.upper, base_rng_seed=0
        )
        for r in results:
            self.assertTrue(r.valid, f'Round {r.round_id} invalid assignment')
            self.assertEqual(int(np.sum(r.assignment)), self.tasks)
            self.assertTrue(np.isfinite(r.total_cost))

    def test_run_simulation_history_populated(self):
        self.scheduler.run_simulation(
            self.cost, self.lower, self.upper, base_rng_seed=0
        )
        self.assertEqual(len(self.scheduler.history), self.n_rounds)

    def test_get_feedback_after_simulation(self):
        self.scheduler.run_simulation(
            self.cost, self.lower, self.upper, base_rng_seed=0
        )
        feedback = self.scheduler.get_feedback()
        self.assertIn('avg_cost', feedback)
        self.assertIn('avg_participation', feedback)
        self.assertIn('cost_trend', feedback)
        self.assertIn('total_rounds', feedback)
        self.assertEqual(feedback['total_rounds'], self.n_rounds)

    def test_get_feedback_empty(self):
        feedback = self.scheduler.get_feedback()
        self.assertEqual(feedback, {})

    def test_compare_with_fedavg(self):
        energy = np.full(self.n, 0.8)
        result = self.scheduler.compare_with_baseline(
            self.cost, self.lower, self.upper, energy, baseline='fedavg'
        )
        self.assertIn('smart_fleat_cost', result)
        self.assertIn('baseline_cost', result)
        self.assertIn('cost_reduction_pct', result)
        self.assertTrue(np.isfinite(result['smart_fleat_cost']))
        self.assertTrue(np.isfinite(result['baseline_cost']))

    def test_compare_with_mc2mkp(self):
        energy = np.full(self.n, 0.8)
        result = self.scheduler.compare_with_baseline(
            self.cost, self.lower, self.upper, energy, baseline='mc2mkp'
        )
        self.assertEqual(result['baseline'], 'mc2mkp')
        self.assertTrue(np.isfinite(result['baseline_cost']))

    def test_reproducibility(self):
        s1 = SmartFLEATScheduler(SmartFLEATConfig(
            n_devices=self.n, n_tasks=self.tasks, n_rounds=3,
            energy_monitor_seed=7
        ))
        s2 = SmartFLEATScheduler(SmartFLEATConfig(
            n_devices=self.n, n_tasks=self.tasks, n_rounds=3,
            energy_monitor_seed=7
        ))
        r1 = s1.run_simulation(self.cost, self.lower, self.upper, base_rng_seed=42)
        r2 = s2.run_simulation(self.cost, self.lower, self.upper, base_rng_seed=42)
        for a, b in zip(r1, r2):
            np.testing.assert_array_equal(a.assignment, b.assignment)
            self.assertAlmostEqual(a.total_cost, b.total_cost)


if __name__ == '__main__':
    unittest.main()
