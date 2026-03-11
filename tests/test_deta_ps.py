"""Unit tests for code/deta_ps.py"""

import unittest
import numpy as np
from code.deta_ps import DETAScheduler, DETAConfig


def make_cost(n_devices, tasks):
    """Create a simple linear cost matrix for testing."""
    cost = np.zeros((n_devices, tasks + 1))
    for i in range(n_devices):
        cost[i] = [1.0 + 0.5 * x for x in range(tasks + 1)]
    return cost


class TestDETAConfig(unittest.TestCase):

    def test_defaults(self):
        cfg = DETAConfig()
        self.assertEqual(cfg.high_energy_threshold, 0.6)
        self.assertEqual(cfg.low_energy_threshold, 0.2)
        self.assertEqual(cfg.min_participants, 2)
        self.assertEqual(cfg.base_scheduler, 'marin')


class TestDETAScheduler(unittest.TestCase):

    def setUp(self):
        self.n = 10
        self.tasks = 100
        self.cost = make_cost(self.n, self.tasks)
        self.lower = np.full(self.n, 2, dtype=int)
        self.upper = np.full(self.n, self.tasks, dtype=int)
        self.deta = DETAScheduler(DETAConfig(
            high_energy_threshold=0.6,
            low_energy_threshold=0.2,
            min_participants=2
        ))

    def _make_energy(self, pattern):
        """Returns energy array: 'high', 'low', 'mixed', or array."""
        if pattern == 'high':
            return np.full(self.n, 0.9)
        elif pattern == 'low':
            return np.full(self.n, 0.05)
        elif pattern == 'mixed':
            e = np.full(self.n, 0.4)
            e[:3] = 0.8   # 3 active
            e[7:] = 0.1   # 3 deferred
            return e
        return np.array(pattern)

    def test_classify_all_high_all_active(self):
        energy = self._make_energy('high')
        active, reduced, deferred = self.deta.classify_devices(energy)
        self.assertEqual(len(deferred), 0)
        self.assertGreater(len(active), 0)

    def test_classify_all_low_enforces_min_participants(self):
        energy = np.full(self.n, 0.05)
        active, reduced, deferred = self.deta.classify_devices(energy)
        total_participating = len(active) + len(reduced)
        self.assertGreaterEqual(total_participating, self.deta.config.min_participants)

    def test_classify_mixed_deferred_is_not_empty(self):
        energy = self._make_energy('mixed')
        active, reduced, deferred = self.deta.classify_devices(energy)
        # The 3 low-energy devices should be deferred
        self.assertGreater(len(deferred), 0)

    def test_assignment_sums_to_tasks(self):
        energy = self._make_energy('mixed')
        a = self.deta.prioritize_and_assign(
            energy, self.tasks, self.cost, self.lower, self.upper
        )
        self.assertEqual(int(np.sum(a)), self.tasks)

    def test_assignment_all_high_sums_to_tasks(self):
        energy = self._make_energy('high')
        a = self.deta.prioritize_and_assign(
            energy, self.tasks, self.cost, self.lower, self.upper
        )
        self.assertEqual(int(np.sum(a)), self.tasks)

    def test_assignment_shape(self):
        energy = self._make_energy('high')
        a = self.deta.prioritize_and_assign(
            energy, self.tasks, self.cost, self.lower, self.upper
        )
        self.assertEqual(a.shape, (self.n,))

    def test_assignment_respects_lower_limit(self):
        energy = self._make_energy('mixed')
        a = self.deta.prioritize_and_assign(
            energy, self.tasks, self.cost, self.lower, self.upper
        )
        # Every device gets at least lower_limit tasks
        self.assertTrue(np.all(a >= self.lower))

    def test_compute_thresholds_ordering(self):
        energy = np.array([0.1, 0.3, 0.5, 0.7, 0.9])
        high, low = self.deta.compute_thresholds(energy)
        self.assertGreater(high, low)

    def test_balance_workload_no_surplus(self):
        energy = self._make_energy('high')
        a = np.full(self.n, 10, dtype=int)  # Equal assignment
        balanced = self.deta.balance_workload(a, energy)
        self.assertEqual(int(np.sum(balanced)), int(np.sum(a)))

    def test_get_active_deferred_lists(self):
        energy = self._make_energy('mixed')
        active_list, deferred_list = self.deta.get_active_deferred_lists(energy)
        self.assertIsInstance(active_list, list)
        self.assertIsInstance(deferred_list, list)
        # No overlap
        self.assertEqual(len(set(active_list) & set(deferred_list)), 0)
        # All devices accounted for
        self.assertEqual(len(active_list) + len(deferred_list), self.n)

    def test_mc2mkp_scheduler(self):
        deta_mc = DETAScheduler(DETAConfig(base_scheduler='mc2mkp'))
        energy = self._make_energy('high')
        a = deta_mc.prioritize_and_assign(
            energy, self.tasks, self.cost, self.lower, self.upper
        )
        self.assertEqual(int(np.sum(a)), self.tasks)

    def test_marco_scheduler(self):
        deta_co = DETAScheduler(DETAConfig(base_scheduler='marco'))
        energy = self._make_energy('high')
        a = deta_co.prioritize_and_assign(
            energy, self.tasks, self.cost, self.lower, self.upper
        )
        self.assertEqual(int(np.sum(a)), self.tasks)


if __name__ == '__main__':
    unittest.main()
