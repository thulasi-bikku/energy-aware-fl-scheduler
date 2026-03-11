"""Unit tests for code/energy_monitor.py"""

import unittest
import numpy as np
from code.energy_monitor import EnergyMonitor, DeviceEnergyState


class TestDeviceEnergyState(unittest.TestCase):

    def test_default_construction(self):
        state = DeviceEnergyState(
            device_id=0, battery_level=0.8,
            charging=False, energy_per_task=0.005
        )
        self.assertEqual(state.device_id, 0)
        self.assertAlmostEqual(state.battery_level, 0.8)
        self.assertFalse(state.charging)
        self.assertEqual(len(state.historical_energy), 0)


class TestEnergyMonitor(unittest.TestCase):

    def setUp(self):
        self.monitor = EnergyMonitor(n_devices=5, rng_seed=42)

    def test_initial_levels_in_range(self):
        levels = self.monitor.get_energy_levels()
        self.assertEqual(len(levels), 5)
        self.assertTrue(np.all(levels >= 0.0))
        self.assertTrue(np.all(levels <= 1.0))

    def test_get_energy_levels_shape(self):
        levels = self.monitor.get_energy_levels()
        self.assertEqual(levels.shape, (5,))

    def test_simulate_round_start_changes_levels(self):
        before = self.monitor.get_energy_levels().copy()
        self.monitor.simulate_round_start(round_id=0)
        after = self.monitor.get_energy_levels()
        # At least some change expected (charging or background drain)
        self.assertFalse(np.allclose(before, after))

    def test_update_after_round_drains_battery(self):
        self.monitor.simulate_round_start(0)
        before = self.monitor.get_energy_levels().copy()
        # Assign heavy load to non-charging devices
        assignment = np.full(5, 200, dtype=int)
        self.monitor.update_after_round(assignment, round_duration=1.0)
        after = self.monitor.get_energy_levels()
        self.assertTrue(np.all(after >= 0.0))
        # At least one device should have been drained
        self.assertTrue(np.any(after < before))

    def test_battery_never_negative(self):
        assignment = np.full(5, 10000, dtype=int)  # Extreme load
        for _ in range(10):
            self.monitor.simulate_round_start(0)
            self.monitor.update_after_round(assignment)
        levels = self.monitor.get_energy_levels()
        self.assertTrue(np.all(levels >= 0.0))

    def test_historical_patterns_recorded(self):
        assignment = np.zeros(5, dtype=int)
        for round_id in range(3):
            self.monitor.simulate_round_start(round_id)
            self.monitor.update_after_round(assignment)
        history = self.monitor.get_historical_patterns(device_id=0, window=10)
        self.assertEqual(len(history), 3)

    def test_historical_patterns_window(self):
        assignment = np.zeros(5, dtype=int)
        for round_id in range(15):
            self.monitor.simulate_round_start(round_id)
            self.monitor.update_after_round(assignment)
        history = self.monitor.get_historical_patterns(device_id=0, window=5)
        self.assertEqual(len(history), 5)

    def test_send_feedback_keys(self):
        feedback = self.monitor.send_feedback()
        self.assertIn('energy_levels', feedback)
        self.assertIn('charging_mask', feedback)
        self.assertIn('mean_battery', feedback)
        self.assertIn('min_battery', feedback)
        self.assertIn('max_battery', feedback)

    def test_send_feedback_values(self):
        feedback = self.monitor.send_feedback()
        self.assertGreaterEqual(feedback['min_battery'], 0.0)
        self.assertLessEqual(feedback['max_battery'], 1.0)
        self.assertGreaterEqual(feedback['mean_battery'], feedback['min_battery'])

    def test_reproducibility(self):
        m1 = EnergyMonitor(n_devices=5, rng_seed=99)
        m2 = EnergyMonitor(n_devices=5, rng_seed=99)
        np.testing.assert_array_equal(
            m1.get_energy_levels(), m2.get_energy_levels()
        )

    def test_empty_history_returns_empty(self):
        history = self.monitor.get_historical_patterns(device_id=0, window=10)
        self.assertEqual(len(history), 0)


if __name__ == '__main__':
    unittest.main()
