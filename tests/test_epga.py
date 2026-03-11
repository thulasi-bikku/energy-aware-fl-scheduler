"""Unit tests for code/epga.py"""

import unittest
import numpy as np
from code.epga import EPGAggregator, EPGAConfig


class TestEPGAConfig(unittest.TestCase):

    def test_defaults(self):
        cfg = EPGAConfig()
        self.assertEqual(cfg.min_weight, 0.1)
        self.assertEqual(cfg.max_weight, 1.0)
        self.assertEqual(cfg.momentum, 0.9)
        self.assertTrue(cfg.normalize_weights)


class TestEPGAggregator(unittest.TestCase):

    def setUp(self):
        self.epga = EPGAggregator(EPGAConfig(momentum=0.9))
        self.n = 5
        self.grad_dim = 16

    def _make_gradients(self, n, dim, seed=0):
        rng = np.random.default_rng(seed)
        return [rng.standard_normal(dim) for _ in range(n)]

    def test_compute_weights_sum_to_one_active(self):
        energy = np.array([0.8, 0.6, 0.4, 0.2, 0.9])
        assignment = np.array([20, 20, 20, 20, 20])
        weights = self.epga.compute_energy_weights(energy, assignment)
        self.assertAlmostEqual(float(np.sum(weights)), 1.0, places=6)

    def test_compute_weights_deferred_get_zero(self):
        energy = np.array([0.8, 0.6, 0.4, 0.2, 0.9])
        assignment = np.array([20, 20, 20, 0, 20])   # Device 3 deferred
        weights = self.epga.compute_energy_weights(energy, assignment)
        self.assertEqual(weights[3], 0.0)

    def test_compute_weights_all_zero_assignment(self):
        energy = np.array([0.8, 0.6, 0.4, 0.2, 0.9])
        assignment = np.zeros(self.n, dtype=int)
        weights = self.epga.compute_energy_weights(energy, assignment)
        self.assertTrue(np.all(weights == 0.0))

    def test_aggregate_gradients_shape(self):
        grads = self._make_gradients(self.n, self.grad_dim)
        weights = np.full(self.n, 1.0 / self.n)
        agg = self.epga.aggregate_gradients(grads, weights)
        self.assertEqual(agg.shape, (self.grad_dim,))

    def test_aggregate_gradients_with_none(self):
        grads = self._make_gradients(self.n, self.grad_dim)
        grads[2] = None
        weights = np.array([0.25, 0.25, 0.0, 0.25, 0.25])
        agg = self.epga.aggregate_gradients(grads, weights)
        self.assertEqual(agg.shape, (self.grad_dim,))

    def test_aggregate_all_none_returns_zero(self):
        grads = [None] * self.n
        weights = np.zeros(self.n)
        agg = self.epga.aggregate_gradients(grads, weights)
        self.assertTrue(np.all(agg == 0.0))

    def test_maintain_momentum_first_call(self):
        grad = np.ones(self.grad_dim)
        result = self.epga.maintain_momentum(grad)
        np.testing.assert_array_almost_equal(result, grad)

    def test_maintain_momentum_ema_update(self):
        g1 = np.ones(self.grad_dim)
        g2 = np.zeros(self.grad_dim)
        self.epga.maintain_momentum(g1)  # running = g1
        result = self.epga.maintain_momentum(g2)  # running = 0.9*g1 + 0.1*g2
        expected = 0.9 * g1 + 0.1 * g2
        np.testing.assert_array_almost_equal(result, expected)

    def test_reset_momentum(self):
        grad = np.ones(self.grad_dim)
        self.epga.maintain_momentum(grad)
        self.assertIsNotNone(self.epga.running_gradient)
        self.epga.reset_momentum()
        self.assertIsNone(self.epga.running_gradient)

    def test_get_scaled_gradients_returns_array(self):
        energy = np.array([0.8, 0.6, 0.4, 0.2, 0.9])
        assignment = np.array([20, 20, 20, 20, 20])
        grads = self._make_gradients(self.n, self.grad_dim)
        result = self.epga.get_scaled_gradients(grads, energy, assignment)
        self.assertEqual(result.shape, (self.grad_dim,))

    def test_get_weight_entropy_all_equal(self):
        energy = np.ones(self.n) * 0.5
        assignment = np.full(self.n, 10)
        entropy = self.epga.get_weight_entropy(energy, assignment)
        self.assertGreater(entropy, 0.0)

    def test_get_weight_entropy_single_device(self):
        energy = np.zeros(self.n)
        assignment = np.zeros(self.n, dtype=int)
        energy[0] = 0.9
        assignment[0] = 10
        entropy = self.epga.get_weight_entropy(energy, assignment)
        self.assertAlmostEqual(entropy, 0.0, places=5)

    def test_high_energy_gets_higher_weight(self):
        energy = np.array([0.9, 0.1, 0.0, 0.0, 0.0])
        assignment = np.array([10, 10, 0, 0, 0])
        weights = self.epga.compute_energy_weights(energy, assignment)
        self.assertGreater(weights[0], weights[1])


if __name__ == '__main__':
    unittest.main()
