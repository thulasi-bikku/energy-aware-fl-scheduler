"""
Module implementing EPGA: Energy-Proportional Gradient Aggregation.

EPGA adjusts each FL device's gradient contribution proportionally to its
energy level and task load. High-energy, heavily-loaded devices contribute
more to the global model update; low-energy devices contribute less —
preserving training momentum while reducing energy waste.
"""

import numpy as np
from dataclasses import dataclass
from typing import List, Optional


@dataclass
class EPGAConfig:
    """
    Configuration for EPGA behaviour.

    Attributes
    ----------
    min_weight : float
        Floor weight for low-energy devices (default 0.1)
    max_weight : float
        Ceiling weight for high-energy devices (default 1.0)
    momentum : float
        EMA coefficient for running gradient estimate, in [0, 1) (default 0.9)
    normalize_weights : bool
        If True, weights are normalized to sum to 1 before aggregation (default True)
    """
    min_weight: float = 0.1
    max_weight: float = 1.0
    momentum: float = 0.9
    normalize_weights: bool = True


class EPGAggregator:
    """
    Energy-Proportional Gradient Aggregation.

    Computes per-device gradient weights from energy levels and task
    assignments, aggregates gradients, and maintains an EMA running
    estimate to preserve training momentum.

    Parameters
    ----------
    config : EPGAConfig
        Aggregator configuration
    """

    def __init__(self, config: EPGAConfig = None):
        self.config = config or EPGAConfig()
        self.running_gradient: Optional[np.ndarray] = None

    def compute_energy_weights(
            self,
            energy_levels: np.ndarray,
            assignment: np.ndarray
            ) -> np.ndarray:
        """
        Computes per-device contribution weights from energy and task load.

        Weight_i = energy_level_i * tasks_assigned_i
        Weights are then clipped to [min_weight, max_weight] and optionally
        normalized to sum to 1.

        Parameters
        ----------
        energy_levels : np.ndarray(shape=(n_devices,))
            Battery levels in [0.0, 1.0]
        assignment : np.ndarray(shape=(n_devices,))
            Tasks assigned to each device this round

        Returns
        -------
        np.ndarray(shape=(n_devices,))
            Per-device contribution weights
        """
        raw_weights = energy_levels * assignment.astype(float)

        total = np.sum(raw_weights)
        if total <= 0.0:
            # Fallback: uniform weights for active devices
            active_mask = assignment > 0
            n_active = int(np.sum(active_mask))
            weights = np.zeros(len(assignment))
            if n_active > 0:
                weights[active_mask] = 1.0 / n_active
            return weights

        # Normalize to [0, 1] range before clipping
        weights = raw_weights / total

        # Clip to [min_weight * uniform, max_weight * uniform] relative scale
        # Scale so that a uniform device gets weight=1/n_active
        active_mask = assignment > 0
        n_active = max(1, int(np.sum(active_mask)))
        uniform_weight = 1.0 / n_active

        weights_clipped = np.clip(
            weights,
            self.config.min_weight * uniform_weight,
            self.config.max_weight * uniform_weight
        )

        # Zero out deferred (assigned==0) devices
        weights_clipped[~active_mask] = 0.0

        if self.config.normalize_weights:
            weight_sum = np.sum(weights_clipped)
            if weight_sum > 0:
                weights_clipped = weights_clipped / weight_sum

        return weights_clipped

    def aggregate_gradients(
            self,
            gradients: List[np.ndarray],
            weights: np.ndarray
            ) -> np.ndarray:
        """
        Computes the weighted sum of device gradients.

        Parameters
        ----------
        gradients : List[np.ndarray]
            List of gradient arrays, one per device (may be None for deferred)
        weights : np.ndarray(shape=(n_devices,))
            Per-device contribution weights (sum to 1 for active devices)

        Returns
        -------
        np.ndarray
            Aggregated gradient (same shape as individual gradients)
        """
        aggregated = None
        for i, (grad, w) in enumerate(zip(gradients, weights)):
            if grad is None or w <= 0.0:
                continue
            weighted = w * grad
            if aggregated is None:
                aggregated = weighted.copy()
            else:
                aggregated += weighted

        if aggregated is None:
            # All devices deferred — return zero gradient matching first non-None shape
            for g in gradients:
                if g is not None:
                    return np.zeros_like(g)
            return np.zeros(1)

        return aggregated

    def maintain_momentum(
            self,
            aggregated_gradient: np.ndarray
            ) -> np.ndarray:
        """
        Applies EMA to the aggregated gradient for training momentum.

        running = momentum * running + (1 - momentum) * aggregated

        On the first call, running_gradient is initialized to aggregated_gradient.

        Parameters
        ----------
        aggregated_gradient : np.ndarray
            Aggregated gradient from the current round

        Returns
        -------
        np.ndarray
            Smoothed gradient after EMA update
        """
        if self.running_gradient is None:
            self.running_gradient = aggregated_gradient.copy()
        else:
            m = self.config.momentum
            self.running_gradient = (m * self.running_gradient
                                     + (1.0 - m) * aggregated_gradient)
        return self.running_gradient.copy()

    def get_scaled_gradients(
            self,
            gradients: List[np.ndarray],
            energy_levels: np.ndarray,
            assignment: np.ndarray
            ) -> np.ndarray:
        """
        Full EPGA pipeline: weight → aggregate → apply momentum → return.

        Parameters
        ----------
        gradients : List[np.ndarray]
            Per-device gradient arrays (None for deferred devices)
        energy_levels : np.ndarray(shape=(n_devices,))
            Current battery levels
        assignment : np.ndarray(shape=(n_devices,))
            Tasks assigned this round

        Returns
        -------
        np.ndarray
            Energy-proportional, momentum-smoothed aggregated gradient
        """
        weights = self.compute_energy_weights(energy_levels, assignment)
        aggregated = self.aggregate_gradients(gradients, weights)
        smoothed = self.maintain_momentum(aggregated)
        return smoothed

    def reset_momentum(self) -> None:
        """Resets the running gradient EMA (e.g., at start of new simulation)."""
        self.running_gradient = None

    def get_weight_entropy(
            self,
            energy_levels: np.ndarray,
            assignment: np.ndarray
            ) -> float:
        """
        Computes Shannon entropy of the weight distribution.

        Higher entropy = more uniform contributions (closer to FedAvg).
        Lower entropy = more concentrated on high-energy devices.

        Parameters
        ----------
        energy_levels : np.ndarray
        assignment : np.ndarray

        Returns
        -------
        float
            Entropy in nats; 0.0 if only one device is active
        """
        weights = self.compute_energy_weights(energy_levels, assignment)
        weights = weights[weights > 0]
        if len(weights) <= 1:
            return 0.0
        return float(-np.sum(weights * np.log(weights + 1e-12)))
