"""
Module implementing PFTS: Power-Aware Federated Task Sequencing.

PFTS uses historical device energy patterns to predict future energy
availability, enabling proactive (forward-looking) task scheduling
rather than purely reactive (current-state) scheduling.

Key insight: A device predicted to be fully charged next round should
receive more tasks now if the energy trend supports it. A device showing
declining battery should be scheduled conservatively.
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Dict, List, Optional
from scipy import stats as scipy_stats

from code.deta_ps import DETAScheduler, DETAConfig


@dataclass
class PFTSConfig:
    """
    Configuration for PFTS behaviour.

    Attributes
    ----------
    history_window : int
        Number of past rounds used for energy prediction (default 10)
    low_usage_threshold : float
        Battery level above which a device is in a 'low usage period'
        — i.e., it can safely receive heavier loads (default 0.7)
    prediction_method : str
        'moving_average' or 'linear_regression' (default 'moving_average')
    proactive_scale : float
        Factor to scale upper_limit up for low-usage-period devices (default 1.2)
    conservative_scale : float
        Factor to scale upper_limit down for declining-energy devices (default 0.7)
    """
    history_window: int = 10
    low_usage_threshold: float = 0.7
    prediction_method: str = 'moving_average'
    proactive_scale: float = 1.2
    conservative_scale: float = 0.7


class EnergyPatternPredictor:
    """
    Records historical energy patterns and predicts future device energy levels.

    Parameters
    ----------
    n_devices : int
        Total number of FL devices
    config : PFTSConfig
        PFTS configuration (uses history_window and prediction_method)
    """

    def __init__(self, n_devices: int, config: PFTSConfig = None):
        self.n_devices = n_devices
        self.config = config or PFTSConfig()
        # history[device_id] = list of battery readings, one per round
        self.history: Dict[int, List[float]] = {i: [] for i in range(n_devices)}

    def record_round(
            self,
            round_id: int,
            energy_levels: np.ndarray
            ) -> None:
        """
        Appends current energy levels to each device's history.

        Parameters
        ----------
        round_id : int
            Current FL round index (used for logging; not stored)
        energy_levels : np.ndarray(shape=(n_devices,))
            Battery levels at the start of this round
        """
        for i in range(self.n_devices):
            self.history[i].append(float(energy_levels[i]))

    def predict_next_energy(self, device_id: int) -> float:
        """
        Predicts the battery level of a device in the next round.

        Falls back to the last known value if insufficient history.

        Parameters
        ----------
        device_id : int
            Device to predict

        Returns
        -------
        float
            Predicted battery level in [0.0, 1.0]
        """
        window = self.config.history_window
        hist = self.history[device_id]

        if len(hist) == 0:
            return 0.5  # Neutral prior with no history

        recent = hist[-window:]  # Last `window` readings

        if len(recent) < 2:
            return float(recent[-1])

        if self.config.prediction_method == 'linear_regression':
            x = np.arange(len(recent), dtype=float)
            slope, intercept, *_ = scipy_stats.linregress(x, recent)
            # Predict one step ahead
            predicted = slope * len(recent) + intercept
        else:
            # moving_average
            predicted = float(np.mean(recent))

        return float(np.clip(predicted, 0.0, 1.0))

    def predict_all_devices(self) -> np.ndarray:
        """
        Returns predicted energy for all devices for the next round.

        Returns
        -------
        np.ndarray(shape=(n_devices,))
            Predicted battery levels in [0.0, 1.0]
        """
        return np.array([self.predict_next_energy(i)
                         for i in range(self.n_devices)])

    def get_energy_trend(self, device_id: int) -> float:
        """
        Returns the slope of the energy trend for a device.

        Positive = charging trend; negative = draining trend.

        Parameters
        ----------
        device_id : int

        Returns
        -------
        float
            Slope in battery-level-per-round units; 0.0 if insufficient history
        """
        window = self.config.history_window
        hist = self.history[device_id][-window:]
        if len(hist) < 2:
            return 0.0
        x = np.arange(len(hist), dtype=float)
        slope, *_ = scipy_stats.linregress(x, hist)
        return float(slope)


class PFTSScheduler:
    """
    Power-Aware Federated Task Sequencer.

    Uses EnergyPatternPredictor to forecast next-round energy and
    adjusts task assignment limits accordingly:
    - Devices predicted to have high energy get expanded upper limits
    - Devices showing declining trends get reduced upper limits

    Parameters
    ----------
    n_devices : int
        Total number of FL devices
    pfts_config : PFTSConfig
        PFTS configuration
    deta_config : DETAConfig
        DETA-PS configuration for the inner scheduler
    """

    def __init__(
            self,
            n_devices: int,
            pfts_config: PFTSConfig = None,
            deta_config: DETAConfig = None
            ):
        self.n_devices = n_devices
        self.config = pfts_config or PFTSConfig()
        self.predictor = EnergyPatternPredictor(n_devices, self.config)
        self.deta_ps = DETAScheduler(deta_config or DETAConfig())

    def identify_low_usage_periods(self) -> List[int]:
        """
        Returns device IDs predicted to have high energy next round.

        These are candidates for heavier task loads (low usage period =
        lots of energy available).

        Returns
        -------
        List[int]
            Device indices with predicted energy >= low_usage_threshold
        """
        predicted = self.predictor.predict_all_devices()
        return [i for i in range(self.n_devices)
                if predicted[i] >= self.config.low_usage_threshold]

    def _adjust_limits_by_prediction(
            self,
            lower_limit: np.ndarray,
            upper_limit: np.ndarray
            ) -> np.ndarray:
        """
        Adjusts upper limits based on predicted energy and trend.

        Parameters
        ----------
        lower_limit : np.ndarray
        upper_limit : np.ndarray

        Returns
        -------
        np.ndarray
            Adjusted upper limits
        """
        predicted = self.predictor.predict_all_devices()
        adj_upper = upper_limit.copy().astype(float)

        for i in range(self.n_devices):
            trend = self.predictor.get_energy_trend(i)
            gap = upper_limit[i] - lower_limit[i]

            if predicted[i] >= self.config.low_usage_threshold and trend >= 0:
                # Low-usage period: device has and is gaining energy → expand
                adj_upper[i] = lower_limit[i] + gap * self.config.proactive_scale
            elif trend < -0.02:
                # Declining trend → be conservative
                adj_upper[i] = lower_limit[i] + gap * self.config.conservative_scale

        # Clip to integers, ensure upper >= lower
        adj_upper = np.maximum(np.round(adj_upper).astype(int), lower_limit)
        return adj_upper

    def schedule_by_energy_pattern(
            self,
            tasks: int,
            cost: np.ndarray,
            lower_limit: np.ndarray,
            upper_limit: np.ndarray,
            current_energy: Optional[np.ndarray] = None
            ) -> np.ndarray:
        """
        Schedules tasks using predicted energy rather than current energy.

        Uses EnergyPatternPredictor to forecast next-round states and
        passes them to DETA-PS for participation decisions.

        Parameters
        ----------
        tasks : int
            Total tasks to assign
        cost : np.ndarray(shape=(n_devices, tasks+1))
            Cost matrix
        lower_limit : np.ndarray
        upper_limit : np.ndarray
        current_energy : np.ndarray or None
            If provided, used as fallback when no history exists

        Returns
        -------
        np.ndarray(shape=(n_devices,))
            Proactive task assignment
        """
        # Get predicted energy for next round
        predicted_energy = self.predictor.predict_all_devices()
        # If no history yet, fall back to current energy
        if current_energy is not None:
            has_history = np.array([
                len(self.predictor.history[i]) > 0
                for i in range(self.n_devices)
            ])
            predicted_energy = np.where(has_history, predicted_energy, current_energy)

        # Adjust limits based on prediction
        adj_upper = self._adjust_limits_by_prediction(lower_limit, upper_limit)

        # Delegate to DETA-PS with predicted energy levels
        assignment = self.deta_ps.prioritize_and_assign(
            predicted_energy, tasks, cost, lower_limit, adj_upper
        )
        return assignment

    def get_proactive_assignment(
            self,
            tasks: int,
            cost: np.ndarray,
            lower_limit: np.ndarray,
            upper_limit: np.ndarray,
            current_energy: Optional[np.ndarray] = None
            ) -> np.ndarray:
        """
        Main entry point: returns the proactively scheduled task assignment.

        Combines energy pattern prediction with DETA-PS energy-aware routing.

        Parameters
        ----------
        tasks : int
        cost : np.ndarray
        lower_limit : np.ndarray
        upper_limit : np.ndarray
        current_energy : np.ndarray or None
            Current real-time energy (used as fallback)

        Returns
        -------
        np.ndarray(shape=(n_devices,))
            Proactive task assignment
        """
        return self.schedule_by_energy_pattern(
            tasks, cost, lower_limit, upper_limit, current_energy
        )
