"""
Module for real-time device energy state tracking and simulation.

Provides DeviceEnergyState dataclass and EnergyMonitor for simulating
battery levels across FL training rounds, feeding into DETA-PS and PFTS.
"""

import numpy as np
from dataclasses import dataclass, field
from typing import List, Dict


@dataclass
class DeviceEnergyState:
    """
    Tracks the energy state of a single FL device.

    Attributes
    ----------
    device_id : int
        Unique identifier for the device
    battery_level : float
        Current battery level in [0.0, 1.0]
    charging : bool
        True if the device is currently plugged in / charging
    energy_per_task : float
        Baseline energy fraction drained per task assigned
    historical_energy : List[float]
        Battery level readings at the start of each round
    """
    device_id: int
    battery_level: float
    charging: bool
    energy_per_task: float
    historical_energy: List[float] = field(default_factory=list)


class EnergyMonitor:
    """
    Simulates and tracks real-time energy states of FL devices across rounds.

    Provides energy levels to DETA-PS for participation decisions and to
    PFTS for historical pattern recording and prediction.

    Parameters
    ----------
    n_devices : int
        Total number of devices
    rng_seed : int
        Seed for reproducible energy simulation
    initial_battery_mean : float
        Mean initial battery level (default 0.7)
    initial_battery_std : float
        Std dev of initial battery level (default 0.2)
    charge_probability : float
        Probability that a device is charging at any round (default 0.3)
    charge_rate : float
        Battery fraction recovered per round when charging (default 0.05)
    """

    def __init__(
            self,
            n_devices: int,
            rng_seed: int = 42,
            initial_battery_mean: float = 0.7,
            initial_battery_std: float = 0.2,
            charge_probability: float = 0.3,
            charge_rate: float = 0.05
            ):
        self.n_devices = n_devices
        self.rng_seed = rng_seed
        self.charge_probability = charge_probability
        self.charge_rate = charge_rate
        self.rng = np.random.default_rng(rng_seed)

        # Initialize device states
        battery_levels = np.clip(
            self.rng.normal(initial_battery_mean, initial_battery_std, n_devices),
            0.05, 1.0
        )
        # energy_per_task sampled in [0.001, 0.01] — each task drains 0.1-1% battery
        energy_per_task = self.rng.uniform(0.001, 0.01, n_devices)

        self.states: List[DeviceEnergyState] = [
            DeviceEnergyState(
                device_id=i,
                battery_level=float(battery_levels[i]),
                charging=False,
                energy_per_task=float(energy_per_task[i])
            )
            for i in range(n_devices)
        ]

    def simulate_round_start(self, round_id: int) -> None:
        """
        Simulates battery changes at the start of a new round.

        Randomly assigns charging state; charged devices gain battery,
        idle devices drain slightly from background activity.

        Parameters
        ----------
        round_id : int
            Current FL round index
        """
        charging_mask = self.rng.random(self.n_devices) < self.charge_probability
        for i, state in enumerate(self.states):
            state.charging = bool(charging_mask[i])
            if state.charging:
                # Charging: recover charge_rate fraction
                state.battery_level = min(1.0, state.battery_level + self.charge_rate)
            else:
                # Background drain: small constant drain (~0.5%)
                state.battery_level = max(0.0, state.battery_level - 0.005)

    def get_energy_levels(self) -> np.ndarray:
        """
        Returns current battery levels for all devices.

        Returns
        -------
        np.ndarray(shape=(n_devices,))
            Battery levels in [0.0, 1.0]
        """
        return np.array([s.battery_level for s in self.states])

    def update_after_round(
            self,
            assignment: np.ndarray,
            round_duration: float = 1.0
            ) -> None:
        """
        Drains battery proportional to tasks assigned in the completed round.

        Records energy level to each device's history before draining.

        Parameters
        ----------
        assignment : np.ndarray(shape=(n_devices,))
            Number of tasks assigned to each device this round
        round_duration : float
            Scaling factor for energy drain (default 1.0)
        """
        for i, state in enumerate(self.states):
            # Record energy level before this round's drain
            state.historical_energy.append(state.battery_level)
            # Drain proportional to tasks completed
            drain = state.energy_per_task * assignment[i] * round_duration
            state.battery_level = max(0.0, state.battery_level - drain)

    def get_historical_patterns(
            self,
            device_id: int,
            window: int = 10
            ) -> np.ndarray:
        """
        Returns recent battery level history for a device.

        Parameters
        ----------
        device_id : int
            Index of the device
        window : int
            Number of most recent rounds to return

        Returns
        -------
        np.ndarray
            Battery levels for the last `window` rounds (or fewer if not available)
        """
        history = self.states[device_id].historical_energy
        return np.array(history[-window:]) if history else np.array([])

    def send_feedback(self) -> Dict:
        """
        Compiles energy and workload status for DETA-PS and PFTS.

        Returns
        -------
        dict
            Keys: 'energy_levels', 'charging_mask', 'mean_battery', 'min_battery'
        """
        levels = self.get_energy_levels()
        charging = np.array([s.charging for s in self.states])
        return {
            'energy_levels': levels,
            'charging_mask': charging,
            'mean_battery': float(np.mean(levels)),
            'min_battery': float(np.min(levels)),
            'max_battery': float(np.max(levels)),
        }
