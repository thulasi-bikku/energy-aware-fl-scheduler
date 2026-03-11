"""
Module implementing DETA-PS: Dynamic Energy Thresholding and
Adaptive Participation Scheduler.

DETA-PS monitors real-time device energy levels and:
  - Classifies devices as active, reduced-capacity, or deferred
  - Prioritizes high-energy devices for full task loads
  - Reduces upper limits for mid-energy devices
  - Excludes (defers) low-energy devices from participation
  - Redistributes deferred tasks to active devices via existing schedulers
"""

import numpy as np
from dataclasses import dataclass
from typing import Tuple, List

from code.schedulers import mc2mkp, marin, marco


@dataclass
class DETAConfig:
    """
    Configuration for DETA-PS behaviour.

    Attributes
    ----------
    high_energy_threshold : float
        Devices with battery >= this threshold participate fully (default 0.6)
    low_energy_threshold : float
        Devices with battery < this threshold are deferred (default 0.2)
    min_participants : int
        Minimum number of devices that must participate each round (default 2)
    max_defer_fraction : float
        Maximum fraction of devices that may be deferred (default 0.5)
    reduced_capacity_factor : float
        Upper-limit scale for reduced-energy devices, in (0, 1] (default 0.5)
    base_scheduler : str
        Scheduler to use for active devices: 'mc2mkp', 'marin', or 'marco'
    """
    high_energy_threshold: float = 0.6
    low_energy_threshold: float = 0.2
    min_participants: int = 2
    max_defer_fraction: float = 0.5
    reduced_capacity_factor: float = 0.5
    base_scheduler: str = 'marin'


class DETAScheduler:
    """
    Dynamic Energy Thresholding and Adaptive Participation Scheduler.

    Wraps existing optimal/heuristic schedulers with an energy-aware
    participation layer. Deferred devices receive zero tasks; their
    load is redistributed to active devices.

    Parameters
    ----------
    config : DETAConfig
        Scheduler configuration
    """

    def __init__(self, config: DETAConfig = None):
        self.config = config or DETAConfig()

    def compute_thresholds(
            self,
            energy_levels: np.ndarray
            ) -> Tuple[float, float]:
        """
        Computes adaptive thresholds from the current energy distribution.

        Uses percentile-based thresholds unless the config values already
        discriminate well across the observed distribution.

        Parameters
        ----------
        energy_levels : np.ndarray
            Battery levels in [0.0, 1.0] for all devices

        Returns
        -------
        (high_thresh, low_thresh) : Tuple[float, float]
            Effective thresholds for this round
        """
        # Clamp config thresholds to actual observed range
        p25 = float(np.percentile(energy_levels, 25))
        p75 = float(np.percentile(energy_levels, 75))

        high_thresh = max(self.config.high_energy_threshold,
                          min(p75, float(np.max(energy_levels)) - 0.01))
        low_thresh = min(self.config.low_energy_threshold,
                         max(p25 * 0.5, float(np.min(energy_levels)) + 0.01))

        # Ensure ordering
        if low_thresh >= high_thresh:
            low_thresh = high_thresh * 0.33
        return high_thresh, low_thresh

    def classify_devices(
            self,
            energy_levels: np.ndarray
            ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Classifies devices into three participation tiers.

        Parameters
        ----------
        energy_levels : np.ndarray
            Battery levels in [0.0, 1.0]

        Returns
        -------
        active : np.ndarray
            Indices of fully-participating devices (energy >= high_thresh)
        reduced : np.ndarray
            Indices of reduced-capacity devices (low_thresh <= energy < high_thresh)
        deferred : np.ndarray
            Indices of deferred devices (energy < low_thresh)
        """
        high_thresh, low_thresh = self.compute_thresholds(energy_levels)
        indices = np.arange(len(energy_levels))

        active = indices[energy_levels >= high_thresh]
        reduced = indices[(energy_levels >= low_thresh) &
                          (energy_levels < high_thresh)]
        deferred = indices[energy_levels < low_thresh]

        # Enforce min_participants: promote highest-energy deferred/reduced if needed
        n_participating = len(active) + len(reduced)
        if n_participating < self.config.min_participants and len(deferred) > 0:
            n_promote = self.config.min_participants - n_participating
            # Sort deferred by energy descending, promote top n_promote
            deferred_sorted = deferred[np.argsort(energy_levels[deferred])[::-1]]
            promoted = deferred_sorted[:n_promote]
            deferred = deferred_sorted[n_promote:]
            reduced = np.concatenate([reduced, promoted])

        # Enforce max_defer_fraction: force-promote if too many would be deferred
        n_devices = len(energy_levels)
        max_deferred = int(self.config.max_defer_fraction * n_devices)
        if len(deferred) > max_deferred:
            excess = len(deferred) - max_deferred
            deferred_sorted = deferred[np.argsort(energy_levels[deferred])[::-1]]
            promoted = deferred_sorted[:excess]
            deferred = deferred_sorted[excess:]
            reduced = np.concatenate([reduced, promoted])

        return active, reduced, deferred

    def prioritize_and_assign(
            self,
            energy_levels: np.ndarray,
            tasks: int,
            cost: np.ndarray,
            lower_limit: np.ndarray,
            upper_limit: np.ndarray
            ) -> np.ndarray:
        """
        Produces an energy-aware task assignment.

        Deferred devices are excluded (upper_limit set to lower_limit).
        Reduced-energy devices have their upper_limit scaled down.
        The configured base scheduler assigns tasks to the remaining devices.

        Parameters
        ----------
        energy_levels : np.ndarray(shape=(n_devices,))
            Current battery levels
        tasks : int
            Total tasks to assign
        cost : np.ndarray(shape=(n_devices, tasks+1))
            Cost matrix
        lower_limit : np.ndarray(shape=(n_devices,), dtype=int)
            Minimum tasks per device
        upper_limit : np.ndarray(shape=(n_devices,), dtype=int)
            Maximum tasks per device

        Returns
        -------
        np.ndarray(shape=(n_devices,))
            Task assignment (0 for deferred devices)
        """
        n_devices = len(energy_levels)
        active, reduced, deferred = self.classify_devices(energy_levels)

        # Build modified limits
        adj_upper = upper_limit.copy()
        adj_lower = lower_limit.copy()

        # Deferred devices: set upper_limit == lower_limit so they get exactly
        # lower_limit tasks (or 0 if lower_limit is 0)
        for d in deferred:
            adj_upper[d] = adj_lower[d]

        # Reduced devices: scale upper limit down
        factor = self.config.reduced_capacity_factor
        for r in reduced:
            gap = upper_limit[r] - lower_limit[r]
            adj_upper[r] = lower_limit[r] + max(1, int(gap * factor))

        # Ensure upper >= lower everywhere
        adj_upper = np.maximum(adj_upper, adj_lower)

        # Safety check: total upper capacity must cover all tasks.
        # If restricting deferred/reduced devices makes it impossible to
        # assign all tasks, progressively relax limits until feasible.
        total_capacity = int(np.sum(adj_upper))
        if total_capacity < tasks:
            # Step 1: restore reduced devices to original upper limits
            for r in reduced:
                adj_upper[r] = upper_limit[r]
            total_capacity = int(np.sum(adj_upper))
        if total_capacity < tasks:
            # Step 2: restore deferred devices to original upper limits
            for d in deferred:
                adj_upper[d] = upper_limit[d]
            total_capacity = int(np.sum(adj_upper))
        if total_capacity < tasks:
            # Step 3: last resort — restore all limits entirely
            adj_upper = upper_limit.copy()

        # Also ensure sum of lower limits does not exceed tasks
        # (can happen if lower_limit was set too high externally)
        if int(np.sum(adj_lower)) > tasks:
            adj_lower = np.minimum(adj_lower, tasks // max(1, n_devices))
            adj_lower = np.maximum(adj_lower, 0)

        # Run base scheduler on the adjusted limits
        resources = n_devices
        if self.config.base_scheduler == 'mc2mkp':
            assignment = mc2mkp(tasks, resources, cost, adj_lower, adj_upper)
        elif self.config.base_scheduler == 'marco':
            assignment = marco(tasks, resources, cost, adj_lower, adj_upper)
        else:
            assignment = marin(tasks, resources, cost, adj_lower, adj_upper)

        return assignment

    def balance_workload(
            self,
            assignment: np.ndarray,
            energy_levels: np.ndarray
            ) -> np.ndarray:
        """
        Validates that total tasks are correctly distributed.

        If any deferred device still holds tasks above lower_limit due to
        limit adjustments, redistributes the surplus to the most energetic
        active device.

        Parameters
        ----------
        assignment : np.ndarray
            Current task assignment
        energy_levels : np.ndarray
            Device battery levels

        Returns
        -------
        np.ndarray
            Balanced assignment
        """
        assignment = assignment.copy()
        _, _, deferred = self.classify_devices(energy_levels)

        for d in deferred:
            surplus = assignment[d]
            if surplus > 0:
                # Give surplus to the device with highest energy
                best = int(np.argmax(energy_levels))
                assignment[best] += surplus
                assignment[d] = 0

        return assignment

    def get_active_deferred_lists(
            self,
            energy_levels: np.ndarray
            ) -> Tuple[List[int], List[int]]:
        """
        Returns lists of active and deferred device indices.

        Parameters
        ----------
        energy_levels : np.ndarray

        Returns
        -------
        (active_list, deferred_list) : Tuple[List[int], List[int]]
        """
        active, reduced, deferred = self.classify_devices(energy_levels)
        active_list = list(np.concatenate([active, reduced]).astype(int))
        deferred_list = list(deferred.astype(int))
        return active_list, deferred_list
