"""
Module implementing SmartFLEATScheduler: the top-level orchestrator
that integrates DETA-PS, EPGA, and PFTS into a unified FL pipeline.

Each round:
  1. EnergyMonitor simulates battery changes at round start
  2. PFTS predicts next-round energy and adjusts limits proactively
  3. DETA-PS classifies devices and assigns tasks energy-aware
  4. EPGA aggregates gradients proportional to energy and load
  5. EnergyMonitor drains battery after round
  6. PFTS records energy history for future prediction
  7. Feedback is compiled for the next round's adaptation
"""

import numpy as np
from dataclasses import dataclass, field
from typing import List, Optional, Dict

from code.energy_monitor import EnergyMonitor
from code.deta_ps import DETAScheduler, DETAConfig
from code.epga import EPGAggregator, EPGAConfig
from code.pfts import PFTSScheduler, PFTSConfig
from code.support import (
    get_total_cost,
    check_limits,
    check_total_assigned,
    compute_energy_efficiency,
    compute_participation_rate,
    RoundMetrics
)
from code.schedulers import mc2mkp, marin, fedavg


@dataclass
class SmartFLEATConfig:
    """
    Top-level configuration for the Smart FLEAT Scheduler.

    Attributes
    ----------
    n_devices : int
        Number of FL devices
    n_tasks : int
        Total number of tasks per round
    n_rounds : int
        Number of FL training rounds to simulate
    base_scheduler : str
        Scheduler used inside DETA-PS: 'mc2mkp', 'marin', or 'marco'
    energy_monitor_seed : int
        RNG seed for battery simulation
    initial_battery_mean : float
        Mean initial battery level for devices
    initial_battery_std : float
        Std dev of initial battery levels
    charge_probability : float
        Probability a device is charging each round
    deta_config : DETAConfig
        Configuration for DETA-PS
    epga_config : EPGAConfig
        Configuration for EPGA
    pfts_config : PFTSConfig
        Configuration for PFTS
    """
    n_devices: int = 10
    n_tasks: int = 1000
    n_rounds: int = 20
    base_scheduler: str = 'marin'
    energy_monitor_seed: int = 42
    initial_battery_mean: float = 0.7
    initial_battery_std: float = 0.2
    charge_probability: float = 0.3
    deta_config: DETAConfig = field(default_factory=DETAConfig)
    epga_config: EPGAConfig = field(default_factory=EPGAConfig)
    pfts_config: PFTSConfig = field(default_factory=PFTSConfig)


@dataclass
class RoundResult:
    """
    Complete result for one FL round.

    Attributes
    ----------
    round_id : int
        Round index (0-based)
    assignment : np.ndarray
        Tasks assigned per device
    total_cost : float
        Total energy/cost this round
    active_devices : List[int]
        Device indices that participated (assignment > 0)
    deferred_devices : List[int]
        Device indices excluded this round
    aggregated_gradient : np.ndarray
        EPGA-weighted aggregated gradient
    energy_levels : np.ndarray
        Battery levels at the start of this round
    metrics : RoundMetrics
        Derived performance metrics for logging
    valid : bool
        True if assignment passes all validation checks
    """
    round_id: int
    assignment: np.ndarray
    total_cost: float
    active_devices: List[int]
    deferred_devices: List[int]
    aggregated_gradient: np.ndarray
    energy_levels: np.ndarray
    metrics: RoundMetrics
    valid: bool


class SmartFLEATScheduler:
    """
    Smart FLEAT Scheduler: orchestrates the full energy-aware FL pipeline.

    Integrates EnergyMonitor, DETA-PS, EPGA, and PFTS to run multi-round
    FL simulations with dynamic, adaptive energy-aware scheduling.

    Parameters
    ----------
    config : SmartFLEATConfig
        Full pipeline configuration
    """

    def __init__(self, config: SmartFLEATConfig = None):
        self.config = config or SmartFLEATConfig()
        cfg = self.config

        # Override base_scheduler in deta_config to match top-level setting
        cfg.deta_config.base_scheduler = cfg.base_scheduler

        self.energy_monitor = EnergyMonitor(
            n_devices=cfg.n_devices,
            rng_seed=cfg.energy_monitor_seed,
            initial_battery_mean=cfg.initial_battery_mean,
            initial_battery_std=cfg.initial_battery_std,
            charge_probability=cfg.charge_probability
        )
        self.deta_ps = DETAScheduler(cfg.deta_config)
        self.epga = EPGAggregator(cfg.epga_config)
        self.pfts = PFTSScheduler(
            n_devices=cfg.n_devices,
            pfts_config=cfg.pfts_config,
            deta_config=cfg.deta_config
        )
        self.history: List[RoundResult] = []

    def _make_gradients(
            self,
            assignment: np.ndarray,
            energy_levels: np.ndarray,
            rng: np.random.Generator
            ) -> List[Optional[np.ndarray]]:
        """
        Simulates per-device gradients as random unit vectors.

        Deferred devices (assignment == 0) return None.
        The gradient magnitude is proportional to battery level and
        tasks assigned, reflecting more data processed = stronger signal.

        Parameters
        ----------
        assignment : np.ndarray
        energy_levels : np.ndarray
        rng : np.random.Generator

        Returns
        -------
        List of np.ndarray or None
        """
        grad_dim = 32  # Simulated model gradient dimension
        gradients = []
        for i, tasks_i in enumerate(assignment):
            if tasks_i == 0:
                gradients.append(None)
            else:
                # Scale magnitude by energy and tasks
                magnitude = float(energy_levels[i]) * float(tasks_i)
                g = rng.standard_normal(grad_dim) * magnitude
                gradients.append(g)
        return gradients

    def run_round(
            self,
            round_id: int,
            cost: np.ndarray,
            lower_limit: np.ndarray,
            upper_limit: np.ndarray,
            rng: Optional[np.random.Generator] = None
            ) -> RoundResult:
        """
        Executes one complete FL round through the Smart FLEAT pipeline.

        Steps:
          1. Simulate battery changes at round start
          2. Read real-time energy levels
          3. PFTS: proactive assignment using predicted energy
          4. DETA-PS: energy-aware participation and task assignment
          5. Simulate device gradients
          6. EPGA: energy-proportional gradient aggregation
          7. Update battery after round
          8. Record energy to PFTS history
          9. Compile RoundResult

        Parameters
        ----------
        round_id : int
        cost : np.ndarray(shape=(n_devices, n_tasks+1))
        lower_limit : np.ndarray(shape=(n_devices,), dtype=int)
        upper_limit : np.ndarray(shape=(n_devices,), dtype=int)
        rng : np.random.Generator or None

        Returns
        -------
        RoundResult
        """
        if rng is None:
            rng = np.random.default_rng(round_id)

        # Step 1: Simulate battery changes
        self.energy_monitor.simulate_round_start(round_id)

        # Step 2: Read energy
        energy_levels = self.energy_monitor.get_energy_levels()

        # Step 3 & 4: PFTS-guided, DETA-PS energy-aware assignment
        # On first few rounds (no history), PFTS falls back to current energy
        assignment = self.pfts.get_proactive_assignment(
            tasks=self.config.n_tasks,
            cost=cost,
            lower_limit=lower_limit,
            upper_limit=upper_limit,
            current_energy=energy_levels
        )

        # Validate and repair if needed
        if not check_total_assigned(self.config.n_tasks, assignment):
            # Fallback: use DETA-PS directly with current energy
            assignment = self.deta_ps.prioritize_and_assign(
                energy_levels, self.config.n_tasks, cost, lower_limit, upper_limit
            )

        # Step 5: Simulate gradients
        gradients = self._make_gradients(assignment, energy_levels, rng)

        # Step 6: EPGA aggregation
        aggregated_gradient = self.epga.get_scaled_gradients(
            gradients, energy_levels, assignment
        )

        # Step 7: Update battery after round (round_duration=1.0 per round)
        self.energy_monitor.update_after_round(assignment, round_duration=1.0)

        # Step 8: Record energy history for PFTS
        self.pfts.predictor.record_round(round_id, energy_levels)

        # Step 9: Compile results
        total_cost = float(get_total_cost(cost, assignment))
        active_devices, deferred_devices = self.deta_ps.get_active_deferred_lists(
            energy_levels
        )

        valid = (
            check_total_assigned(self.config.n_tasks, assignment)
            and check_limits(assignment, lower_limit, upper_limit)
        )

        metrics = RoundMetrics(
            round_id=round_id,
            total_cost=total_cost,
            participation_rate=compute_participation_rate(assignment),
            energy_efficiency=compute_energy_efficiency(
                self.config.n_tasks, total_cost
            ),
            active_devices=active_devices,
            deferred_devices=deferred_devices,
            mean_battery=float(np.mean(energy_levels))
        )

        result = RoundResult(
            round_id=round_id,
            assignment=assignment,
            total_cost=total_cost,
            active_devices=active_devices,
            deferred_devices=deferred_devices,
            aggregated_gradient=aggregated_gradient,
            energy_levels=energy_levels,
            metrics=metrics,
            valid=valid
        )
        self.history.append(result)
        return result

    def run_simulation(
            self,
            cost: np.ndarray,
            lower_limit: np.ndarray,
            upper_limit: np.ndarray,
            base_rng_seed: int = 0
            ) -> List[RoundResult]:
        """
        Runs n_rounds of federated learning using Smart FLEAT.

        Parameters
        ----------
        cost : np.ndarray(shape=(n_devices, n_tasks+1))
        lower_limit : np.ndarray
        upper_limit : np.ndarray
        base_rng_seed : int
            Base seed; each round uses base_rng_seed + round_id

        Returns
        -------
        List[RoundResult]
            Results for all rounds
        """
        results = []
        for round_id in range(self.config.n_rounds):
            rng = np.random.default_rng(base_rng_seed + round_id)
            result = self.run_round(round_id, cost, lower_limit, upper_limit, rng)
            results.append(result)
        return results

    def get_feedback(self) -> Dict:
        """
        Compiles a feedback summary from completed rounds.

        Used to adaptively tune DETA-PS thresholds for the next round.

        Returns
        -------
        dict
            Keys: avg_cost, avg_participation, avg_energy, cost_trend,
                  total_rounds
        """
        if not self.history:
            return {}

        costs = np.array([r.total_cost for r in self.history])
        participations = np.array([r.metrics.participation_rate
                                   for r in self.history])
        mean_batteries = np.array([r.metrics.mean_battery
                                   for r in self.history])

        # Cost trend: slope over rounds (positive = worsening)
        if len(costs) >= 2:
            x = np.arange(len(costs), dtype=float)
            cost_slope = float(np.polyfit(x, costs, 1)[0])
        else:
            cost_slope = 0.0

        return {
            'avg_cost': float(np.mean(costs)),
            'avg_participation': float(np.mean(participations)),
            'avg_energy': float(np.mean(mean_batteries)),
            'cost_trend': cost_slope,
            'total_rounds': len(self.history),
            'min_cost': float(np.min(costs)),
            'max_cost': float(np.max(costs))
        }

    def compare_with_baseline(
            self,
            cost: np.ndarray,
            lower_limit: np.ndarray,
            upper_limit: np.ndarray,
            energy_levels: np.ndarray,
            baseline: str = 'fedavg'
            ) -> Dict:
        """
        Compares Smart FLEAT assignment against a static baseline on one round.

        Parameters
        ----------
        cost : np.ndarray
        lower_limit : np.ndarray
        upper_limit : np.ndarray
        energy_levels : np.ndarray
        baseline : str
            'fedavg' or 'mc2mkp'

        Returns
        -------
        dict
            Keys: smart_fleat_cost, baseline_cost, cost_reduction_pct,
                  smart_fleat_participation, baseline_participation
        """
        n_devices = self.config.n_devices
        n_tasks = self.config.n_tasks

        # Smart FLEAT assignment (using current energy, no history needed)
        sf_assignment = self.deta_ps.prioritize_and_assign(
            energy_levels, n_tasks, cost, lower_limit, upper_limit
        )
        sf_cost = float(get_total_cost(cost, sf_assignment))
        sf_participation = compute_participation_rate(sf_assignment)

        # Baseline assignment
        if baseline == 'mc2mkp':
            bl_assignment = mc2mkp(n_tasks, n_devices, cost, lower_limit, upper_limit)
        else:
            bl_assignment = fedavg(n_tasks, n_devices)

        bl_cost = float(get_total_cost(cost, bl_assignment))
        bl_participation = compute_participation_rate(bl_assignment)

        reduction_pct = 0.0
        if bl_cost > 0:
            reduction_pct = 100.0 * (bl_cost - sf_cost) / bl_cost

        return {
            'smart_fleat_cost': sf_cost,
            'baseline_cost': bl_cost,
            'cost_reduction_pct': reduction_pct,
            'smart_fleat_participation': sf_participation,
            'baseline_participation': bl_participation,
            'baseline': baseline
        }
