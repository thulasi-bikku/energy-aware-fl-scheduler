"""# Description of the experiment:
#
# - DETA-PS threshold sweep experiment.
# - We test DETA-PS in isolation across different energy threshold pairs.
# - High-energy thresholds: [0.4, 0.5, 0.6, 0.7, 0.8]
# - Low-energy thresholds:  [0.1, 0.2, 0.3]
# - Cost types: linear (constant marginal costs) and quadratic (increasing)
# - For each config: 10 rounds, 10 and 50 devices, tasks=1000
# - Metrics: Scheduler, HighThresh, LowThresh, Round, Devices, CostType,
#            TotalCost, ParticipationRate, DeferredCount, ActiveCount
# - RNG seeds [700..749] for cost generation.
# - Results written to results_experiment_deta_ps.csv
"""

import numpy as np
import code.support as support
import code.devices as devices
from code.deta_ps import DETAScheduler, DETAConfig
from code.energy_monitor import EnergyMonitor


logger = support.Logger('results_experiment_deta_ps.csv')
rng_seed_base = 700
tasks = 1000
n_rounds = 10
high_thresholds = [0.4, 0.5, 0.6, 0.7, 0.8]
low_thresholds = [0.1, 0.2, 0.3]


def run_deta_ps_experiment():
    """Entry point: sweeps DETA-PS thresholds across devices and cost types."""
    logger.header(__doc__)
    logger.store(
        'HighThresh,LowThresh,Round,Devices,CostType,'
        'TotalCost,ParticipationRate,DeferredCount,ActiveCount'
    )
    for n_devices in [10, 50]:
        for cost_type in ['linear', 'quadratic']:
            run_threshold_sweep(n_devices, cost_type)
    logger.finish()


def run_threshold_sweep(n_devices, cost_type):
    """
    Runs the DETA-PS threshold sweep for a given device count and cost type.

    Parameters
    ----------
    n_devices : int
    cost_type : str
        'linear' or 'quadratic'
    """
    print(f'- DETA-PS sweep: {n_devices} devices, {cost_type} costs.')

    # Build cost matrix
    cost = np.zeros(shape=(n_devices, tasks + 1))
    for i in range(n_devices):
        if cost_type == 'linear':
            devices.create_linear_costs(rng_seed_base + i, cost, i, tasks)
        else:
            devices.create_quadratic_costs(rng_seed_base + i, cost, i, tasks)

    lower_limit = np.full(shape=n_devices, fill_value=5, dtype=int)
    upper_limit = np.full(shape=n_devices, fill_value=tasks, dtype=int)
    np.put(upper_limit, np.arange(n_devices // 2, n_devices),
           2 * (tasks // n_devices))

    for high_thresh in high_thresholds:
        for low_thresh in low_thresholds:
            if low_thresh >= high_thresh:
                continue  # Invalid combination

            config = DETAConfig(
                high_energy_threshold=high_thresh,
                low_energy_threshold=low_thresh,
                min_participants=max(2, n_devices // 5),
                base_scheduler='marin'
            )
            deta = DETAScheduler(config)
            monitor = EnergyMonitor(
                n_devices=n_devices,
                rng_seed=rng_seed_base + int(high_thresh * 100)
            )

            for round_id in range(n_rounds):
                monitor.simulate_round_start(round_id)
                energy = monitor.get_energy_levels()

                assignment = deta.prioritize_and_assign(
                    energy, tasks, cost, lower_limit, upper_limit
                )
                monitor.update_after_round(assignment)

                active_list, deferred_list = deta.get_active_deferred_lists(energy)
                total_cost = support.get_total_cost(cost, assignment)
                part_rate = support.compute_participation_rate(assignment)

                logger.store(
                    f'{high_thresh},{low_thresh},{round_id},{n_devices},'
                    f'{cost_type},{total_cost:.6f},{part_rate:.4f},'
                    f'{len(deferred_list)},{len(active_list)}'
                )


if __name__ == '__main__':
    run_deta_ps_experiment()
