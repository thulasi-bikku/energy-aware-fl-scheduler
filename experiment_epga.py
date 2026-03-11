"""# Description of the experiment:
#
# - EPGA gradient aggregation quality experiment.
# - Tests EPGA across three device energy distributions:
#     * all_high: mean battery ~ 0.85 (well-charged devices)
#     * mixed:    mean battery ~ 0.50 (typical mixed fleet)
#     * all_low:  mean battery ~ 0.20 (depleted devices)
# - For each distribution: 30 rounds, 10 and 50 devices, tasks=1000
# - Compares EPGA vs uniform aggregation (FedAvg-style equal weights)
# - Metrics: Aggregator, Distribution, Round, Devices, WeightEntropy,
#            GradientNorm, MeanWeight, StdWeight
# - RNG seeds [750..799]
# - Results written to results_experiment_epga.csv
"""

import numpy as np
import code.support as support
import code.devices as devices
from code.epga import EPGAggregator, EPGAConfig
from code.energy_monitor import EnergyMonitor


logger = support.Logger('results_experiment_epga.csv')
rng_seed_base = 750
tasks = 1000
n_rounds = 30

# Energy distribution parameters (mean, std)
distributions = {
    'all_high': (0.85, 0.05),
    'mixed':    (0.50, 0.15),
    'all_low':  (0.20, 0.05),
}


def run_epga_experiment():
    """Entry point: tests EPGA across energy distributions."""
    logger.header(__doc__)
    logger.store(
        'Aggregator,Distribution,Round,Devices,WeightEntropy,'
        'GradientNorm,MeanWeight,StdWeight'
    )
    for n_devices in [10, 50]:
        for dist_name in distributions:
            run_for_distribution(n_devices, dist_name)
    logger.finish()


def run_for_distribution(n_devices, dist_name):
    """
    Runs EPGA vs uniform aggregation for a given energy distribution.

    Parameters
    ----------
    n_devices : int
    dist_name : str
        Key in the distributions dict
    """
    mean_battery, std_battery = distributions[dist_name]
    print(f'- EPGA: {n_devices} devices, {dist_name} distribution.')

    rng = np.random.default_rng(rng_seed_base + n_devices)

    # Build cost matrix (linear costs, stable costs across distributions)
    cost = np.zeros(shape=(n_devices, tasks + 1))
    for i in range(n_devices):
        devices.create_linear_costs(rng_seed_base + i, cost, i, tasks)

    lower_limit = np.full(shape=n_devices, fill_value=5, dtype=int)
    upper_limit = np.full(shape=n_devices, fill_value=tasks, dtype=int)
    np.put(upper_limit, np.arange(n_devices // 2, n_devices),
           2 * (tasks // n_devices))

    # Assignment: equal split (to isolate EPGA behaviour from scheduler)
    import code.schedulers as schedulers
    assignment = schedulers.fedavg(tasks, n_devices)

    epga = EPGAggregator(EPGAConfig(momentum=0.9))
    grad_dim = 32

    for round_id in range(n_rounds):
        # Sample energy levels from the specified distribution each round
        energy = np.clip(
            rng.normal(mean_battery, std_battery, n_devices), 0.01, 1.0
        )

        # Simulated gradients
        gradients = [
            rng.standard_normal(grad_dim) * float(energy[i]) * float(assignment[i])
            for i in range(n_devices)
        ]

        # EPGA aggregation
        weights_epga = epga.compute_energy_weights(energy, assignment)
        agg_epga = epga.aggregate_gradients(gradients, weights_epga)
        entropy_epga = epga.get_weight_entropy(energy, assignment)

        logger.store(
            f'EPGA,{dist_name},{round_id},{n_devices},'
            f'{entropy_epga:.6f},{float(np.linalg.norm(agg_epga)):.6f},'
            f'{float(np.mean(weights_epga[weights_epga > 0])):.6f},'
            f'{float(np.std(weights_epga[weights_epga > 0])):.6f}'
        )

        # Uniform aggregation (equal weights for all active devices)
        n_active = int(np.sum(assignment > 0))
        weights_uniform = np.where(assignment > 0, 1.0 / max(1, n_active), 0.0)
        agg_uniform = epga.aggregate_gradients(gradients, weights_uniform)
        active_w = weights_uniform[weights_uniform > 0]
        entropy_uniform = float(-np.sum(active_w * np.log(active_w + 1e-12)))

        logger.store(
            f'Uniform,{dist_name},{round_id},{n_devices},'
            f'{entropy_uniform:.6f},{float(np.linalg.norm(agg_uniform)):.6f},'
            f'{float(np.mean(active_w)):.6f},'
            f'{float(np.std(active_w)):.6f}'
        )

    epga.reset_momentum()


if __name__ == '__main__':
    run_epga_experiment()
