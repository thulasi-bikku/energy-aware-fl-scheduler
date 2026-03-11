"""# Description of the experiment:
#
# - Full end-to-end Smart FLEAT pipeline experiment.
# - We simulate 50 FL rounds with 10 and 100 devices.
# - Cost functions follow linear (constant marginal cost) format.
# - We compare SmartFLEAT (DETA-PS + EPGA + PFTS) against:
#     * FedAvg (cost-oblivious equal distribution)
#     * MC2MKP (optimal static scheduler, energy-oblivious)
#     * MarIn (greedy static scheduler)
# - Metrics logged: Scheduler, Round, Devices, TotalCost,
#   ParticipationRate, EnergyEfficiency, MeanBattery, ActiveDevices
# - RNG seeds [600..699] for cost generation.
# - Results written to results_smart_fleat_full_pipeline.csv
"""

import numpy as np
import code.support as support
import code.devices as devices
import code.schedulers as schedulers
from code.smart_fleat import SmartFLEATScheduler, SmartFLEATConfig
from code.deta_ps import DETAConfig
from code.epga import EPGAConfig
from code.pfts import PFTSConfig
from code.energy_monitor import EnergyMonitor


logger = support.Logger('results_smart_fleat_full_pipeline.csv')
rng_seed_base = 600
n_rounds = 50
min_tasks = 1000
max_tasks = 1001   # Single task count for multi-round experiment


def run_full_pipeline():
    """Entry point: runs full pipeline comparison for 10 and 100 devices."""
    logger.header(__doc__)
    logger.store(
        'Scheduler,Round,Devices,TotalCost,ParticipationRate,'
        'EnergyEfficiency,MeanBattery,ActiveDevices'
    )
    run_for_n_devices(10)
    run_for_n_devices(100)
    logger.finish()


def run_for_n_devices(n_devices):
    """
    Runs all schedulers for a given number of devices over n_rounds.

    Parameters
    ----------
    n_devices : int
        Number of FL devices
    """
    print(f'- Running full pipeline for {n_devices} devices, {n_rounds} rounds.')
    tasks = min_tasks

    # Build cost matrix: linear costs, one row per device
    cost = np.zeros(shape=(n_devices, tasks + 1))
    for i in range(n_devices):
        devices.create_linear_costs(rng_seed_base + i, cost, i, tasks)

    lower_limit = np.full(shape=n_devices, fill_value=5, dtype=int)
    upper_limit = np.full(shape=n_devices, fill_value=tasks, dtype=int)
    # Second half of devices have a tighter upper limit
    np.put(upper_limit, np.arange(n_devices // 2, n_devices),
           2 * (tasks // n_devices))

    # ── Smart FLEAT ──────────────────────────────────────────────────────────
    sf_config = SmartFLEATConfig(
        n_devices=n_devices,
        n_tasks=tasks,
        n_rounds=n_rounds,
        base_scheduler='marin',
        energy_monitor_seed=rng_seed_base,
        deta_config=DETAConfig(
            high_energy_threshold=0.6,
            low_energy_threshold=0.2,
            min_participants=max(2, n_devices // 5),
            base_scheduler='marin'
        ),
        epga_config=EPGAConfig(momentum=0.9),
        pfts_config=PFTSConfig(
            history_window=10,
            prediction_method='moving_average'
        )
    )
    sf_scheduler = SmartFLEATScheduler(sf_config)
    sf_results = sf_scheduler.run_simulation(cost, lower_limit, upper_limit,
                                              base_rng_seed=rng_seed_base)
    for r in sf_results:
        logger.store(
            f'SmartFLEAT,{r.round_id},{n_devices},{r.total_cost:.6f},'
            f'{r.metrics.participation_rate:.4f},'
            f'{r.metrics.energy_efficiency:.6f},'
            f'{r.metrics.mean_battery:.4f},'
            f'{len(r.active_devices)}'
        )

    # ── FedAvg baseline: same rounds but static assignment ───────────────────
    fedavg_monitor = EnergyMonitor(
        n_devices=n_devices, rng_seed=rng_seed_base
    )
    for round_id in range(n_rounds):
        fedavg_monitor.simulate_round_start(round_id)
        energy = fedavg_monitor.get_energy_levels()
        a = schedulers.fedavg(tasks, n_devices)
        fedavg_monitor.update_after_round(a)
        total_cost = support.get_total_cost(cost, a)
        part_rate = support.compute_participation_rate(a)
        eff = support.compute_energy_efficiency(tasks, total_cost)
        logger.store(
            f'FedAvg,{round_id},{n_devices},{total_cost:.6f},'
            f'{part_rate:.4f},{eff:.6f},'
            f'{float(np.mean(energy)):.4f},{int(np.sum(a > 0))}'
        )

    # ── MC2MKP baseline: only feasible for small device counts; use MarIn otherwise ─
    mc2mkp_label = 'MC2MKP' if n_devices <= 20 else 'MarIn_Optimal'
    mc2mkp_monitor = EnergyMonitor(
        n_devices=n_devices, rng_seed=rng_seed_base
    )
    for round_id in range(n_rounds):
        mc2mkp_monitor.simulate_round_start(round_id)
        energy = mc2mkp_monitor.get_energy_levels()
        if n_devices <= 20:
            a = schedulers.mc2mkp(tasks, n_devices, cost, lower_limit, upper_limit)
        else:
            a = schedulers.marin(tasks, n_devices, cost, lower_limit, upper_limit)
        mc2mkp_monitor.update_after_round(a)
        total_cost = support.get_total_cost(cost, a)
        part_rate = support.compute_participation_rate(a)
        eff = support.compute_energy_efficiency(tasks, total_cost)
        logger.store(
            f'{mc2mkp_label},{round_id},{n_devices},{total_cost:.6f},'
            f'{part_rate:.4f},{eff:.6f},'
            f'{float(np.mean(energy)):.4f},{int(np.sum(a > 0))}'
        )

    # ── MarIn baseline ────────────────────────────────────────────────────────
    marin_monitor = EnergyMonitor(
        n_devices=n_devices, rng_seed=rng_seed_base
    )
    for round_id in range(n_rounds):
        marin_monitor.simulate_round_start(round_id)
        energy = marin_monitor.get_energy_levels()
        a = schedulers.marin(tasks, n_devices, cost, lower_limit, upper_limit)
        marin_monitor.update_after_round(a)
        total_cost = support.get_total_cost(cost, a)
        part_rate = support.compute_participation_rate(a)
        eff = support.compute_energy_efficiency(tasks, total_cost)
        logger.store(
            f'MarIn,{round_id},{n_devices},{total_cost:.6f},'
            f'{part_rate:.4f},{eff:.6f},'
            f'{float(np.mean(energy)):.4f},{int(np.sum(a > 0))}'
        )

    print(f'  Done. Smart FLEAT feedback: {sf_scheduler.get_feedback()}')


if __name__ == '__main__':
    run_full_pipeline()
