"""# Description of the experiment:
#
# - PFTS prediction accuracy and proactive scheduling experiment.
# - Tests PFTS across prediction window sizes: [3, 5, 10, 20]
# - Compares:
#     * Proactive (PFTS-predicted energy → DETA-PS assignment)
#     * Reactive  (current real-time energy → DETA-PS assignment)
# - Uses linear costs, 10 and 50 devices, tasks=1000
# - 40 rounds per configuration (enough for prediction to warm up)
# - Metrics: Scheduler, Window, Round, Devices, TotalCost,
#            ParticipationRate, PredictionMAE, MeanBattery
# - RNG seeds [800..849]
# - Results written to results_experiment_pfts.csv
"""

import numpy as np
import code.support as support
import code.devices as devices
from code.pfts import PFTSScheduler, PFTSConfig
from code.deta_ps import DETAScheduler, DETAConfig
from code.energy_monitor import EnergyMonitor


logger = support.Logger('results_experiment_pfts.csv')
rng_seed_base = 800
tasks = 1000
n_rounds = 40
prediction_windows = [3, 5, 10, 20]


def run_pfts_experiment():
    """Entry point: tests PFTS window sizes vs reactive scheduling."""
    logger.header(__doc__)
    logger.store(
        'Scheduler,Window,Round,Devices,TotalCost,'
        'ParticipationRate,PredictionMAE,MeanBattery'
    )
    for n_devices in [10, 50]:
        run_for_n_devices(n_devices)
    logger.finish()


def run_for_n_devices(n_devices):
    """
    Runs PFTS window sweep and reactive baseline for given device count.

    Parameters
    ----------
    n_devices : int
    """
    print(f'- PFTS experiment: {n_devices} devices.')

    cost = np.zeros(shape=(n_devices, tasks + 1))
    for i in range(n_devices):
        devices.create_linear_costs(rng_seed_base + i, cost, i, tasks)

    lower_limit = np.full(shape=n_devices, fill_value=5, dtype=int)
    upper_limit = np.full(shape=n_devices, fill_value=tasks, dtype=int)
    np.put(upper_limit, np.arange(n_devices // 2, n_devices),
           2 * (tasks // n_devices))

    # ── Reactive baseline (DETA-PS on current energy, no prediction) ─────────
    deta_config = DETAConfig(
        high_energy_threshold=0.6,
        low_energy_threshold=0.2,
        min_participants=max(2, n_devices // 5),
        base_scheduler='marin'
    )
    monitor_reactive = EnergyMonitor(n_devices=n_devices, rng_seed=rng_seed_base)
    deta_reactive = DETAScheduler(deta_config)

    for round_id in range(n_rounds):
        monitor_reactive.simulate_round_start(round_id)
        energy = monitor_reactive.get_energy_levels()
        a = deta_reactive.prioritize_and_assign(
            energy, tasks, cost, lower_limit, upper_limit
        )
        monitor_reactive.update_after_round(a)
        total_cost = support.get_total_cost(cost, a)
        part_rate = support.compute_participation_rate(a)

        logger.store(
            f'Reactive,0,{round_id},{n_devices},{total_cost:.6f},'
            f'{part_rate:.4f},0.0,{float(np.mean(energy)):.4f}'
        )

    # ── PFTS proactive (one run per window size) ──────────────────────────────
    for window in prediction_windows:
        pfts_config = PFTSConfig(
            history_window=window,
            low_usage_threshold=0.7,
            prediction_method='moving_average'
        )
        pfts = PFTSScheduler(
            n_devices=n_devices,
            pfts_config=pfts_config,
            deta_config=deta_config
        )
        monitor_pfts = EnergyMonitor(n_devices=n_devices, rng_seed=rng_seed_base)

        for round_id in range(n_rounds):
            monitor_pfts.simulate_round_start(round_id)
            energy = monitor_pfts.get_energy_levels()

            # Prediction MAE: compare predicted (previous round's forecast) vs actual
            predicted = pfts.predictor.predict_all_devices()
            if round_id == 0:
                mae = 0.0  # No history yet
            else:
                mae = float(np.mean(np.abs(predicted - energy)))

            a = pfts.get_proactive_assignment(
                tasks, cost, lower_limit, upper_limit, current_energy=energy
            )
            pfts.predictor.record_round(round_id, energy)
            monitor_pfts.update_after_round(a)

            total_cost = support.get_total_cost(cost, a)
            part_rate = support.compute_participation_rate(a)

            logger.store(
                f'PFTS,{window},{round_id},{n_devices},{total_cost:.6f},'
                f'{part_rate:.4f},{mae:.6f},{float(np.mean(energy)):.4f}'
            )


if __name__ == '__main__':
    run_pfts_experiment()
