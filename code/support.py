"""
Module containing support functions for the experiments
"""

import numpy as np
import shutil
from io import StringIO
from dataclasses import dataclass, field
from typing import List


class Logger:
    """
    Logging class to support the experiments.

    Attributes
    ----------
    filename : string
        Name of the file to write
    log_buffer : StringIO
        Text buffer containing results
    verbosity : boolean
        True if strings should be printed to the standard output too
    """

    def __init__(self, filename, verbosity=False):
        self.filename = filename
        self.log_buffer = StringIO()
        self.verbosity = verbosity

    def header(self, info):
        """
        Stores the header string in the log buffer.

        Parameters
        ----------
        info : string
            String to log
        """
        self.log_buffer.write(info)

    def store(self, info):
        """
        Stores the string in the log buffer.

        Parameters
        ----------
        info : string
            String to log
        """
        self.log_buffer.write(info + '\n')
        if self.verbosity is True:
            print(f'Result: {info}')

    def finish(self):
        """
        Writes the log buffer to a file.
        """
        with open(self.filename, 'w') as logfile:
            self.log_buffer.seek(0)
            shutil.copyfileobj(self.log_buffer, logfile)


def get_total_cost(
        cost,
        assignment
        ):
    """
    Computes the total cost of a given assignment of tasks to resources.

    Parameters
    ----------
    cost : np.ndarray(shape=(resources, tasks+1))
        Cost functions per resource (C)
    assignment : np.array(shape=(resources))
        Assignment of tasks to resources

    Returns
    -------
    numpy.float64
        Makespan

    Notes
    -----
    The total cost is the sum of the cost for all resources based on the
    number of tasks assigned to them.
    """
    # gets the cost for each resource indexed by the assignment array
    cost_by_resource = cost[np.arange(len(cost)), assignment]
    # gets the total cost
    total_cost = np.sum(cost_by_resource)
    return total_cost


def check_limits(
        assignment,
        lower_limit,
        upper_limit
        ):
    """
    Checks if any resource has less or more tasks than its limits.

    Parameters
    ----------
    assignment : np.array(shape=(resources))
        Assignment of tasks to resources
    lower_limit : np.array(shape=(resources), dtype=int)
        Lower limit of number of tasks per resource
    upper_limit : np.array(shape=(resources), dtype=int)
        Upper limit of number of tasks per resource

    Returns
    -------
    boolean
        True is the limits are respected
    """
    # np.any returns True if any of the values is True
    # True is in this case happens if any assignments disrespect the limits
    # beware that np.any gives other values for normal arrays (not np.array)
    any_below = np.any(assignment < lower_limit)
    any_above = np.any(assignment > upper_limit)
    return not (any_below or any_above)


def check_total_assigned(
        tasks,
        assignment
        ):
    """
    Checks if the total number of tasks assigned matches the number of tasks.

    Parameters
    ----------
    tasks : int
        Number of tasks (tau)
    assignment : np.array(shape=(resources))
        Assignment of tasks to resources

    Returns
    -------
    boolean
        True is they match
    """
    return tasks == np.sum(assignment)


@dataclass
class RoundMetrics:
    """
    Captures per-round performance metrics for Smart FLEAT experiments.

    Attributes
    ----------
    round_id : int
        FL round index
    total_cost : float
        Total energy cost of this round's assignment
    participation_rate : float
        Fraction of devices that received at least one task
    energy_efficiency : float
        Tasks completed per unit of total energy cost
    active_devices : List[int]
        Device indices that participated (assignment > 0)
    deferred_devices : List[int]
        Device indices that were deferred (assignment == 0)
    mean_battery : float
        Average battery level across all devices at round start
    """
    round_id: int
    total_cost: float
    participation_rate: float
    energy_efficiency: float
    active_devices: List[int] = field(default_factory=list)
    deferred_devices: List[int] = field(default_factory=list)
    mean_battery: float = 0.0


def compute_energy_efficiency(
        tasks: int,
        total_cost: float
        ) -> float:
    """
    Computes tasks completed per unit of total energy cost.

    Parameters
    ----------
    tasks : int
        Total number of tasks assigned
    total_cost : float
        Total energy/cost incurred

    Returns
    -------
    float
        Energy efficiency (tasks / cost); 0.0 if cost is zero
    """
    if total_cost <= 0.0:
        return 0.0
    return float(tasks) / float(total_cost)


def compute_participation_rate(
        assignment: np.ndarray
        ) -> float:
    """
    Computes the fraction of devices that received at least one task.

    Parameters
    ----------
    assignment : np.ndarray(shape=(resources,))
        Number of tasks assigned to each device

    Returns
    -------
    float
        Participation rate in [0.0, 1.0]
    """
    n_devices = len(assignment)
    if n_devices == 0:
        return 0.0
    active = int(np.sum(assignment > 0))
    return active / n_devices
