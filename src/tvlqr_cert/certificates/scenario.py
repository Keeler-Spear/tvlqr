"""
scenario.py

Purpose:
    Creates a certification for a TVLQR with the scenario approach

"""

import numpy as np
from tvlqr_cert.certificates.goal import goal_value

def calc_min_samples(beta, epsilon):
    """
    Computes the minimum number of samples neccesary for a scenario
    approach certification

    Parameters
    ----------
    beta : float
        Confidence parameter
    epsilon : float
        Violation parameter
    """

    return np.ceil(np.log(beta) / np.log(1 - epsilon))

def create_cert(sim, box, N, rho_f, rho_max=1000000, seed=None):
    """
    Creates a certificate of an elipsoidal region using the scenarioo
    approach 

    Parameters
    ----------
    sim : ClosedLoopSim
        Simulator of system with a closed loop controller
    box : list
        Region to sample; list of arrays of the form [x_min, x_max]
    N : int
        Number of samples
    rho_f : float
        Goal level set, x_bar(tf)' Q_f x_bar(tf) <= rho_f
    rho_max : float
        Default value for rho when no trajectory fails to reach the goal
    seed : ind
        Random seed
    """

    n = len(box)
    ics = np.zeros((N,n))
    term_points = np.zeros((N,n))
    rng = np.random.default_rng(seed=seed)
    outside_goal = [0] * N # 1 if outside the goal

    # Sample initial conditions
    for i in range(N):
        for j in range(n):
            ics[i][j] = rng.uniform(low=box[j][0], high=box[j][1])

    term_points = np.zeros((N,n))

    # Simulate trajectories
    for i in range(N):
        ic = ics[i]
        out = sim.run(ic)
        term_points[i] = out.x_end
        if goal_value(sim.design, out.x_end, rho_f) > 0:
            outside_goal[i] = 1

    costs = np.array([sim.design.V_0(ic) for ic in ics])

    # Optimizing rho
    rho = rho_max
    for i in range(N):
        if outside_goal[i] == 1 and costs[i] < rho:
            rho = costs[i]
            
    return (rho, ics, outside_goal, costs)