"""
hj_reach.py

Purpose:
    Creates a certification for a TVLQR with Hamilton-Jacobi reachability

"""

import numpy as np
from tvlqr_cert.certificates.goal import goal_value

def create_cert(sim, box, n_grid, rho_f, rho_max=1000000):
    """
    Creates an exact certificate using HJ reachability

    Parameters
    ----------
    sim : ClosedLoopSim
        Simulator of system with a closed loop controller
    box : list
        Region to sample; list of arrays of the form [x_min, x_max]
    n_grid : int or list of int
        Number of grid points along each dimension
    rho_f : float
        Goal level set, x_bar(tf)' Q_f x_bar(tf) <= rho_f
    rho_max : float
        Default value for rho when no trajectory fails to reach the goal
    """

    # Building initial conditons
    n = len(box)
    if np.isscalar(n_grid):
        n_grid = [int(n_grid)] * n
    axes = [np.linspace(box[j][0], box[j][1], n_grid[j]) for j in range(n)]
    mesh = np.meshgrid(*axes, indexing="ij")
    ics = np.stack([m.ravel() for m in mesh], axis=1)
    N = ics.shape[0]
    term_points = np.zeros((N, n))
    V_flat = np.zeros(N)
    outside_goal = [0] * N # 1 if outside the goal

    # Simulate trajectories
    for i in range(N):
        ic = ics[i]
        out = sim.run(ic)
        term_points[i] = out.x_end
        V_flat[i] = goal_value(sim.design, out.x_end, rho_f)
        if V_flat[i] > 0:
            outside_goal[i] = 1

    costs = np.array([sim.design.V_0(ic) for ic in ics])

    # Largest Sublevel set inside the BRS
    rho = rho_max
    for i in range(N):
        if outside_goal[i] == 1 and costs[i] < rho:
            rho = costs[i]

    V_hj = V_flat.reshape([len(a) for a in axes])
    return (V_hj, axes, ics, outside_goal, rho, costs)