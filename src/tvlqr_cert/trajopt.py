"""
trajopt.py

Purpose:
    Creates a planned trajectory

"""

import numpy as np
from pydrake.planning import DirectCollocation
from pydrake.solvers import Solve
from pydrake.trajectories import PiecewisePolynomial

def plan_traj(plant,
              x0,
              xf,
              R,
              final_cost,
              x_min=None,
              x_max=None,
              u_min=None,
              u_max=None,
              dt_min=0.05,
              dt_max=0.07,
              knots=121,
              T=4.0):
    """
    Plans a trajectory subject to the given constraints

    Parameters
    ----------
    plant : plant
        System plant
    x0 : array
        Trajectory start position
    xf : array
        Trajectory end position
    R : array
        Quadratic actuation penatly
    final_cost : float
        Time penalty
    x_min : array
        Lower bound on x
    x_max : array
        Upper bound on x
    u_min : array
        Lower bound on u
    u_max : array
        Upper bound on u
    dt_min : float
        Minimum time step
    dt_max : float
        Maximum time step
    knots : int
        Number of sample points
    T : float
        Time horizon of the guess trajectory
    """

    port = plant.get_actuation_input_port().get_index()

    dircol = DirectCollocation(
            plant, plant.CreateDefaultContext(),
            num_time_samples=knots,
            minimum_time_step=dt_min, maximum_time_step=dt_max,
            input_port_index=port)

    prog = dircol.prog()
    u = dircol.input()
    x = dircol.state()

    # Building constraints
    dircol.AddEqualTimeIntervalsConstraints()
    if x_min is not None:
        for i in range(len(x_min)):
            if x_min[i] is not None:
                dircol.AddConstraintToAllKnotPoints(x_min[i] <= x[i])
                dircol.AddConstraintToAllKnotPoints(x[i] <= x_max[i])
    if u_min is not None:
        for i in range(len(u_min)):
            if u_min[i] is not None:
                dircol.AddConstraintToAllKnotPoints(u_min[i] <= u[i])
                dircol.AddConstraintToAllKnotPoints(u[i] <= u_max[i])
    prog.AddBoundingBoxConstraint(x0, x0, dircol.initial_state())
    prog.AddBoundingBoxConstraint(xf, xf, dircol.final_state())
    prog.AddBoundingBoxConstraint(0, 0, dircol.input(knots - 1))

    dircol.AddRunningCost(u.T @ R @ u)
    dircol.AddFinalCost(final_cost * dircol.time())

    # Different configurations for solving
    horizon = (knots - 1) * dt_max
    durations = [T] + [d for d in (2, 4, 6, 8, 10, 12, 16, 20) if d != T and d <= horizon]

    # Solving the program
    for d in durations:
        guess = PiecewisePolynomial.FirstOrderHold([0.0, d], np.column_stack((x0, xf)))
        dircol.SetInitialTrajectory(PiecewisePolynomial(), guess)
        result = Solve(prog)
        if result.is_success():
            x_traj = dircol.ReconstructStateTrajectory(result)
            u_traj = dircol.ReconstructInputTrajectory(result)
            return (x_traj, u_traj)
    raise RuntimeError(f"Failure: {result.get_solution_result()}")