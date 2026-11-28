"""
tvlqr.py

Purpose:
    Designs the TVLQR controller and LQR controller

"""

from dataclasses import dataclass, field

import numpy as np
from pydrake.systems.primitives import Linearize
from pydrake.systems.controllers import (
    LinearQuadraticRegulator,
    FiniteHorizonLinearQuadraticRegulatorOptions,
    FiniteHorizonLinearQuadraticRegulator,
    MakeFiniteHorizonLinearQuadraticRegulator,
)


@dataclass
class TVLQRDesign:
    """
    Everything about the controller design

    Attributes
    ----------
    plant : plant
        Planning plant the controllers were designed on
    x_traj, u_traj : trajectories
        Nominal state and input trajectories
    Q, R : arrays
        State and actuation penalties (shared by TVLQR and LQR)
    t0, tf : float
        Start and end time of the nominal trajectory
    x_goal, u_goal : arrays
        Goal equilibrium (end of the nominal trajectory)
    A, B : arrays
        Linearization at the goal
    K_lqr, P : arrays
        LQR gain and cost-to-go at the goal (u = u_goal - K_lqr x_bar)
    res : FiniteHorizonLinearQuadraticRegulatorResult
        TVLQR solution: res.S(t), res.K(t), res.x0(t), res.u0(t), ...
    """

    plant: object
    x_traj: object
    u_traj: object
    Q: np.ndarray
    R: np.ndarray
    t0: float
    tf: float
    x_goal: np.ndarray
    u_goal: np.ndarray
    A: np.ndarray
    B: np.ndarray
    K_lqr: np.ndarray
    P: np.ndarray
    res: object
    _ctx: object = field(repr=False)
    _opts: object = field(repr=False)

    def make_controllers(self):
        """
        Builds new (tvlqr, lqr) controller Systems from this design.

        Call once for each Diagram built.
        """
        port = self.plant.get_actuation_input_port().get_index()
        tvlqr = MakeFiniteHorizonLinearQuadraticRegulator(
            self.plant, self._ctx, t0=self.t0, tf=self.tf,
            Q=self.Q, R=self.R, options=self._opts)
        lqr = LinearQuadraticRegulator(self.plant, self._ctx, self.Q, self.R,
                                       input_port_index=port)
        return (tvlqr, lqr)

    def S(self, t):
        """
        TVLQR cost-to-go matrix S(t); equals P for t >= tf
        """

        if t >= self.tf:
            return self.P
        return self.res.S.value(max(t, self.t0))
    

    def K(self, t):
        """
        Feedback gain at time t (TVLQR before tf, LQR after)
        """

        if t >= self.tf:
            return self.K_lqr
        return self.res.K.value(max(t, self.t0))

    def x_nom(self, t):
        """
        Nominal state at time t (held at x_goal after tf)
        """

        t = min(max(t, self.t0), self.tf)
        return self.res.x0.value(t).ravel()

    def x_bar(self, t, x):
        """
        Error from the nominal trajectory, x - x0(t)
        """

        return np.asarray(x).ravel() - self.x_nom(t)

    def V(self, t, x):
        """
        Candidate Lyapunov function x_bar' S(t) x_bar
        """

        xb = self.x_bar(t, x)
        return float(xb @ self.S(t) @ xb)

    def V_lqr(self, x):
        """
        LQR cost-to-go at the goal, (x - x_goal)' P (x - x_goal)
        """

        xb = np.asarray(x).ravel() - self.x_goal
        return float(xb @ self.P @ xb)


def make_tvlqr(plant, x_traj, u_traj, Q, R):
    """
    Designs a TVLQR controller bringing the system to the end of x_traj
    and an LQR controller to keep it there

    Parameters
    ----------
    plant : plant
        System plant (bare MultibodyPlant)
    x_traj : trajectory
        Trajectory for the state to follow
    u_traj : trajectory
        Trajectory for the actuation to follow
    Q : array
        State penalty
    R : array
        Actuation penalty

    Returns
    -------
    TVLQRDesign
    """

    Q = np.asarray(Q, dtype=float)
    R = np.asarray(R, dtype=float)
    port = plant.get_actuation_input_port().get_index()
    t0 = x_traj.start_time()
    tf = x_traj.end_time()
    x_goal = x_traj.value(tf).ravel()
    u_goal = u_traj.value(tf).ravel()

    # Linearizing at the goal
    ctx = plant.CreateDefaultContext()
    plant.SetPositionsAndVelocities(ctx, x_goal)
    plant.get_actuation_input_port().FixValue(ctx, u_goal)
    lin = Linearize(plant, ctx, input_port_index=port,
                    output_port_index=plant.get_state_output_port().get_index())
    A = lin.A()
    B = lin.B()

    # LQR at the goal
    (K_lqr, P) = LinearQuadraticRegulator(A, B, Q, R)

    # TVLQR along the trajectory, ending in the LQR
    opts = FiniteHorizonLinearQuadraticRegulatorOptions()
    opts.x0 = x_traj
    opts.u0 = u_traj
    opts.Qf = P
    opts.input_port_index = port
    opts.use_square_root_method = True
    res = FiniteHorizonLinearQuadraticRegulator(plant, ctx, t0=t0, tf=tf,
                                                Q=Q, R=R, options=opts)

    return TVLQRDesign(plant=plant, x_traj=x_traj, u_traj=u_traj, Q=Q, R=R,
                       t0=t0, tf=tf, x_goal=x_goal, u_goal=u_goal, A=A, B=B,
                       K_lqr=K_lqr, P=P, res=res, _ctx=ctx, _opts=opts)