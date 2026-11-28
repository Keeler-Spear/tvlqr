"""
sim.py

Purpose:
    Simulates the pendulum systems

"""

import numpy as np
from dataclasses import dataclass
from pydrake.systems.framework import DiagramBuilder, LeafSystem
from pydrake.systems.primitives import LogVectorOutput
from pydrake.systems.analysis import Simulator
from tvlqr_cert.systems import make_cartpole, make_pendulum
from tvlqr_cert.trajopt import plan_traj
from tvlqr_cert.tvlqr import make_tvlqr
from tvlqr_cert.plotting import plot_traj

#  Publish period of simulation logs
LOG_PUB_PER = 0.005

# Numerical intehration accuracy
ACCURACY = 1e-6

class SwitchAt(LeafSystem):
    """
    Outputs input 0 while t < T, input 1 afterward.
    """
    
    def __init__(self, T, size=1):
        super().__init__()
        self.T = T
        self.DeclareVectorInputPort("before", size)
        self.DeclareVectorInputPort("after", size)
        self.DeclareVectorOutputPort("u", size, self._calc)

    def _calc(self, context, output):
        if context.get_time() < self.T:
            k = 0
        else:
            k = 1
        output.SetFromVector(self.get_input_port(k).Eval(context))

class Log:
    """
    Copy of a Drake VectorLog (sample_times(), data()) that stays valid after
    the simulator is reset.
    """

    def __init__(self, log):
        self._t = np.array(log.sample_times(), copy=True)
        self._data = np.array(log.data(), copy=True)

    def sample_times(self):
        return self._t

    def data(self):
        return self._data

@dataclass
class SimResult:
    """
    Output of one simulation

    Attributes
    ----------
    xs, us : Log
        State and input logs
    x0 : array
        Initial state
    x_tf : array
        Exact state at the end of the TVLQR phase (t = tf)
    x_end : array
        Exact state at the end of the simulation (tf + balance_time)
    """

    xs: Log
    us: Log
    x0: np.ndarray
    x_tf: np.ndarray
    x_end: np.ndarray

class ClosedLoopSim:
    """
    Closed-loop plant + TVLQR/LQR diagram, built once and reused for any
    number of initial conditions.
    """

    def __init__(self, make_system, design, log_period=LOG_PUB_PER,
                 accuracy=ACCURACY):
        """
        Parameters
        ----------
        make_system : function
            make_cartpole or make_pendulum
        design : TVLQRDesign
            Output of make_tvlqr
        log_period : float
            Publish period of the logs
        accuracy : float
            Integrator target accuracy
        """

        self.design = design

        builder = DiagramBuilder()
        self.plant = make_system(builder)
        nu = self.plant.get_actuation_input_port().size()

        # Using TVLQR for tracking, LQR to stay upright
        (tvlqr, lqr) = design.make_controllers()
        track = builder.AddSystem(tvlqr)
        balance = builder.AddSystem(lqr)
        switch = builder.AddSystem(SwitchAt(design.tf, nu))
        for c in (track, balance):
            builder.Connect(self.plant.get_state_output_port(), c.get_input_port())
        builder.Connect(track.get_output_port(), switch.get_input_port(0))
        builder.Connect(balance.get_output_port(), switch.get_input_port(1))
        builder.Connect(switch.get_output_port(),
                        self.plant.get_actuation_input_port())

        # Building logs
        self._x_log = LogVectorOutput(self.plant.get_state_output_port(),
                                      builder, publish_period=log_period)
        self._u_log = LogVectorOutput(switch.get_output_port(),
                                      builder, publish_period=log_period)

        diagram = builder.Build()
        self.simulator = Simulator(diagram)
        self.simulator.get_mutable_integrator().set_target_accuracy(accuracy)

    def run(self, x0, balance_time=0.0):
        """
        Simulates from x0 at t0 to tf + balance_time

        Parameters
        ----------
        x0 : array
            Initial state
        balance_time : float
            Time to keep simulating under LQR after tf

        Returns
        -------
        SimResult
        """

        d = self.design
        x0 = np.asarray(x0, dtype=float).ravel()
        ctx = self.simulator.get_mutable_context()
        plant_ctx = self.plant.GetMyMutableContextFromRoot(ctx)

        # Resetting the simulator
        ctx.SetTime(d.t0)
        self.plant.SetPositionsAndVelocities(plant_ctx, x0)
        self._x_log.FindMutableLog(ctx).Clear()
        self._u_log.FindMutableLog(ctx).Clear()
        self.simulator.Initialize()

        # Stopping exactly at tf
        self.simulator.AdvanceTo(d.tf)
        x_tf = self.plant.GetPositionsAndVelocities(plant_ctx).copy()
        if balance_time > 0:
            self.simulator.AdvanceTo(d.tf + balance_time)
        x_end = self.plant.GetPositionsAndVelocities(plant_ctx).copy()

        return SimResult(xs=Log(self._x_log.FindLog(ctx)),
                         us=Log(self._u_log.FindLog(ctx)),
                         x0=x0, x_tf=x_tf, x_end=x_end)


def setup_cartpole(Q,
                   R,
                   x_min=[-1.5, None, None, None],
                   x_max=[1.5, None, None, None],
                   u_min=[-40],
                   u_max=[40],
                   final_cost=1.0,
                   dt_min=0.05,
                   dt_max=0.2,
                   knots=41,
                   T=4.0):
    """
    Plans a cartpole swing-up and designs its TVLQR/LQR controllers.

    Returns
    -------
    TVLQRDesign
    """
    plant = make_cartpole()
    x_target = np.array([0.0, np.pi, 0.0, 0.0])
    x_traj_0 = np.array([0.0, 0.0, 0.0, 0.0])

    (x_traj, u_traj) = plan_traj(plant,
                                 x_traj_0,
                                 x_target,
                                 R,
                                 final_cost,
                                 x_min=x_min,
                                 x_max=x_max,
                                 u_min=u_min,
                                 u_max=u_max,
                                 dt_min=dt_min,
                                 dt_max=dt_max,
                                 knots=knots,
                                 T=T)

    return make_tvlqr(plant, x_traj, u_traj, Q, R)


def setup_pendulum(Q,
                   R,
                   u_min=[-3],
                   u_max=[3],
                   final_cost=1.0,
                   dt_min=0.05,
                   dt_max=0.2,
                   knots=41,
                   T=4.0):
    """
    Plans a pendulum swing-up and designs its TVLQR/LQR controllers.

    Returns
    -------
    TVLQRDesign
    """

    plant = make_pendulum()
    x_target = np.array([np.pi, 0.0])
    x_traj_0 = np.array([0.0, 0.0])

    (x_traj, u_traj) = plan_traj(plant,
                                 x_traj_0,
                                 x_target,
                                 R,
                                 final_cost,
                                 u_min=u_min,
                                 u_max=u_max,
                                 dt_min=dt_min,
                                 dt_max=dt_max,
                                 knots=knots,
                                 T=T)

    return make_tvlqr(plant, x_traj, u_traj, Q, R)


def sim_cartpole(x0,
                 Q,
                 R,
                 x_min=[-1.5, None, None, None],
                 x_max=[1.5, None, None, None],
                 u_min=[-40],
                 u_max=[40],
                 balance_time=0,
                 final_cost=1.0,
                 dt_min=0.05,
                 dt_max=0.07,
                 knots=121,
                 T=4.0,
                 show_plot=True,
                 save_plot=None):
    """
    Plans, designs and simulates a swing-up cartpole with TVLQR, then plots.
    For many simulations, use setup_cartpole + ClosedLoopSim instead.

    Returns
    -------
    (design, sim, out) : (TVLQRDesign, ClosedLoopSim, SimResult)
    """

    design = setup_cartpole(Q, R, x_min=x_min, x_max=x_max, u_min=u_min,
                            u_max=u_max, final_cost=final_cost, dt_min=dt_min,
                            dt_max=dt_max, knots=knots, T=T)
    sim = ClosedLoopSim(make_cartpole, design)
    out = sim.run(x0, balance_time=balance_time)

    y_labels = ["cart x [m]", "pole θ [rad]", "cart x' [m/s]",
                "pole θ' [rad/s]", "force u [N]"]

    plot_traj(design.x_traj,
              out.xs,
              out.us,
              design.tf,
              x_min=x_min,
              x_max=x_max,
              num_x=4,
              num_u=None,
              x_label="time [s]",
              y_labels=y_labels,
              title="Cartpole TVLQR",
              show=show_plot,
              save=save_plot)

    return (design, sim, out)


def sim_pendulum(x0,
                 Q,
                 R,
                 u_min=[-3],
                 u_max=[3],
                 balance_time=0,
                 final_cost=1.0,
                 dt_min=0.05,
                 dt_max=0.2,
                 knots=41,
                 T=4.0,
                 show_plot=True,
                 save_plot=None):
    """
    Plans, designs and simulates a swing-up pendulum with TVLQR, then plots.
    For many simulations, use setup_pendulum + ClosedLoopSim instead.

    Returns
    -------
    (design, sim, out) : (TVLQRDesign, ClosedLoopSim, SimResult)
    """

    design = setup_pendulum(Q, R, u_min=u_min, u_max=u_max,
                            final_cost=final_cost, dt_min=dt_min,
                            dt_max=dt_max, knots=knots, T=T)
    sim = ClosedLoopSim(make_pendulum, design)
    out = sim.run(x0, balance_time=balance_time)

    y_labels = ["θ [rad]", "θ' [rad/s]", "torque u [Nm]"]

    plot_traj(design.x_traj,
              out.xs,
              out.us,
              design.tf,
              num_x=2,
              num_u=None,
              x_label="time [s]",
              y_labels=y_labels,
              title="Pendulum TVLQR",
              show=show_plot,
              save=save_plot)

    return (design, sim, out)
