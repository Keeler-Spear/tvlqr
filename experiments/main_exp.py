"""
main_exp.py

Purpose:
    Generates the results in the manuscript

Run with python experiments/main_exp.py

"""

import time
import numpy as np
import matplotlib.pyplot as plt
from tvlqr_cert.sim import setup_pendulum, ClosedLoopSim, make_pendulum
from tvlqr_cert.certificates.hj_reach import create_cert as create_hj
from tvlqr_cert.certificates.scenario import create_cert as create_scenario, calc_min_samples
from tvlqr_cert.certificates.sos import create_cert as create_sos
from tvlqr_cert.certificates.goal import calc_rho_f
from tvlqr_cert.metrics import compare_certs

# Hyperparameters
seed = 18460

u_min = [-3]
u_max = [3]

Q = np.diag([10, 1])
R = np.array([[1.0]])

final_cost = 1.0
dt_min = 0.05
dt_max = 0.2
knots = 41
T = 4.0
tol = 0.1
n_grid = 71
beta = 0.01
eps = 0.01

sos_order = 3           # Taylor order of the dynamics
sos_mult_deg = 2        # degree of the multipliers L, sigma

grid_res = 300          # resolution of the grid used to draw sublevel sets
save_path = "results/cert_cmp.png"

def quad_on_grid(design, S, th, thd):
    """
    x_bar' S x_bar on a meshgrid, x_bar wrapped about x_nom(0)
    """

    TH, THD = np.meshgrid(th, thd)
    pts = np.stack([TH.ravel(), THD.ravel()], axis=1)
    xb = pts - design.x_nom(0)
    i = list(design.angle_idx)
    xb[:, i] = (xb[:, i] + np.pi) % (2 * np.pi) - np.pi

    return np.einsum("ij,jk,ik->i", xb, S, xb).reshape(TH.shape)

def ellipse_volume(S, rho):
    """
    Volume of {x_bar : x_bar' S x_bar <= rho} (before angle wrapping)
    """

    return np.pi * rho / np.sqrt(np.linalg.det(S))

def draw_level(ax, th, thd, Vg, rho, **kw):
    """
    Draws the rho level set of Vg if it lies inside the plotted box
    """

    if Vg.min() < rho < Vg.max():
        ax.contour(th, thd, Vg, levels=[rho], **kw)

def main():
    N = calc_min_samples(beta, eps)
    N = np.ceil(N).astype(int)
    print(f"Scenario Approach Num Samples: {N}")
    print("Creating Trajectory")
    design = setup_pendulum(Q, R, u_min=u_min, u_max=u_max,
                            final_cost=final_cost, dt_min=dt_min,
                            dt_max=dt_max, knots=knots, T=T)
    sim = ClosedLoopSim(make_pendulum, design, u_min=u_min, u_max=u_max)
    S0 = design.S(0)
    r_f = calc_rho_f(design, tol)
    print(f"Goal set: x_bar' Q_f x_bar <= rho_f = {r_f:.4g}")

    box = [[-np.pi, np.pi], [-10, 10]]

    # HJ reachability
    print("Creating HJ")
    t_start = time.perf_counter()
    hj = create_hj(sim, box, n_grid, r_f)
    (V_hj, axes, ics, outside_goal, rho_hj, costs) = hj
    t_hj = time.perf_counter() - t_start

    # Scenario approach
    print("Creating senario")
    t_start = time.perf_counter()
    (rho_sc, ics_sc, outside_sc, _) = create_scenario(sim, box, N, r_f,
                                                      seed=seed)
    t_sc = time.perf_counter() - t_start

    # SOS
    print("Creating SOS")
    t_start = time.perf_counter()
    (rho_sos, S_sos, ts, rhos, Ss) = create_sos(sim, r_f, u_min=u_min,
                                                u_max=u_max, order=sos_order,
                                                mult_deg=sos_mult_deg)
    t_sos = time.perf_counter() - t_start

    print()
    print(f"{'Method':<10}{'rho':>10}{'Volume':>10}{'Time [s]':>10}")
    print(f"{'HJ':<10}{rho_hj:>10.4g}{ellipse_volume(S0, rho_hj):>10.3g}"
          f"{t_hj:>10.1f}   ({len(ics)} sims)")
    print(f"{'Scenario':<10}{rho_sc:>10.4g}{ellipse_volume(S0, rho_sc):>10.3g}"
          f"{t_sc:>10.1f}   ({N} sims)")
    print(f"{'SOS':<10}{rho_sos:>10.4g}{ellipse_volume(S_sos, rho_sos):>10.3g}"
          f"{t_sos:>10.1f}   ({len(ts)} knots)")

    m = compare_certs(design, hj, rho_sc, S_sos, rho_sos)
    sen_eps = m["scenario"]["n_fp"] / (n_grid ** 2)
    sos_eps = m["SOS"]["n_fp"] / (n_grid ** 2)
    print()
    print(f"{'Method':<10}{'Coverage':>10}{'FP':>10}{'EPS':>10}")
    print(f"{'Scenario':<10}{m["scenario"]["coverage"]:>10.3g}{m["scenario"]["false_positive"]:>10.3g}"
          f"{sen_eps:>10.3g}")
    print(f"{'SOS':<10}{m["SOS"]["coverage"]:>10.3g}{m["SOS"]["false_positive"]:>10.3g}"
          f"{sos_eps:>10.3g}")


    # Sublevel-set functions on a fine grid
    th = np.linspace(box[0][0], box[0][1], grid_res)
    thd = np.linspace(box[1][0], box[1][1], grid_res)
    V0 = quad_on_grid(design, S0, th, thd)
    V_sos = quad_on_grid(design, S_sos, th, thd)

    fig, ax = plt.subplots(figsize=(8, 6))

    (th_g, thd_g) = axes
    ax.contourf(th_g, thd_g, V_hj.T, levels=[V_hj.min() - 1, 0], colors=["tab:green"], alpha=0.2)
    ax.contour(th_g, thd_g, V_hj.T, levels=[0], colors=["tab:green"], linewidths=2)
    ax.plot([], [], color="tab:green", lw=2, label="HJ BRS")

    # Largest TVLQR sublevel set inside the HJ BRS
    draw_level(ax, th, thd, V0, rho_hj, colors=["tab:orange"], linewidths=2,
               linestyles="--")
    ax.plot([], [], color="tab:orange", lw=2, ls="--", label="HJ Level Set")

    # Scenario certificate
    draw_level(ax, th, thd, V0, rho_sc, colors=["tab:blue"], linewidths=2)
    ax.plot([], [], color="tab:blue", lw=2, label="Scenario")

    # SOS certificate
    draw_level(ax, th, thd, V_sos, rho_sos, colors=["tab:red"], linewidths=2,)
    ax.plot([], [], color="tab:red", lw=2, label="SOS")

    ax.set_xlim(box[0])
    ax.set_ylim(box[1])
    ax.set_xlabel(r"$\theta$ [rad]")
    ax.set_ylabel(r"$\dot\theta$ [rad/s]")
    ax.legend(loc="upper right", fontsize=8, framealpha=0.9)
    fig.tight_layout()
    fig.savefig(save_path, dpi=200)
    print(f"Saved figure to {save_path}")
    plt.show()


if __name__ == "__main__":
    main()