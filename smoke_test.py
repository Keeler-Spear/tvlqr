"""Smoke test for the TVLQR-certificates toolchain.

Run inside the conda env:   python smoke_test.py
Each check prints PASS/FAIL; MOSEK is reported as SKIP if no license is set.
"""
import os
import sys
import time

import numpy as np

results = []


def check(name):
    def deco(fn):
        t0 = time.perf_counter()
        try:
            msg = fn() or ""
            status = "PASS"
        except _Skip as e:
            status, msg = "SKIP", str(e)
        except Exception as e:  # noqa: BLE001
            status, msg = "FAIL", f"{type(e).__name__}: {e}"
        dt = time.perf_counter() - t0
        results.append(status)
        print(f"[{status}] {name:<46} {dt:6.2f}s  {msg}")
        return fn
    return deco


class _Skip(Exception):
    pass


# ---------------------------------------------------------------- core stack
@check("NumPy / SciPy / Matplotlib / SymPy import")
def _():
    import matplotlib
    import scipy
    import sympy
    matplotlib.use("Agg")
    return f"numpy {np.__version__}, scipy {scipy.__version__}, sympy {sympy.__version__}"


@check("SciPy: pendulum TVLQR (backward Riccati ODE)")
def _():
    from scipy.integrate import solve_ivp
    g, l, m, b = 9.81, 1.0, 1.0, 0.1
    T = 2.0
    # Nominal: hold at the upright for the test (A, B are constant then).
    A = np.array([[0, 1], [g / l, -b / (m * l**2)]])
    B = np.array([[0], [1 / (m * l**2)]])
    Q, R, Qf = np.eye(2), np.array([[0.1]]), 10 * np.eye(2)
    Rinv = np.linalg.inv(R)

    def riccati(t, s):
        S = s.reshape(2, 2)
        dS = -(A.T @ S + S @ A - S @ B @ Rinv @ B.T @ S + Q)
        return dS.ravel()

    sol = solve_ivp(riccati, [T, 0], Qf.ravel(), rtol=1e-8, atol=1e-10)
    S0 = sol.y[:, -1].reshape(2, 2)
    assert np.all(np.linalg.eigvalsh(0.5 * (S0 + S0.T)) > 0), "S(0) not PD"
    return f"S(0) eigs = {np.round(np.linalg.eigvalsh(S0), 3)}"


@check("CVXPY + Clarabel: scenario-style LP")
def _():
    import cvxpy as cp
    rng = np.random.default_rng(0)
    N = 2000
    X = rng.normal(size=(N, 2))
    fail = np.linalg.norm(X, axis=1) > 1.5          # fake "failed rollouts"
    V = np.sum(X**2, axis=1)
    rho = cp.Variable()
    cons = [rho <= V[i] for i in np.where(fail)[0]]  # failures must lie outside
    prob = cp.Problem(cp.Maximize(rho), cons)
    prob.solve(solver=cp.CLARABEL)
    assert prob.status == "optimal", prob.status
    return f"rho* = {rho.value:.3f}, installed solvers: {cp.installed_solvers()}"


# ---------------------------------------------------------------- MOSEK
def _mosek_license():
    lic = os.environ.get("MOSEKLM_LICENSE_FILE") or os.path.expanduser("~/mosek/mosek.lic")
    if not os.path.isfile(lic):
        raise _Skip("no license found (~/mosek/mosek.lic or MOSEKLM_LICENSE_FILE)")
    return lic


@check("CVXPY + MOSEK: small SDP")
def _():
    _mosek_license()
    import cvxpy as cp
    P = cp.Variable((2, 2), PSD=True)
    prob = cp.Problem(cp.Minimize(cp.trace(P)), [P >> np.eye(2)])
    prob.solve(solver=cp.MOSEK)
    assert prob.status == "optimal", prob.status
    return f"trace = {prob.value:.3f}"


# ---------------------------------------------------------------- Drake
@check("Drake import")
def _():
    import pydrake
    return f"pydrake from {os.path.dirname(pydrake.__file__)}"


@check("Drake: pendulum swing-up via DirectCollocation")
def _():
    from pydrake.examples import PendulumPlant
    from pydrake.planning import DirectCollocation
    from pydrake.solvers import Solve
    plant = PendulumPlant()
    ctx = plant.CreateDefaultContext()
    dc = DirectCollocation(plant, ctx, num_time_samples=21,
                           minimum_time_step=0.05, maximum_time_step=0.2,
                           input_port_index=plant.get_input_port(0).get_index())
    prog = dc.prog()
    dc.AddEqualTimeIntervalsConstraints()
    u = dc.input()
    dc.AddConstraintToAllKnotPoints(-3.0 <= u[0])
    dc.AddConstraintToAllKnotPoints(u[0] <= 3.0)
    prog.AddBoundingBoxConstraint([0, 0], [0, 0], dc.initial_state())
    prog.AddBoundingBoxConstraint([np.pi, 0], [np.pi, 0], dc.final_state())
    dc.AddRunningCost(10 * u[0] ** 2)
    res = Solve(prog)
    assert res.is_success(), f"solver {res.get_solver_id().name()} failed"
    return f"solved with {res.get_solver_id().name()}, T = {dc.GetSampleTimes(res)[-1]:.2f}s"


@check("Drake: SOS program (ROA-style multiplier search)")
def _():
    from pydrake.solvers import MathematicalProgram, Solve
    from pydrake.symbolic import Polynomial, Variables
    prog = MathematicalProgram()
    x = prog.NewIndeterminates(2, "x")
    # Van der Pol (reversed) with a fixed quadratic V: find rho s.t. Vdot < 0 on {V <= rho}
    f = [-x[1], x[0] + (x[0] ** 2 - 1) * x[1]]
    P = np.array([[1.5, -0.5], [-0.5, 1.0]])
    V = x.dot(P @ x)
    Vdot = V.Jacobian(x).dot(f)
    rho = 1.0
    lam, _ = prog.NewSosPolynomial(Variables(x), 2)
    prog.AddSosConstraint(Polynomial(-Vdot - 1e-3 * x.dot(x)) - lam * Polynomial(rho - V))
    res = Solve(prog)
    assert res.is_success(), f"{res.get_solver_id().name()}: {res.get_solution_result()}"
    return f"certified rho = {rho} with {res.get_solver_id().name()}"


@check("Drake + MOSEK enabled")
def _():
    from pydrake.solvers import MosekSolver
    lic = _mosek_license()
    if "MOSEKLM_LICENSE_FILE" not in os.environ:
        raise RuntimeError(f"license at {lic} but MOSEKLM_LICENSE_FILE unset; "
                           "Drake only enables MOSEK when the variable is set")
    s = MosekSolver()
    assert s.available() and s.enabled(), "MosekSolver not available/enabled"
    return "MosekSolver available and enabled"


@check("Drake: cart-pole model loads")
def _():
    from pydrake.multibody.parsing import Parser
    from pydrake.multibody.plant import MultibodyPlant
    plant = MultibodyPlant(0.0)
    Parser(plant).AddModelsFromUrl(
        "package://drake/examples/multibody/cart_pole/cart_pole.sdf")
    plant.Finalize()
    return f"{plant.num_positions()} positions, {plant.num_actuators()} actuator(s)"


print()
n_fail = results.count("FAIL")
print(f"{results.count('PASS')} passed, {results.count('SKIP')} skipped, {n_fail} failed")
sys.exit(1 if n_fail else 0)