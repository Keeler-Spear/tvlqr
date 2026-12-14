"""
sos.py

Purpose:
    Creates a certification for a TVLQR with SOS

"""

import numpy as np
import pydrake.symbolic as sym
from pydrake.solvers import MathematicalProgram, ClarabelSolver
from tvlqr_cert.certificates.goal import goal_value

# Margin for strict inequalities
EPS = 1e-6

# Smallest eigenvalue allowed
V_EIG_MIN = 1e-4

def _solver():
    return ClarabelSolver()

def taylor_error_dynamics(design, t, u_min=None, u_max=None, order=3,
                          xb=None):
    """
    Creates an order 3 taylor series of the closed loop error dynamics at
    time t

    Parameters
    ----------
    design : TVLQRDesign
        Output of make_tvlqr
    t : float
        Time to expand at
    u_min, u_max : array or None
        Actuator limits. None = no saturation.
    order : int
        Order of the Taylor series
    xb : array of symbolic Variables or None
        Error coordinates to use; new ones are made if None

    Returns
    -------
    xb : array of symbolic Variables
        Error coordinates x_bar
    F : dict
        F[j] is a list of Polynomials (one per state) giving d/dt x_bar in
        region j; j = "0" (unsaturated), "+" (u >= u_max), "-" (u <= u_min)
    u : Polynomial
        Unsaturated feedback u0(t) - K(t) x_bar (scalar input only)
    """

    plant = design.plant.ToSymbolic()
    n = design.x_goal.size
    nu = design.u_goal.size
    if nu != 1:
        raise NotImplementedError("Saturation regions assume a single input")

    # Symbolic f(x, u) from the plant
    x = sym.MakeVectorVariable(n, "x")
    uv = sym.MakeVectorVariable(nu, "u")
    ctx = plant.CreateDefaultContext()
    ctx.SetContinuousState(x)
    plant.get_actuation_input_port().FixValue(ctx, uv)
    f = plant.EvalTimeDerivatives(ctx).CopyToVector()

    # Nominal point and gain at t
    x0 = design.x_nom(t)
    u0 = design.res.u0.value(t).ravel()
    K = design.K(t)
    if xb is None:
        xb = sym.MakeVectorVariable(n, "xb")
    xb_vars = sym.Variables(xb)
    zero = {v: 0.0 for v in xb}

    # Nominal derivative f(x0, u0)
    env0 = {x[i]: x0[i] for i in range(n)}
    env0.update({uv[i]: u0[i] for i in range(nu)})
    f0 = np.array([fi.Evaluate(env0) for fi in f])

    u_fb = u0[0] - (K @ xb)[0]
    inputs = {"0": u_fb}
    if u_min is not None:
        inputs["+"] = sym.Expression(float(u_max[0]))
        inputs["-"] = sym.Expression(float(u_min[0]))

    F = {}
    for (j, uj) in inputs.items():
        sub = {x[i]: x0[i] + xb[i] for i in range(n)}
        sub[uv[0]] = uj
        F[j] = []
        for i in range(n):
            e = f[i].Substitute(sub) - f0[i]
            e = sym.TaylorExpand(e, zero, order)
            F[j].append(sym.Polynomial(e, xb_vars))

    return (xb, F, sym.Polynomial(u_fb, xb_vars))

class _Knot:
    """
    Data at one knot: time, step to the next knot, dynamics, feedback
    """

    def __init__(self, design, t, h, u_min, u_max, order, xb):
        self.t = t
        self.h = h
        (self.xb, self.F, self.u) = taylor_error_dynamics(design, t, u_min,
                                                          u_max, order, xb)

def _quad(xb, S):
    """
    Polynomial x_bar' S x_bar (S may hold decision variables)
    """

    return sym.Polynomial(xb @ S @ xb, sym.Variables(xb))

def _const(c, xb_vars):
    """
    Constant Polynomial in x_bar from a float or a decision variable
    """

    if isinstance(c, sym.Variable):
        c = sym.Expression(c)
    elif not isinstance(c, sym.Expression):
        c = sym.Expression(float(c))
    return sym.Polynomial(c, xb_vars)

def _add_knot(prog, kn, xb, V_k, V_k1, rho_k, rho_k1, u_min, u_max,
              mult_deg, L=None):
    """
    Adds the SOS conditions of one knot to prog
    """

    xb_vars = sym.Variables(xb)
    one = sym.Polynomial(1.0)
    rho_k_p = _const(rho_k, xb_vars)
    rhodot = (_const(rho_k1, xb_vars) - rho_k_p) * (1.0 / kn.h)
    Vdot_t = (V_k1 - V_k) * (1.0 / kn.h)
    grad = [V_k.Differentiate(v) for v in xb]
    margin = sym.Polynomial(EPS * (xb @ xb), xb_vars)

    if L is None:
        L = {j: prog.NewFreePolynomial(xb_vars, mult_deg) for j in kn.F}

    for (j, Fj) in kn.F.items():
        Vdot = Vdot_t
        for i in range(len(xb)):
            Vdot = Vdot + grad[i] * Fj[i]
        s = -Vdot + rhodot + L[j] * (V_k - rho_k_p)

        # Region constraints for the S-procedure
        if j == "0" and u_min is not None:
            (sig_lo, _) = prog.NewSosPolynomial(xb_vars, mult_deg)
            (sig_hi, _) = prog.NewSosPolynomial(xb_vars, mult_deg)
            s = s - sig_lo * (kn.u - float(u_min[0]) * one) \
                  - sig_hi * (float(u_max[0]) * one - kn.u)
        elif j == "+":
            (sig, _) = prog.NewSosPolynomial(xb_vars, mult_deg)
            s = s - sig * (kn.u - float(u_max[0]) * one)
        elif j == "-":
            (sig, _) = prog.NewSosPolynomial(xb_vars, mult_deg)
            s = s - sig * (float(u_min[0]) * one - kn.u)

        prog.AddSosConstraint(s - margin)

    return L

def _knot_feasible(kn, S_k, S_k1, rho_k, rho_k1, u_min, u_max, mult_deg):
    """
    True if multipliers exist for one knot with V and rho fixed
    """

    prog = MathematicalProgram()
    xb = kn.xb
    prog.AddIndeterminates(xb)
    _add_knot(prog, kn, xb, _quad(xb, S_k), _quad(xb, S_k1), rho_k, rho_k1,
              u_min, u_max, mult_deg)
    result = _solver().Solve(prog)

    return result.is_success()

def _find_multipliers(kn, S_k, S_k1, rho_k, rho_k1, u_min, u_max, mult_deg):
    """
    Step 1: multipliers L for one knot with V and rho fixed (None if none)
    """

    prog = MathematicalProgram()
    xb = kn.xb
    prog.AddIndeterminates(xb)
    L = _add_knot(prog, kn, xb, _quad(xb, S_k), _quad(xb, S_k1), rho_k,
                  rho_k1, u_min, u_max, mult_deg)
    result = _solver().Solve(prog)
    if not result.is_success():
        return None
    
    return {j: result.GetSolution(L[j]) for j in L}

def _backward_rho(knots, Ss, rho_f, u_min, u_max, mult_deg, n_bisect):
    """
    Largest rho_k knot by knot, from tf backward, with V_k = x_bar' S_k x_bar
    """

    M = len(Ss)
    rhos = np.zeros(M)
    rhos[-1] = rho_f
    for k in range(M - 2, -1, -1):
        kn = knots[k]
        lo = np.log(rhos[k + 1] * 1e-4)
        hi = np.log(rhos[k + 1] * 1e2)
        if not _knot_feasible(kn, Ss[k], Ss[k + 1], np.exp(lo), rhos[k + 1],
                              u_min, u_max, mult_deg):
            raise RuntimeError(f"No feasible rho at knot {k} (t = {kn.t:.3f})")
        for _ in range(n_bisect):
            mid = 0.5 * (lo + hi)
            if _knot_feasible(kn, Ss[k], Ss[k + 1], np.exp(mid), rhos[k + 1],
                              u_min, u_max, mult_deg):
                lo = mid
            else:
                hi = mid
        rhos[k] = np.exp(lo)

    return rhos

def _optimize_V_rho(knots, Ls, Ss, rhos, u_min, u_max, mult_deg):
    """
    Step 2: with L fixed, maximize sum_k rho_k over V_k, rho_k, sigma
    """

    M = len(Ss)
    xb = knots[0].xb
    n = xb.size
    ones = np.ones(n)
    prog = MathematicalProgram()
    prog.AddIndeterminates(xb)

    S_var = []
    rho_var = []
    for k in range(M - 1):
        S = prog.NewSymmetricContinuousVariables(n, f"S{k}")
        prog.AddPositiveSemidefiniteConstraint(S - V_EIG_MIN * np.eye(n))
        prog.AddLinearEqualityConstraint(ones @ S @ ones == ones @ Ss[k] @ ones)
        S_var.append(S)
        r = prog.NewContinuousVariables(1, f"rho{k}")[0]
        prog.AddBoundingBoxConstraint(0, np.inf, r)
        rho_var.append(r)
    S_var.append(Ss[-1])
    rho_var.append(rhos[-1])

    for k in range(M - 1):
        _add_knot(prog, knots[k], xb, _quad(xb, S_var[k]),
                  _quad(xb, S_var[k + 1]), rho_var[k], rho_var[k + 1],
                  u_min, u_max, mult_deg, L=Ls[k])

    prog.AddLinearCost(-sum(rho_var[:-1]))
    result = _solver().Solve(prog)
    if not result.is_success():
        return None
    S_new = [result.GetSolution(S) for S in S_var[:-1]] + [Ss[-1]]
    rho_new = np.append(result.GetSolution(rho_var[:-1]), rhos[-1])

    return (S_new, rho_new)

def create_cert(sim, rho_f, u_min=None, u_max=None, order=3,
                mult_deg=2, knot_stride=1, max_iters=20,
                iter_tol=1e-3, n_bisect=12):
    """
    Creates a certificate of an ellipsoidal region using SOS programming

    Parameters
    ----------
    sim : ClosedLoopSim
        Simulator of system with a closed loop controller
    rho_f : float
        Goal level set, V(tf, x_bar) = x_bar' Q_f x_bar <= rho_f
    u_min, u_max : array or None
        Actuator limits used in closed loop. None means no saturation.
    order : int
        Order of the Taylor series of the dynamics
    mult_deg : int
        Degree of the multipliers L and sigma
    knot_stride : int
        Use every knot_stride-th knot of the nominal trajectory
    max_iters : int
        Maximum major iterations of the alternation
    iter_tol : float
        Stop when sum rho_k improves by less than this relative amount
    n_bisect : int
        Bisection steps per knot in the initial pass
    """

    d = sim.design
    Q_f = d.P

    # Knots of the nominal trajectory, always keeping tf
    ts = np.asarray(d.x_traj.get_segment_times())
    idx = list(range(0, len(ts) - 1, knot_stride)) + [len(ts) - 1]
    ts = ts[idx]
    M = len(ts)
    Ss = [d.S(t) for t in ts[:-1]] + [Q_f]

    xb = sym.MakeVectorVariable(d.x_goal.size, "xb")
    knots = [_Knot(d, ts[k], ts[k + 1] - ts[k], u_min, u_max, order, xb)
             for k in range(M - 1)]

    # Initial pass: V fixed to the TVLQR cost-to-go
    rhos = _backward_rho(knots, Ss, rho_f, u_min, u_max, mult_deg, n_bisect)

    # Bilinear alternation
    obj = rhos[:-1].sum()
    for it in range(max_iters):
        Ls = []
        for k in range(M - 1):
            L = _find_multipliers(knots[k], Ss[k], Ss[k + 1], rhos[k],
                                    rhos[k + 1], u_min, u_max, mult_deg)
            if L is None:
                break
            Ls.append(L)
        if len(Ls) < M - 1:
            break
        out = _optimize_V_rho(knots, Ls, Ss, rhos, u_min, u_max, mult_deg)
        if out is None:
            break
        (Ss, rhos) = out
        new_obj = rhos[:-1].sum()
        if new_obj - obj < iter_tol * abs(obj):
            obj = new_obj
            break
        obj = new_obj

    return (rhos[0], Ss[0], ts, rhos, Ss)

def V_sos(design, S0, x):
    """
    Certificate function at t0, x_bar(t0, x)' S0 x_bar(t0, x)
    """

    xb = design.x_bar(design.t0, x)
    return float(xb @ S0 @ xb)