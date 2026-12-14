"""
goal.py

Purpose:
    Defines a goal set

"""

import numpy as np

def calc_rho_f(design, tol):
    """
    Largest rho_f whose goal ellipse fits inside the ball ||x_bar|| <= tol

    Parameters
    ----------
    design : TVLQRDesign
        Output of make_tvlqr
    tol : float
        Radius of the ball
    """

    return np.linalg.eigvalsh(design.P).min() * tol ** 2

def goal_value(design, x_end, rho_f):
    """
    l_f(x_bar(tf)) - rho_f. <= 0 means x_end is in the goal set

    Parameters
    ----------
    design : TVLQRDesign
        Output of make_tvlqr
    x_end : array
        State at tf
    rho_f : float
        Goal level set
    """

    return design.V_lqr(x_end) - rho_f