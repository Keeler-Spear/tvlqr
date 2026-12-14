"""
metrics.py

Purpose:
    Scores certificates against the true backward reachable set (BRS)
    computed by HJ reachability
"""

import numpy as np
from tvlqr_cert.tvlqr import wrap_to_pi


def region_metrics(in_cert, reached):
    """
    Coverage, false-positive and false-negative fractions of a certificate

    Parameters
    ----------
    in_cert : (N,) bool array
        True where the grid point is inside the certificate
    reached : (N,) bool array
        True where the grid point is inside the BRS (reaches the goal)

    Returns
    -------
    dict
        coverage, false_positive, false_negative : float
            nan when the region in the denominator holds no grid points
        n_points, n_cert, n_brs, n_tp, n_fp, n_fn : int
            Grid point counts
    """

    in_cert = np.asarray(in_cert, dtype=bool).ravel()
    reached = np.asarray(reached, dtype=bool).ravel()

    n_cert = int(in_cert.sum())
    n_brs = int(reached.sum())
    n_tp = int(np.sum(in_cert & reached))
    n_fp = int(np.sum(in_cert & ~reached))
    n_fn = int(np.sum(~in_cert & reached))

    return {
        "coverage": n_tp / n_brs if n_brs > 0 else np.nan,
        "false_positive": n_fp / n_cert if n_cert > 0 else np.nan,
        "n_points": int(in_cert.size),
        "n_cert": n_cert,
        "n_brs": n_brs,
        "n_tp": n_tp,
        "n_fp": n_fp,
    }


def quad_values(design, S, ics):
    """
    x_bar(t0, x)' S x_bar(t0, x) at each initial condition, with angles
    wrapped about x_nom(t0) as in TVLQRDesign.x_bar
    """

    xb = np.atleast_2d(np.asarray(ics, dtype=float)) - design.x_nom(design.t0)
    i = list(design.angle_idx)
    xb[:, i] = wrap_to_pi(xb[:, i])
    return np.einsum("ij,jk,ik->i", xb, np.asarray(S, dtype=float), xb)


def compare_certs(design, hj, rho_sc, S_sos, rho_sos):
    """
    Metrics of the HJ ellipse, scenario and SOS certificates on the HJ grid

    Parameters
    ----------
    design : TVLQRDesign
        Output of make_tvlqr
    hj : tuple
        Output of hj_reach.create_cert,
        (V_hj, axes, ics, outside_goal, rho_hj, costs)
    rho_sc : float
        Scenario level, certificate {x : V_0(x) < rho_sc}
    S_sos, rho_sos : array, float
        SOS certificate {x : x_bar(t0, x)' S_sos x_bar(t0, x) <= rho_sos}

    Returns
    -------
    dict
        {"HJ": ..., "scenario": ..., "SOS": ...}, each from region_metrics.
        "HJ" is the largest V_0 sublevel set inside the BRS, so its
        false-positive fraction is 0 by construction.
    """

    (_, _, ics, outside_goal, rho_hj, costs) = hj
    reached = np.asarray(outside_goal) == 0
    costs = np.asarray(costs, dtype=float)

    return {
        "HJ": region_metrics(costs < rho_hj, reached),
        "scenario": region_metrics(costs < rho_sc, reached),
        "SOS": region_metrics(quad_values(design, S_sos, ics) <= rho_sos,
                              reached),
    }