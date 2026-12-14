"""
control_test.py

Purpose:
    Tests the systems, TVLQR controllers, and trajectory optimization

Run with python experiments/control_test.py

"""

import numpy as np
from tvlqr_cert.sim import sim_cartpole, sim_pendulum


def main():

    Q, R = np.diag([10, 1]), np.array([[1.0]])
    x0 = np.array([1 * np.pi / 2, 0.0])
    sim_pendulum(x0, Q, R)

    # Q, R = np.diag([10, 10, 1, 1]), np.array([[1.0]])
    # x0 = np.array([0.0, 0.0, 0.0, 0.0])
    # sim_cartpole(x0, Q, R)
    
if __name__ == "__main__":
    main()