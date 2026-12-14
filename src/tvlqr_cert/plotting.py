"""
plotting.py

Purpose:
    Plots trajectories and metrics

"""

import numpy as np
import matplotlib.pyplot as plt

def plot_traj(x_traj,
              xs,
              us,
              T,
              x_min=None,
              x_max=None,
              num_x=None,
              num_u=None,
              x_label=None,
              y_labels=None,
              title=None,
              save=None,
              show=True):
    
    tp = np.linspace(0, T, 300)
    xp = np.hstack([x_traj.value(t) for t in tp])

    num_states = len(xs.data())
    num_inputs = len(us.data())

    if num_x is not None:
        num_states = min(num_states, num_x)
    if num_u is not None:
        num_inputs = min(num_inputs, num_u)

    fig, ax = plt.subplots(num_states + num_inputs, 1, figsize=(8, 7), sharex=True)
    j = 0

    for i in range(num_states):
        ax[i].plot(tp, xp[i], "--", label="Planned")
        ax[i].plot(xs.sample_times(), xs.data()[i], label="Actual")
        if x_min is not None and x_min[i] is not None:
            ax[i].axhline(x_min[i], color="gray", lw=0.6, ls="--")
            ax[i].axhline(x_max[i], color="gray", lw=0.6, ls="--")
        if y_labels is not None and y_labels[i] is not None:
            ax[i].set_ylabel(y_labels[i])

        j += 1

    for k in range(num_inputs):
        i = j + k 
        ax[i].plot(us.sample_times(), us.data()[k], color="C1")
        if y_labels is not None and y_labels[i] is not None:
            ax[i].set_ylabel(y_labels[i])

    ax[0].legend(loc="upper right", fontsize=8)
    if x_label is not None:
        ax[num_states + num_inputs - 1].set_xlabel(x_label)
    for a in ax:
        a.axvline(T, color="gray", ls=":", lw=1)
    # if title is not None:
    #     fig.suptitle(title)
    fig.tight_layout()
    if save is not None:
        fig.savefig(save, dpi=150)
    if show:
        plt.show()