"""
systems.py

Purpose:
    Defines defines system dynamics

"""

from pydrake.multibody.plant import AddMultibodyPlantSceneGraph, MultibodyPlant
from pydrake.multibody.parsing import Parser

# 10 kg cart, 1 kg mass on a 0.5 m pole
CARTPOLE_URL = "package://drake/examples/multibody/cart_pole/cart_pole.sdf"

PEND_URL = "package://drake/examples/pendulum/Pendulum.urdf"

def _make_plant(url, builder=None):
    """
    Continuous-time MultibodyPlant loaded from url.

    With no builder, returns a bare plant (for planning and controller design).
    With a builder, adds the plant and a SceneGraph to it (for simulation).
    """
    
    if builder is None:
        plant = MultibodyPlant(time_step=0.0)
    else:
        (plant, _) = AddMultibodyPlantSceneGraph(builder, time_step=0.0)
    Parser(plant).AddModelsFromUrl(url)
    plant.Finalize()
    return plant


def make_cartpole(builder=None):
    """
    Continuous-time cartpole.
    
    State = [x, theta, x', theta'], upright at theta = pi
    """

    return _make_plant(CARTPOLE_URL, builder)


def make_pendulum(builder=None):
    """
    Continuous-time pendulum.
    
    State = [theta, theta'], upright at theta = pi
    """

    return _make_plant(PEND_URL, builder)