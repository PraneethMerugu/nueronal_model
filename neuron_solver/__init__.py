"""Neuronal Excitability Model Solver.

A JAX/Diffrax-based solver for the 17-dimensional neuronal excitability model
with 12-state sodium channel Markov dynamics using IMEX (Implicit-Explicit) 
KenCarp5 integration for optimal performance and stability.

Key Components:
    NeuronModel: Core model with vector field implementation
    NeuronParameters: Model parameters as Equinox pytree
    SimulationConfig: Simulation settings
    Simulator: High-level IMEX interface with JIT compilation
    SimulationSolution: Structured solution output

Example:
    >>> from neuron_solver import NeuronModel, Simulator
    >>> model = NeuronModel()
    >>> sim = Simulator(model)
    >>> sol = sim.solve()
    >>> print(f"Final voltage: {sol.V[-1]:.2f} mV")
    >>> spikes = sol.detect_spikes()
    >>> print(f"Detected {len(spikes[0])} spikes")
"""

__version__ = "0.1.0"

from .state import StateHelper
from .model import NeuronParameters, SimulationConfig, NeuronModel
from .solution import SimulationSolution, HysteresisSolution
from .simulator import Simulator

__all__ = [
    # State management
    "StateHelper",
    
    # Model components
    "NeuronParameters",
    "SimulationConfig",
    "NeuronModel",
    
    # Solutions
    "SimulationSolution",
    "HysteresisSolution",
    
    # Interface
    "Simulator",
]
