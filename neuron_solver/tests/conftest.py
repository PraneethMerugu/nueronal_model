"""Pytest configuration and fixtures."""
import pytest
import jax
import jax.numpy as jnp

from neuron_solver.model import NeuronModel, NeuronParameters, SimulationConfig
from neuron_solver.simulator import Simulator
from neuron_solver.state import StateHelper
from neuron_solver.tests.fixtures import (
    FAST_RESTING, FAST_SPIKING, FAST_HYSTERESIS, FAST_BISTABLE,
    PARAMS_HIGH_NA, PARAMS_NO_CALCIUM, PARAMS_NO_M_CURRENT,
    PARAMS_BISTABLE, PARAMS_MONOSTABLE
)


@pytest.fixture
def default_model():
    """Create a default NeuronModel for testing."""
    return NeuronModel()


@pytest.fixture
def fast_config():
    """Create a fast simulation config for testing (short time)."""
    return SimulationConfig(
        t0=0.0,
        t1=100.0,
        dt_log=1.0,
        I_start=0.0,
        I_end=5.0,
    )


@pytest.fixture
def fast_model(fast_config):
    """Create a model with fast config."""
    return NeuronModel(config=fast_config)


@pytest.fixture
def default_simulator(default_model):
    """Create a default Simulator."""
    return Simulator(default_model, jit_compile=False)


@pytest.fixture
def fast_simulator(fast_model):
    """Create a fast Simulator for quick tests."""
    return Simulator(fast_model, jit_compile=False)


@pytest.fixture
def initial_state():
    """Create default initial state."""
    return StateHelper.default_initial_state(I_start=0.0)


# Scenario-specific fixtures
@pytest.fixture
def resting_model():
    """Create a model configured for resting state testing."""
    return NeuronModel(config=FAST_RESTING)


@pytest.fixture
def spiking_model():
    """Create a model configured for spiking testing."""
    return NeuronModel(config=FAST_SPIKING)


@pytest.fixture
def hysteresis_model():
    """Create a model configured for hysteresis testing."""
    return NeuronModel(config=FAST_HYSTERESIS)


@pytest.fixture
def bistable_model():
    """Create a model configured for bistability testing."""
    return NeuronModel(params=PARAMS_BISTABLE, config=FAST_BISTABLE)


@pytest.fixture
def monostable_model():
    """Create a model configured for monostable testing."""
    return NeuronModel(params=PARAMS_MONOSTABLE, config=FAST_BISTABLE)


@pytest.fixture
def resting_simulator(resting_model):
    """Create a simulator for resting state tests."""
    return Simulator(resting_model, jit_compile=False)


@pytest.fixture
def spiking_simulator(spiking_model):
    """Create a simulator for spiking tests."""
    return Simulator(spiking_model, jit_compile=False)


@pytest.fixture
def hysteresis_simulator(hysteresis_model):
    """Create a simulator for hysteresis tests."""
    return Simulator(hysteresis_model, jit_compile=False)


@pytest.fixture
def bistable_simulator(bistable_model):
    """Create a simulator for bistability tests."""
    return Simulator(bistable_model, jit_compile=False)


@pytest.fixture
def monostable_simulator(monostable_model):
    """Create a simulator for monostable tests."""
    return Simulator(monostable_model, jit_compile=False)


# Parameter variant fixtures
@pytest.fixture
def high_na_model():
    """Create a model with high sodium conductance."""
    return NeuronModel(params=PARAMS_HIGH_NA)


@pytest.fixture
def no_calcium_model():
    """Create a model with calcium currents disabled."""
    return NeuronModel(params=PARAMS_NO_CALCIUM)


@pytest.fixture
def no_m_current_model():
    """Create a model with M-current disabled."""
    return NeuronModel(params=PARAMS_NO_M_CURRENT)
