"""Fast test configurations and fixtures for different test scenarios."""
import jax.numpy as jnp
from neuron_solver.model import SimulationConfig, NeuronParameters

# Fast configurations for different test scenarios
FAST_RESTING = SimulationConfig(
    t0=0.0,
    t1=50.0,
    dt_log=1.0,
    I_start=0.0,
    I_end=0.0,
)

FAST_SPIKING = SimulationConfig(
    t0=0.0,
    t1=200.0,
    dt_log=0.5,
    I_start=5.0,
    I_end=10.0,
)

FAST_HYSTERESIS = SimulationConfig(
    t0=0.0,
    t1=400.0,
    dt_log=2.0,
    I_start=0.0,
    I_end=8.0,
)

FAST_BISTABLE = SimulationConfig(
    t0=0.0,
    t1=600.0,
    dt_log=2.0,
    I_start=0.0,
    I_end=15.0,
)

# Performance benchmark baseline (for regression detection)
PERF_BASELINE_CONFIG = SimulationConfig(
    t0=0.0,
    t1=1000.0,
    dt_log=0.5,
    I_start=0.0,
    I_end=10.0,
)

# Known physical parameter sets for testing specific behaviors
PARAMS_HIGH_NA = NeuronParameters(g_Na=30.0)
PARAMS_NO_CALCIUM = NeuronParameters(g_Ca=0.0, g_KCa=0.0)
PARAMS_NO_M_CURRENT = NeuronParameters(g_M=0.0)
PARAMS_BISTABLE = NeuronParameters(g_Na=20.0, g_Kdr=1.5)
PARAMS_MONOSTABLE = NeuronParameters(g_Na=15.0, g_Kdr=3.0)


def create_spiking_solution_data(n_spikes=5, noise_level=0.1):
    """Create synthetic voltage trace with known spike count.

    Args:
        n_spikes: Number of spikes to generate
        noise_level: Amount of random noise (0 = clean spikes)

    Returns:
        ts, V arrays with synthetic spiking data
    """
    t_max = 100.0
    n_points = 1000
    ts = jnp.linspace(0, t_max, n_points)

    # Start at resting potential
    V = jnp.ones(n_points) * -70.0

    # Add spikes at regular intervals
    spike_interval = t_max / (n_spikes + 1)
    for i in range(n_spikes):
        spike_time = spike_interval * (i + 1)
        spike_idx = int(spike_time / t_max * n_points)

        # Create spike shape (rise and fall)
        spike_width = 10  # points
        start_idx = max(0, spike_idx - spike_width // 2)
        end_idx = min(n_points, spike_idx + spike_width // 2)

        for j in range(start_idx, end_idx):
            # Gaussian-like spike shape
            dist = abs(j - spike_idx) / (spike_width / 2)
            spike_height = 60.0 * jnp.exp(-dist ** 2)  # Peak at -10 mV
            V = V.at[j].set(-70.0 + spike_height)

    # Add small noise
    if noise_level > 0:
        noise = jnp.random.normal(0, noise_level, n_points)
        V = V + noise

    return ts, V
