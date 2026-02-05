"""Basic simulation example."""
import jax.numpy as jnp
from neuron_solver import NeuronModel, Simulator, SimulationConfig


def main():
    """Run a basic simulation."""
    print("Neuronal Model Solver - Basic Simulation Example")
    print("=" * 50)
    
    # Create model with default parameters
    model = NeuronModel()
    
    # Configure simulation
    config = SimulationConfig(
        t0=0.0,
        t1=500.0,  # 500 ms simulation
        dt_log=0.5,  # Log every 0.5 ms
        I_start=0.0,
        I_end=8.0,  # Ramp from 0 to 8 uA/cm^2
    )
    model = NeuronModel(config=config)
    
    # Create simulator with JIT compilation
    print("Creating simulator...")
    sim = Simulator(model, jit_compile=True)
    
    # Run simulation
    print("Running simulation...")
    solution = sim.solve()
    
    # Print results
    print(f"\nSimulation complete!")
    print(f"Time points: {solution.n_times}")
    print(f"Time range: [{solution.t0:.1f}, {solution.t1:.1f}] ms")
    print(f"Initial V: {solution.V[0]:.2f} mV")
    print(f"Final V: {solution.V[-1]:.2f} mV")
    print(f"Voltage range: [{jnp.min(solution.V):.2f}, {jnp.max(solution.V):.2f}] mV")
    
    # Detect spikes
    spike_times, spike_voltages = solution.detect_spikes()
    print(f"\nSpike detection:")
    print(f"Detected {len(spike_times)} spikes")
    if len(spike_times) > 0:
        print(f"First spike at t={spike_times[0]:.2f} ms")
        print(f"Last spike at t={spike_times[-1]:.2f} ms")
        print(f"Average spike height: {jnp.mean(spike_voltages):.2f} mV")
    
    # Check Na conservation
    from neuron_solver.state import StateHelper
    final_state = solution.get_final_state()
    conservation = StateHelper.check_conservation(final_state)
    print(f"\nSodium channel conservation: {conservation:.10f}")
    
    return solution


if __name__ == "__main__":
    solution = main()
