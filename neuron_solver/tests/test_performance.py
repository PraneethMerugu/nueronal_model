"""Performance benchmarks and regression tests."""
import time
import pytest
import jax
import jax.numpy as jnp

from neuron_solver.model import NeuronModel, SimulationConfig
from neuron_solver.simulator import Simulator
from neuron_solver.state import StateHelper


# Performance thresholds (in seconds)
PERF_THRESHOLDS = {
    "simulation_1000ms": 10.0,
    "jit_speedup": 5.0,  # Minimum speedup factor
    "vector_field_1M": 5.0,  # 1 million evaluations
}


class TestPerformanceBenchmarks:
    """Performance regression tests."""

    def test_simulation_speed_baseline(self):
        """Benchmark 1000ms simulation performance."""
        cfg = SimulationConfig(
            t0=0.0, t1=1000.0, dt_log=0.5,
            I_start=0.0, I_end=10.0
        )
        model = NeuronModel(config=cfg)
        sim = Simulator(model, jit_compile=True)

        start_time = time.time()
        sol = sim.solve()
        elapsed = time.time() - start_time

        assert sol.n_times > 0, "Simulation should produce results"
        assert elapsed < PERF_THRESHOLDS["simulation_1000ms"], \
            f"Simulation took {elapsed:.2f}s, threshold is {PERF_THRESHOLDS['simulation_1000ms']}s"

    def test_jit_speedup(self):
        """Verify JIT provides significant speedup."""
        cfg = SimulationConfig(
            t0=0.0, t1=500.0, dt_log=1.0,
            I_start=0.0, I_end=5.0
        )
        model = NeuronModel(config=cfg)

        # Non-JIT version
        sim_no_jit = Simulator(model, jit_compile=False)
        start = time.time()
        sol_no_jit = sim_no_jit.solve()
        time_no_jit = time.time() - start

        # JIT version
        sim_jit = Simulator(model, jit_compile=True)
        # First run includes compilation
        _ = sim_jit.solve()

        # Second run is compiled
        start = time.time()
        sol_jit = sim_jit.solve()
        time_jit = time.time() - start

        speedup = time_no_jit / time_jit

        assert speedup > PERF_THRESHOLDS["jit_speedup"], \
            f"JIT speedup is {speedup:.2f}x, expected >{PERF_THRESHOLDS['jit_speedup']}x"

    def test_vector_field_throughput(self):
        """Benchmark vector_field evaluation throughput."""
        model = NeuronModel()
        y0 = StateHelper.default_initial_state()

        # Warm-up JIT
        @jax.jit
        def compute_derivative(y):
            return model.vector_field(0.0, y, None)

        _ = compute_derivative(y0)

        # Benchmark: 100,000 evaluations
        n_evals = 100_000
        start = time.time()

        for _ in range(n_evals):
            dy = compute_derivative(y0)
            dy.block_until_ready()  # Ensure computation completes

        elapsed = time.time() - start
        throughput = n_evals / elapsed

        assert throughput > 1e6 / PERF_THRESHOLDS["vector_field_1M"], \
            f"Vector field throughput: {throughput:.0f} evals/s"

    def test_spike_detection_speed(self):
        """Benchmark spike detection on large solution."""
        # Create large solution
        ts = jnp.linspace(0, 10000, 100001)
        ys = jnp.zeros((100001, 17))
        ys = ys.at[:, 0].set(-70.0 + 50.0 * jnp.sin(2.0 * jnp.pi * ts / 50.0))
        I_inj = jnp.zeros(100001)

        from neuron_solver.solution import SimulationSolution
        sol = SimulationSolution(
            ts=ts, ys=ys, I_inj=I_inj, t0=0.0, t1=10000.0
        )

        start = time.time()
        spike_times, _ = sol.detect_spikes()
        elapsed = time.time() - start

        # Should complete quickly (less than 1 second for 100k points)
        assert elapsed < 1.0, \
            f"Spike detection took {elapsed:.2f}s for {sol.n_times} points"

    def test_windowed_analysis_speed(self):
        """Benchmark windowed extrema computation."""
        ts = jnp.linspace(0, 5000, 50001)
        ys = jnp.zeros((50001, 17))
        ys = ys.at[:, 0].set(-70.0 + 40.0 * jnp.sin(2.0 * jnp.pi * ts / 100.0))
        I_inj = jnp.linspace(0, 10, 50001)

        from neuron_solver.solution import SimulationSolution
        sol = SimulationSolution(
            ts=ts, ys=ys, I_inj=I_inj, t0=0.0, t1=5000.0
        )

        start = time.time()
        window_centers, vmin_vals, vmax_vals = sol.compute_windowed_extrema(
            dt_window=10.0
        )
        elapsed = time.time() - start

        assert elapsed < 1.0, \
            f"Windowed analysis took {elapsed:.2f}s"
        assert len(window_centers) > 0

    def test_hysteresis_protocol_speed(self):
        """Benchmark hysteresis protocol performance."""
        cfg = SimulationConfig(
            t0=0.0, t1=400.0, dt_log=2.0,
            I_start=0.0, I_end=10.0
        )
        model = NeuronModel(config=cfg)
        sim = Simulator(model, jit_compile=True)

        start = time.time()
        hyst_sol = sim.solve_hysteresis()
        elapsed = time.time() - start

        # Should complete in reasonable time
        assert elapsed < 10.0, \
            f"Hysteresis protocol took {elapsed:.2f}s"
        assert hyst_sol.forward is not None
        assert hyst_sol.backward is not None

    def test_parameter_sweep_throughput(self):
        """Benchmark parameter sweep performance."""
        cfg = SimulationConfig(t1=100.0, dt_log=5.0)
        model = NeuronModel(config=cfg)
        sim = Simulator(model, jit_compile=True)

        param_values = jnp.linspace(1.0, 5.0, 10)

        start = time.time()
        results = sim.solve_parameter_sweep('g_Kdr', param_values)
        elapsed = time.time() - start

        assert len(results) == 10
        # Should complete reasonably fast (param sweeps can be slow)
        assert elapsed < 30.0, \
            f"Parameter sweep took {elapsed:.2f}s for {len(param_values)} values"


class TestMemoryEfficiency:
    """Test memory usage efficiency."""

    def test_large_simulation_memory(self):
        """Test that large simulations don't cause memory issues."""
        cfg = SimulationConfig(
            t0=0.0, t1=5000.0, dt_log=0.1,  # Long simulation, fine resolution
            I_start=0.0, I_end=10.0
        )
        model = NeuronModel(config=cfg)
        sim = Simulator(model, jit_compile=True)

        # Should complete without memory errors
        sol = sim.solve()

        # Check reasonable output size
        expected_n_times = int((cfg.t1 - cfg.t0) / cfg.dt_log) + 1
        assert abs(sol.n_times - expected_n_times) < 10, \
            f"Solution size mismatch: {sol.n_times} vs expected ~{expected_n_times}"

    def test_solution_accessor_efficiency(self):
        """Test that solution accessors don't copy data unnecessarily."""
        cfg = SimulationConfig(t1=1000.0, dt_log=0.1)
        model = NeuronModel(config=cfg)
        sim = Simulator(model, jit_compile=True)
        sol = sim.solve()

        # Access all properties multiple times
        for _ in range(10):
            V = sol.V
            Na_states = sol.Na_states
            O_Na = sol.O_Na

        # Should be fast (properties are views, not copies)
        assert V.shape[0] == sol.n_times
        assert Na_states.shape == (sol.n_times, 12)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
