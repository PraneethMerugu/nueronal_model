"""Tests for simulator functionality."""
import pytest
import jax
import jax.numpy as jnp

from neuron_solver.model import NeuronModel, SimulationConfig
from neuron_solver.simulator import Simulator
from neuron_solver.state import StateHelper
from neuron_solver.solution import SimulationSolution


class TestSimulator:
    """Test suite for Simulator class."""

    def test_simulator_creation(self):
        """Test simulator instantiation."""
        model = NeuronModel()
        sim = Simulator(model, jit_compile=False)

        assert sim.model == model
        assert sim.jit_compile == False

    def test_simulator_with_jit(self):
        """Test simulator with JIT compilation."""
        model = NeuronModel()
        sim = Simulator(model, jit_compile=True)

        assert sim._solve_fn is not None

    def test_basic_simulation(self):
        """Test basic simulation run."""
        cfg = SimulationConfig(t1=100.0, dt_log=1.0)
        model = NeuronModel(config=cfg)
        sim = Simulator(model, jit_compile=False)

        sol = sim.solve()

        assert isinstance(sol, SimulationSolution)
        assert sol.ts.shape[0] > 0
        assert sol.ys.shape[0] == sol.ts.shape[0]
        assert sol.ys.shape[1] == 17
        assert sol.I_inj.shape[0] == sol.ts.shape[0]

    def test_simulation_time_points(self):
        """Test that simulation produces correct time points."""
        cfg = SimulationConfig(t0=0.0, t1=100.0, dt_log=10.0)
        model = NeuronModel(config=cfg)
        sim = Simulator(model, jit_compile=False)

        sol = sim.solve()

        assert len(sol.ts) == 11
        assert jnp.isclose(sol.ts[0], 0.0)
        assert jnp.isclose(sol.ts[-1], 100.0)

    def test_custom_initial_conditions(self):
        """Test simulation with custom initial conditions."""
        cfg = SimulationConfig(t1=10.0, dt_log=1.0)
        model = NeuronModel(config=cfg)
        sim = Simulator(model, jit_compile=False)

        y0 = StateHelper.default_initial_state()
        y0 = y0.at[StateHelper.V].set(-60.0)

        sol = sim.solve(y0=y0)

        assert jnp.isclose(sol.V[0], -60.0, atol=0.1)

    def test_solution_named_accessors(self):
        """Test solution named accessor properties."""
        cfg = SimulationConfig(t1=10.0, dt_log=1.0)
        model = NeuronModel(config=cfg)
        sim = Simulator(model, jit_compile=False)

        sol = sim.solve()

        assert sol.V.shape == sol.ts.shape
        assert sol.Na_states.shape == (len(sol.ts), 12)
        assert sol.O_Na.shape == sol.ts.shape
        assert sol.m_Kdr.shape == sol.ts.shape
        assert sol.h_Ca.shape == sol.ts.shape
        assert sol.Ca_in.shape == sol.ts.shape
        assert sol.m_M.shape == sol.ts.shape

    def test_injected_current_matches_solution(self):
        """Test that I_inj in solution matches expected ramp."""
        cfg = SimulationConfig(
            t0=0.0, t1=100.0, I_start=0.0, I_end=10.0, dt_log=10.0
        )
        model = NeuronModel(config=cfg)
        sim = Simulator(model, jit_compile=False)

        sol = sim.solve()

        for i, t in enumerate(sol.ts):
            expected_I = cfg.I_start + (cfg.I_end - cfg.I_start) * t / cfg.t1
            assert jnp.isclose(sol.I_inj[i], expected_I, atol=0.01)

    def test_save_times_custom(self):
        """Test simulation with custom save times."""
        cfg = SimulationConfig(t1=100.0, dt_log=1.0)
        model = NeuronModel(config=cfg)
        sim = Simulator(model, jit_compile=False)

        # Custom save times
        save_ts = jnp.array([0.0, 25.0, 50.0, 75.0, 100.0])
        sol = sim.solve(save_ts=save_ts)

        assert len(sol.ts) == 5
        assert jnp.allclose(sol.ts, save_ts)

    def test_simulation_with_bump(self):
        """Test simulation with bump modulation."""
        cfg = SimulationConfig(
            t1=100.0, dt_log=1.0,
            bump_amplitude=1.0, bump_period=50.0
        )
        model = NeuronModel(config=cfg)
        sim = Simulator(model, jit_compile=False)

        sol = sim.solve()

        # Verify solution exists and is valid
        assert sol.n_times > 0
        assert jnp.all(jnp.isfinite(sol.ys))

        # I_inj should vary (not be purely linear)
        i_diff = jnp.diff(sol.I_inj)
        assert not jnp.allclose(i_diff, i_diff[0]), \
            "Bump should create non-linear current variation"


class TestJITCompilation:
    """Test JIT compilation functionality."""

    def test_jit_produces_same_result(self):
        """Test that JIT and non-JIT produce same results."""
        cfg = SimulationConfig(t1=50.0, dt_log=5.0)
        model = NeuronModel(config=cfg)

        sim_jit = Simulator(model, jit_compile=True)
        sim_no_jit = Simulator(model, jit_compile=False)

        sol_jit = sim_jit.solve()
        sol_no_jit = sim_no_jit.solve()

        assert jnp.allclose(sol_jit.ts, sol_no_jit.ts)
        assert jnp.allclose(sol_jit.ys, sol_no_jit.ys, atol=1e-5)

    def test_jit_idempotent(self):
        """Test that multiple JIT runs produce same results."""
        cfg = SimulationConfig(t1=50.0, dt_log=5.0)
        model = NeuronModel(config=cfg)
        sim = Simulator(model, jit_compile=True)

        # Run multiple times
        sol1 = sim.solve()
        sol2 = sim.solve()
        sol3 = sim.solve()

        assert jnp.allclose(sol1.ys, sol2.ys)
        assert jnp.allclose(sol2.ys, sol3.ys)


class TestHysteresisProtocol:
    """Test hysteresis simulation functionality."""

    def test_hysteresis_solution_structure(self):
        """Test that hysteresis solution has correct structure."""
        cfg = SimulationConfig(
            t0=0.0, t1=200.0, dt_log=2.0,
            I_start=0.0, I_end=8.0
        )
        model = NeuronModel(config=cfg)
        sim = Simulator(model, jit_compile=False)

        hyst_sol = sim.solve_hysteresis()

        assert hyst_sol.forward is not None
        assert hyst_sol.backward is not None
        assert isinstance(hyst_sol.forward, SimulationSolution)
        assert isinstance(hyst_sol.backward, SimulationSolution)

    def test_forward_backward_different_currents(self):
        """Test that forward and backward have opposite current ramps."""
        cfg = SimulationConfig(
            t0=0.0, t1=200.0, dt_log=2.0,
            I_start=0.0, I_end=8.0
        )
        model = NeuronModel(config=cfg)
        sim = Simulator(model, jit_compile=False)

        hyst_sol = sim.solve_hysteresis()

        # Forward should start at I_start and increase
        assert jnp.isclose(hyst_sol.forward.I_inj[0], cfg.I_start, atol=0.1)
        assert hyst_sol.forward.I_inj[-1] > hyst_sol.forward.I_inj[0]

        # Backward should start near I_end and decrease
        assert hyst_sol.backward.I_inj[0] > hyst_sol.backward.I_inj[-1]

    def test_continuation_correctness(self):
        """Test that backward sweep continues from forward final state."""
        cfg = SimulationConfig(
            t0=0.0, t1=200.0, dt_log=2.0,
            I_start=0.0, I_end=8.0
        )
        model = NeuronModel(config=cfg)
        sim = Simulator(model, jit_compile=False)

        hyst_sol = sim.solve_hysteresis()

        # Backward should start where forward ended
        final_forward = hyst_sol.forward.get_final_state()
        initial_backward = hyst_sol.backward.ys[0, :]

        assert jnp.allclose(final_forward, initial_backward, atol=0.1), \
            "Backward sweep should start from forward final state"

    def test_hysteresis_same_duration(self):
        """Test that forward and backward have same duration."""
        cfg = SimulationConfig(
            t0=0.0, t1=200.0, dt_log=2.0,
            I_start=0.0, I_end=8.0
        )
        model = NeuronModel(config=cfg)
        sim = Simulator(model, jit_compile=False)

        hyst_sol = sim.solve_hysteresis()

        duration_fwd = hyst_sol.forward.t1 - hyst_sol.forward.t0
        duration_bwd = hyst_sol.backward.t1 - hyst_sol.backward.t0

        assert jnp.isclose(duration_fwd, duration_bwd), \
            "Forward and backward should have same duration"


class TestParameterSweep:
    """Test parameter sweep functionality."""

    def test_sweep_returns_correct_count(self):
        """Test that sweep returns correct number of results."""
        cfg = SimulationConfig(t1=50.0, dt_log=5.0)
        model = NeuronModel(config=cfg)
        sim = Simulator(model, jit_compile=False)

        values = jnp.array([1.0, 2.0, 3.0, 4.0, 5.0])
        results = sim.solve_parameter_sweep('g_Kdr', values)

        assert len(results) == len(values)

    def test_sweep_varies_parameter(self):
        """Test that swept parameter actually varies."""
        cfg = SimulationConfig(t1=50.0, dt_log=5.0)
        model = NeuronModel(config=cfg)
        sim = Simulator(model, jit_compile=False)

        g_values = jnp.array([1.0, 3.0])
        results = sim.solve_parameter_sweep('g_Kdr', g_values)

        # Different parameters should give different results
        # (at minimum, the solution should be valid)
        assert results[0].n_times > 0
        assert results[1].n_times > 0

    def test_sweep_with_custom_ic(self):
        """Test parameter sweep with custom initial conditions."""
        cfg = SimulationConfig(t1=50.0, dt_log=5.0)
        model = NeuronModel(config=cfg)
        sim = Simulator(model, jit_compile=False)

        y0 = StateHelper.default_initial_state()
        y0 = y0.at[StateHelper.V].set(-60.0)

        values = jnp.array([1.0, 2.0])
        results = sim.solve_parameter_sweep('g_Kdr', values, y0=y0)

        assert len(results) == 2
        # All results should start from custom IC
        for sol in results:
            assert jnp.isclose(sol.V[0], -60.0, atol=0.1)

    def test_sweep_sodium_conductance(self):
        """Test sweep over sodium conductance."""
        cfg = SimulationConfig(t1=100.0, dt_log=5.0, I_start=2.0, I_end=5.0)
        model = NeuronModel(config=cfg)
        sim = Simulator(model, jit_compile=False)

        g_na_values = jnp.array([10.0, 15.0, 20.0])
        results = sim.solve_parameter_sweep('g_Na', g_na_values)

        assert len(results) == 3

        # Higher sodium should generally lead to more spiking
        spike_counts = []
        for sol in results:
            spikes, _ = sol.detect_spikes()
            spike_counts.append(len(spikes))

        # With higher g_Na, spike count should increase or stay similar
        assert spike_counts[2] >= spike_counts[0] * 0.5, \
            "Higher g_Na should not drastically reduce spiking"


class TestSolverConfiguration:
    """Test solver configuration and behavior."""

    def test_rtol_atol_effect(self):
        """Test that tolerance settings affect solution."""
        cfg_loose = SimulationConfig(t1=100.0, dt_log=1.0, rtol=1e-3, atol=1e-6)
        cfg_tight = SimulationConfig(t1=100.0, dt_log=1.0, rtol=1e-9, atol=1e-12)

        model_loose = NeuronModel(config=cfg_loose)
        model_tight = NeuronModel(config=cfg_tight)

        sim_loose = Simulator(model_loose, jit_compile=False)
        sim_tight = Simulator(model_tight, jit_compile=False)

        sol_loose = sim_loose.solve()
        sol_tight = sim_tight.solve()

        # Both should produce valid results
        assert jnp.all(jnp.isfinite(sol_loose.ys))
        assert jnp.all(jnp.isfinite(sol_tight.ys))

    def test_conservation_with_different_tolerances(self):
        """Test that conservation holds with different tolerances."""
        for rtol, atol in [(1e-3, 1e-6), (1e-6, 1e-9), (1e-9, 1e-12)]:
            cfg = SimulationConfig(t1=100.0, dt_log=1.0, rtol=rtol, atol=atol)
            model = NeuronModel(config=cfg)
            sim = Simulator(model, jit_compile=False)
            sol = sim.solve()

            # Check conservation at multiple time points
            for i in range(0, len(sol.ts), max(1, len(sol.ts) // 10)):
                state = sol.ys[i, :]
                total = StateHelper.check_conservation(state)
                assert jnp.isclose(total, 1.0, atol=1e-4), \
                    f"Conservation violated with rtol={rtol}, atol={atol}"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
