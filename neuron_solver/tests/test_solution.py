"""Tests for solution classes."""
import pytest
import jax.numpy as jnp

from neuron_solver.solution import SimulationSolution, HysteresisSolution


class TestSimulationSolution:
    """Test suite for SimulationSolution."""

    def test_solution_creation(self):
        """Test solution creation."""
        ts = jnp.array([0.0, 1.0, 2.0])
        ys = jnp.zeros((3, 17))
        I_inj = jnp.array([0.0, 0.1, 0.2])

        sol = SimulationSolution(
            ts=ts, ys=ys, I_inj=I_inj, t0=0.0, t1=2.0
        )

        assert sol.n_times == 3
        assert jnp.allclose(sol.ts, ts)

    def test_named_accessors(self):
        """Test named property accessors."""
        ts = jnp.array([0.0, 1.0, 2.0])
        ys = jnp.zeros((3, 17))
        ys = ys.at[:, 0].set(jnp.array([-70.0, -50.0, -30.0]))
        ys = ys.at[:, 11].set(jnp.array([0.0, 0.5, 0.9]))
        I_inj = jnp.zeros(3)

        sol = SimulationSolution(
            ts=ts, ys=ys, I_inj=I_inj, t0=0.0, t1=2.0
        )

        assert jnp.allclose(sol.V, jnp.array([-70.0, -50.0, -30.0]))
        assert jnp.allclose(sol.O_Na, jnp.array([0.0, 0.5, 0.9]))
        assert sol.Na_states.shape == (3, 12)

    def test_get_final_state(self):
        """Test final state extraction."""
        ts = jnp.array([0.0, 1.0, 2.0])
        ys = jnp.zeros((3, 17))
        ys = ys.at[2, :].set(jnp.arange(17))
        I_inj = jnp.zeros(3)

        sol = SimulationSolution(
            ts=ts, ys=ys, I_inj=I_inj, t0=0.0, t1=2.0
        )

        final = sol.get_final_state()
        assert jnp.allclose(final, jnp.arange(17))

    def test_get_time_window(self):
        """Test time window extraction."""
        ts = jnp.linspace(0, 100, 101)
        ys = jnp.zeros((101, 17))
        I_inj = jnp.zeros(101)

        sol = SimulationSolution(
            ts=ts, ys=ys, I_inj=I_inj, t0=0.0, t1=100.0
        )

        window = sol.get_time_window(20.0, 40.0)
        assert window.t0 == 20.0
        assert window.t1 == 40.0
        assert len(window.ts) == 21

    def test_spike_detection_simple(self):
        """Test spike detection with synthetic data."""
        ts = jnp.linspace(0, 100, 1000)
        ys = jnp.zeros((1000, 17))

        # Create voltage trace with one spike
        V = jnp.ones(1000) * -70.0
        V = V.at[400].set(-10.0)  # Peak above threshold
        V = V.at[399].set(-40.0)
        V = V.at[401].set(-40.0)
        ys = ys.at[:, 0].set(V)

        I_inj = jnp.zeros(1000)
        sol = SimulationSolution(
            ts=ts, ys=ys, I_inj=I_inj, t0=0.0, t1=100.0
        )

        spike_times, spike_voltages = sol.detect_spikes()

        # Should detect one spike at t ~ 40 ms
        assert len(spike_times) == 1
        assert spike_times[0] > 39.0 and spike_times[0] < 41.0

    def test_spike_detection_no_spikes(self):
        """Test spike detection when no spikes present."""
        ts = jnp.linspace(0, 100, 100)
        ys = jnp.ones((100, 17)) * -70.0
        I_inj = jnp.zeros(100)

        sol = SimulationSolution(
            ts=ts, ys=ys, I_inj=I_inj, t0=0.0, t1=100.0
        )

        spike_times, spike_voltages = sol.detect_spikes()

        assert len(spike_times) == 0

    def test_spike_detection_multiple_spikes(self):
        """Test detection of multiple spikes."""
        ts = jnp.linspace(0, 200, 2000)
        ys = jnp.zeros((2000, 17))

        # Create voltage trace with 3 spikes
        V = jnp.ones(2000) * -70.0
        spike_indices = [400, 800, 1200]
        for idx in spike_indices:
            V = V.at[idx].set(-10.0)  # Peak
            V = V.at[idx-1].set(-40.0)
            V = V.at[idx+1].set(-40.0)

        ys = ys.at[:, 0].set(V)
        I_inj = jnp.zeros(2000)
        sol = SimulationSolution(
            ts=ts, ys=ys, I_inj=I_inj, t0=0.0, t1=200.0
        )

        spike_times, _ = sol.detect_spikes()
        assert len(spike_times) == 3

    def test_spike_detection_with_threshold(self):
        """Test spike detection with custom threshold."""
        ts = jnp.linspace(0, 100, 1000)
        ys = jnp.zeros((1000, 17))

        # Create small spike (below default threshold of -20)
        V = jnp.ones(1000) * -70.0
        V = V.at[500].set(-30.0)  # Peak at -30 (below -20 threshold)
        V = V.at[499].set(-50.0)
        V = V.at[501].set(-50.0)
        ys = ys.at[:, 0].set(V)

        I_inj = jnp.zeros(1000)
        sol = SimulationSolution(
            ts=ts, ys=ys, I_inj=I_inj, t0=0.0, t1=100.0
        )

        # With default threshold, should not detect
        spike_times_default, _ = sol.detect_spikes(threshold=-20.0)
        assert len(spike_times_default) == 0

        # With lower threshold, should detect
        spike_times_low, _ = sol.detect_spikes(threshold=-35.0)
        assert len(spike_times_low) == 1


class TestSpikeRateComputation:
    """Test spike rate computation methods."""

    def test_compute_spike_rate_no_spikes(self):
        """Test spike rate when no spikes present."""
        ts = jnp.linspace(0, 100, 100)
        ys = jnp.ones((100, 17)) * -70.0
        I_inj = jnp.zeros(100)

        sol = SimulationSolution(
            ts=ts, ys=ys, I_inj=I_inj, t0=0.0, t1=100.0
        )

        window_centers, rates = sol.compute_spike_rate(window_size=20.0)
        assert len(window_centers) == 0
        assert len(rates) == 0

    def test_compute_spike_rate_basic(self):
        """Test spike rate computation with known spike pattern."""
        ts = jnp.linspace(0, 200, 2000)
        ys = jnp.zeros((2000, 17))

        # Create 4 evenly spaced spikes
        V = jnp.ones(2000) * -70.0
        for i in range(4):
            idx = int((i + 1) * 400)
            V = V.at[idx].set(-10.0)
            V = V.at[idx-1].set(-40.0)
            V = V.at[idx+1].set(-40.0)

        ys = ys.at[:, 0].set(V)
        I_inj = jnp.zeros(2000)
        sol = SimulationSolution(
            ts=ts, ys=ys, I_inj=I_inj, t0=0.0, t1=200.0
        )

        window_centers, rates = sol.compute_spike_rate(window_size=100.0)

        # Should have reasonable number of windows
        assert len(window_centers) > 0
        assert len(rates) == len(window_centers)

        # Total spikes across all windows should relate to actual count
        # (may count same spike in multiple windows)
        assert jnp.all(rates >= 0), "Rates should be non-negative"

    def test_spike_rate_increases_with_activity(self):
        """Test that higher activity gives higher rates."""
        # Create two solutions: one with few spikes, one with many
        ts = jnp.linspace(0, 100, 1000)

        # Low activity: 1 spike
        ys_low = jnp.zeros((1000, 17))
        V_low = jnp.ones(1000) * -70.0
        V_low = V_low.at[500].set(-10.0)
        V_low = V_low.at[499].set(-40.0)
        V_low = V_low.at[501].set(-40.0)
        ys_low = ys_low.at[:, 0].set(V_low)

        # High activity: 3 spikes
        ys_high = jnp.zeros((1000, 17))
        V_high = jnp.ones(1000) * -70.0
        for idx in [300, 500, 700]:
            V_high = V_high.at[idx].set(-10.0)
            V_high = V_high.at[idx-1].set(-40.0)
            V_high = V_high.at[idx+1].set(-40.0)
        ys_high = ys_high.at[:, 0].set(V_high)

        I_inj = jnp.zeros(1000)
        sol_low = SimulationSolution(ts=ts, ys=ys_low, I_inj=I_inj, t0=0.0, t1=100.0)
        sol_high = SimulationSolution(ts=ts, ys=ys_high, I_inj=I_inj, t0=0.0, t1=100.0)

        _, rates_low = sol_low.compute_spike_rate(window_size=50.0)
        _, rates_high = sol_high.compute_spike_rate(window_size=50.0)

        # High activity should have higher max rate
        assert jnp.max(rates_high) > jnp.max(rates_low), \
            "Higher activity should give higher spike rate"


class TestWindowedAnalysis:
    """Test windowed extrema and amplitude computation."""

    def test_compute_windowed_extrema_basic(self):
        """Test basic windowed extrema computation."""
        ts = jnp.linspace(0, 100, 1001)
        ys = jnp.zeros((1001, 17))

        # Create varying voltage
        V = -70.0 + 20.0 * jnp.sin(2.0 * jnp.pi * ts / 50.0)
        ys = ys.at[:, 0].set(V)
        I_inj = jnp.zeros(1001)

        sol = SimulationSolution(
            ts=ts, ys=ys, I_inj=I_inj, t0=0.0, t1=100.0
        )

        window_centers, vmin_vals, vmax_vals = sol.compute_windowed_extrema(
            dt_window=10.0
        )

        assert len(window_centers) > 0
        assert len(vmin_vals) == len(window_centers)
        assert len(vmax_vals) == len(window_centers)

        # Vmin should be less than Vmax in each window
        assert jnp.all(vmin_vals < vmax_vals), \
            "Vmin should be less than Vmax"

    def test_compute_windowed_extrema_constant(self):
        """Test extrema with constant voltage."""
        ts = jnp.linspace(0, 100, 101)
        ys = jnp.ones((101, 17)) * -70.0
        I_inj = jnp.zeros(101)

        sol = SimulationSolution(
            ts=ts, ys=ys, I_inj=I_inj, t0=0.0, t1=100.0
        )

        _, vmin_vals, vmax_vals = sol.compute_windowed_extrema(dt_window=10.0)

        # For constant voltage, Vmin should equal Vmax
        assert jnp.allclose(vmin_vals, vmax_vals, atol=1e-6), \
            "Constant voltage should have equal min and max"

    def test_compute_amplitude_series(self):
        """Test amplitude series computation."""
        ts = jnp.linspace(0, 100, 1001)
        ys = jnp.zeros((1001, 17))

        # Create varying voltage
        V = -70.0 + 20.0 * jnp.sin(2.0 * jnp.pi * ts / 50.0)
        ys = ys.at[:, 0].set(V)
        I_inj = jnp.linspace(0, 10, 1001)

        sol = SimulationSolution(
            ts=ts, ys=ys, I_inj=I_inj, t0=0.0, t1=100.0
        )

        window_centers, amplitudes, I_at_windows = sol.compute_amplitude_series(
            dt_window=10.0
        )

        assert len(window_centers) == len(amplitudes)
        assert len(amplitudes) == len(I_at_windows)
        assert jnp.all(amplitudes >= 0), "Amplitudes should be non-negative"

    def test_get_bifurcation_amplitudes(self):
        """Test bifurcation amplitude extraction."""
        ts = jnp.linspace(0, 100, 1001)
        ys = jnp.zeros((1001, 17))

        # Create varying voltage with increasing amplitude
        V = -70.0 + jnp.linspace(0, 40, 1001) * jnp.sin(2.0 * jnp.pi * ts / 50.0)
        ys = ys.at[:, 0].set(V)
        I_inj = jnp.linspace(0, 10, 1001)

        sol = SimulationSolution(
            ts=ts, ys=ys, I_inj=I_inj, t0=0.0, t1=100.0
        )

        I_values, amplitudes = sol.get_bifurcation_amplitudes(dt_window=10.0)

        assert len(I_values) == len(amplitudes)
        assert jnp.all(amplitudes >= 0)

        # Current should be monotonically increasing
        assert jnp.all(jnp.diff(I_values) >= -1e-6), \
            "Current values should be monotonically increasing"


class TestHysteresisSolutionMethods:
    """Test HysteresisSolution analysis methods."""

    def test_get_forward_amplitudes(self, bistable_simulator):
        """Test forward amplitude extraction."""
        hyst_sol = bistable_simulator.solve_hysteresis()

        I_fwd, amp_fwd = hyst_sol.get_forward_amplitudes(dt_window=20.0)

        assert len(I_fwd) == len(amp_fwd)
        assert jnp.all(amp_fwd >= 0)
        assert len(I_fwd) > 0

    def test_get_backward_amplitudes(self, bistable_simulator):
        """Test backward amplitude extraction."""
        hyst_sol = bistable_simulator.solve_hysteresis()

        I_bwd, amp_bwd = hyst_sol.get_backward_amplitudes(dt_window=20.0)

        assert len(I_bwd) == len(amp_bwd)
        assert jnp.all(amp_bwd >= 0)
        assert len(I_bwd) > 0

    def test_compute_hysteresis(self, bistable_simulator):
        """Test hysteresis computation."""
        hyst_sol = bistable_simulator.solve_hysteresis()

        I_common, amp_fwd, amp_bwd = hyst_sol.compute_hysteresis(dt_window=20.0)

        assert len(I_common) == len(amp_fwd)
        assert len(amp_fwd) == len(amp_bwd)
        assert len(I_common) > 0

    def test_detect_bistability_true(self, bistable_simulator):
        """Test bistability detection for bistable system."""
        hyst_sol = bistable_simulator.solve_hysteresis()

        is_bistable = hyst_sol.detect_bistability(threshold=5.0, dt_window=20.0)

        # Bistable system should be detected as bistable
        assert is_bistable, "Bistable system should be detected"

    def test_detect_bistability_false(self, monostable_simulator):
        """Test bistability detection for monostable system."""
        hyst_sol = monostable_simulator.solve_hysteresis()

        is_bistable = hyst_sol.detect_bistability(threshold=5.0, dt_window=20.0)

        # Monostable system should not be detected as bistable
        assert not is_bistable, "Monostable system should not be detected as bistable"

    def test_get_hysteresis_magnitude(self, bistable_simulator):
        """Test hysteresis magnitude computation."""
        hyst_sol = bistable_simulator.solve_hysteresis()

        magnitude = hyst_sol.get_hysteresis_magnitude(dt_window=20.0)

        assert magnitude >= 0, "Hysteresis magnitude should be non-negative"
        assert magnitude > 5.0, "Bistable system should have significant hysteresis"

    def test_hysteresis_magnitude_zero_for_monostable(self, monostable_simulator):
        """Test that monostable system has small hysteresis."""
        hyst_sol = monostable_simulator.solve_hysteresis()

        magnitude = hyst_sol.get_hysteresis_magnitude(dt_window=20.0)

        # Monostable system should have small hysteresis
        assert magnitude < 10.0, "Monostable system should have small hysteresis"


class TestSolutionPersistence:
    """Test solution saving and loading."""

    def test_save_and_load_npz(self, tmp_path):
        """Test saving and loading in NPZ format."""
        ts = jnp.array([0.0, 1.0, 2.0])
        ys = jnp.zeros((3, 17))
        I_inj = jnp.array([0.0, 0.1, 0.2])

        sol = SimulationSolution(
            ts=ts, ys=ys, I_inj=I_inj, t0=0.0, t1=2.0
        )

        filepath = tmp_path / "test_solution.npz"
        sol.save(str(filepath))

        loaded = SimulationSolution.load(str(filepath))

        assert jnp.allclose(sol.ts, loaded.ts)
        assert jnp.allclose(sol.ys, loaded.ys)
        assert sol.t0 == loaded.t0
        assert sol.t1 == loaded.t1

    def test_save_load_preserves_accessors(self, tmp_path):
        """Test that loaded solution has working accessors."""
        ts = jnp.array([0.0, 1.0, 2.0])
        ys = jnp.zeros((3, 17))
        ys = ys.at[:, 0].set(jnp.array([-70.0, -50.0, -30.0]))
        I_inj = jnp.array([0.0, 0.1, 0.2])

        sol = SimulationSolution(
            ts=ts, ys=ys, I_inj=I_inj, t0=0.0, t1=2.0
        )

        filepath = tmp_path / "test_solution.npz"
        sol.save(str(filepath))
        loaded = SimulationSolution.load(str(filepath))

        # Test accessors work on loaded solution
        assert jnp.allclose(loaded.V, jnp.array([-70.0, -50.0, -30.0]))
        assert loaded.n_times == 3


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
