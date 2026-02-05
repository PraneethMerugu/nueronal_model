"""Comprehensive tests for hysteresis and bifurcation analysis."""
import pytest
import jax.numpy as jnp
import equinox as eqx

from neuron_solver.model import NeuronModel, NeuronParameters, SimulationConfig
from neuron_solver.simulator import Simulator
from neuron_solver.solution import HysteresisSolution


class TestHysteresisProtocol:
    """Test hysteresis protocol execution."""

    def test_hysteresis_runs_without_errors(self, hysteresis_simulator):
        """Test that hysteresis protocol completes without errors."""
        hyst_sol = hysteresis_simulator.solve_hysteresis()

        assert hyst_sol is not None
        assert hyst_sol.forward is not None
        assert hyst_sol.backward is not None

    def test_forward_solution_valid(self, hysteresis_simulator):
        """Test that forward solution is valid."""
        hyst_sol = hysteresis_simulator.solve_hysteresis()

        fwd = hyst_sol.forward
        assert fwd.n_times > 0
        assert jnp.all(jnp.isfinite(fwd.ys))
        assert fwd.ys.shape[1] == 17

    def test_backward_solution_valid(self, hysteresis_simulator):
        """Test that backward solution is valid."""
        hyst_sol = hysteresis_simulator.solve_hysteresis()

        bwd = hyst_sol.backward
        assert bwd.n_times > 0
        assert jnp.all(jnp.isfinite(bwd.ys))
        assert bwd.ys.shape[1] == 17

    def test_forward_backward_same_length(self, hysteresis_simulator):
        """Test that forward and backward have same number of points."""
        hyst_sol = hysteresis_simulator.solve_hysteresis()

        assert hyst_sol.forward.n_times == hyst_sol.backward.n_times, \
            "Forward and backward should have same number of time points"

    def test_current_direction_opposite(self, hysteresis_simulator):
        """Test that current ramps in opposite directions."""
        hyst_sol = hysteresis_simulator.solve_hysteresis()

        # Forward: should increase
        fwd_diff = jnp.diff(hyst_sol.forward.I_inj)
        assert jnp.all(fwd_diff >= -0.01), "Forward current should increase"

        # Backward: should decrease
        bwd_diff = jnp.diff(hyst_sol.backward.I_inj)
        assert jnp.all(bwd_diff <= 0.01), "Backward current should decrease"

    def test_final_state_continuation(self, hysteresis_simulator):
        """Test that backward starts from forward final state."""
        hyst_sol = hysteresis_simulator.solve_hysteresis()

        final_fwd = hyst_sol.forward.get_final_state()
        initial_bwd = hyst_sol.backward.ys[0, :]

        assert jnp.allclose(final_fwd, initial_bwd, atol=0.5), \
            "Backward should start from forward final state"


class TestHysteresisAmplitudeAnalysis:
    """Test amplitude-based hysteresis analysis."""

    def test_forward_amplitudes_shape(self, bistable_simulator):
        """Test forward amplitude extraction returns correct shape."""
        hyst_sol = bistable_simulator.solve_hysteresis()

        I_fwd, amp_fwd = hyst_sol.get_forward_amplitudes(dt_window=20.0)

        assert len(I_fwd) == len(amp_fwd)
        assert len(I_fwd) > 0
        assert jnp.all(amp_fwd >= 0)

    def test_backward_amplitudes_shape(self, bistable_simulator):
        """Test backward amplitude extraction returns correct shape."""
        hyst_sol = bistable_simulator.solve_hysteresis()

        I_bwd, amp_bwd = hyst_sol.get_backward_amplitudes(dt_window=20.0)

        assert len(I_bwd) == len(amp_bwd)
        assert len(I_bwd) > 0
        assert jnp.all(amp_bwd >= 0)

    def test_amplitude_increases_with_current(self, bistable_simulator):
        """Test that amplitude generally increases with current."""
        hyst_sol = bistable_simulator.solve_hysteresis()

        I_fwd, amp_fwd = hyst_sol.get_forward_amplitudes(dt_window=20.0)

        # Amplitude should generally increase with current
        # (at least for the high current portion)
        high_current_mask = I_fwd > jnp.mean(I_fwd)
        if jnp.any(high_current_mask):
            high_current_amps = amp_fwd[high_current_mask]
            low_current_amps = amp_fwd[~high_current_mask]
            assert jnp.mean(high_current_amps) > jnp.mean(low_current_amps), \
                "Amplitude should increase with current"

    def test_compute_hysteresis_returns_common_grid(self, bistable_simulator):
        """Test that hysteresis computation returns common I grid."""
        hyst_sol = bistable_simulator.solve_hysteresis()

        I_common, amp_fwd, amp_bwd = hyst_sol.compute_hysteresis(dt_window=20.0)

        assert len(I_common) == len(amp_fwd)
        assert len(amp_fwd) == len(amp_bwd)
        assert len(I_common) > 0

    def test_hysteresis_magnitude_positive(self, bistable_simulator):
        """Test that hysteresis magnitude is positive for bistable system."""
        hyst_sol = bistable_simulator.solve_hysteresis()

        magnitude = hyst_sol.get_hysteresis_magnitude(dt_window=20.0)

        assert magnitude >= 0, "Hysteresis magnitude should be non-negative"


class TestBistabilityDetection:
    """Test bistability detection functionality."""

    def test_bistable_system_detected(self, bistable_simulator):
        """Test that bistable system is correctly identified."""
        hyst_sol = bistable_simulator.solve_hysteresis()

        is_bistable = hyst_sol.detect_bistability(threshold=5.0, dt_window=20.0)

        assert is_bistable, "Bistable system should be detected as bistable"

    def test_monostable_system_not_detected(self, monostable_simulator):
        """Test that monostable system is not identified as bistable."""
        hyst_sol = monostable_simulator.solve_hysteresis()

        is_bistable = hyst_sol.detect_bistability(threshold=5.0, dt_window=20.0)

        assert not is_bistable, "Monostable system should not be detected as bistable"

    def test_bistability_threshold_effect(self, bistable_simulator):
        """Test that threshold affects bistability detection."""
        hyst_sol = bistable_simulator.solve_hysteresis()

        # Low threshold should detect bistability
        is_bistable_low = hyst_sol.detect_bistability(threshold=1.0, dt_window=20.0)

        # High threshold might not detect it
        is_bistable_high = hyst_sol.detect_bistability(threshold=100.0, dt_window=20.0)

        # Low threshold should be at least as likely to detect
        assert is_bistable_low or not is_bistable_high, \
            "Lower threshold should be more sensitive"

    def test_hysteresis_magnitude_reasonable(self, bistable_simulator):
        """Test that hysteresis magnitude is in reasonable range."""
        hyst_sol = bistable_simulator.solve_hysteresis()

        magnitude = hyst_sol.get_hysteresis_magnitude(dt_window=20.0)

        # Magnitude should be positive for bistable system
        assert magnitude > 5.0, \
            f"Bistable system should have significant hysteresis, got {magnitude}"

        # But not unreasonably large
        assert magnitude < 200.0, \
            f"Hysteresis magnitude seems too large: {magnitude}"


class TestHysteresisLoopCharacteristics:
    """Test characteristics of hysteresis loop."""

    def test_hysteresis_loop_direction(self, bistable_simulator):
        """Test that loop has correct direction (counter-clockwise)."""
        hyst_sol = bistable_simulator.solve_hysteresis()

        I_fwd, amp_fwd = hyst_sol.get_forward_amplitudes(dt_window=20.0)
        I_bwd, amp_bwd = hyst_sol.get_backward_amplitudes(dt_window=20.0)

        # For typical bistable system, forward sweep should have
        # higher amplitude at same current (spiking persists longer)
        # This creates a counter-clockwise loop

        # Find common current range
        I_min = max(jnp.min(I_fwd), jnp.min(I_bwd))
        I_max = min(jnp.max(I_fwd), jnp.max(I_bwd))

        if I_max > I_min:
            # Sample at middle of common range
            I_test = (I_min + I_max) / 2

            # Interpolate both amplitudes to this current
            amp_fwd_test = jnp.interp(I_test, I_fwd, amp_fwd)
            amp_bwd_test = jnp.interp(I_test, I_bwd[::-1], amp_bwd[::-1])

            # Forward amplitude should be >= backward at same current
            # (forward maintains spiking longer)
            assert amp_fwd_test >= amp_bwd_test * 0.8, \
                "Forward amplitude should be similar or higher than backward"

    def test_hysteresis_area_positive(self, bistable_simulator):
        """Test that hysteresis loop area is positive."""
        hyst_sol = bistable_simulator.solve_hysteresis()

        I_common, amp_fwd, amp_bwd = hyst_sol.compute_hysteresis(dt_window=20.0)

        if len(I_common) > 1:
            # Compute area of hysteresis loop
            # Area = integral of |amp_fwd - amp_bwd| dI
            area = jnp.trapezoid(jnp.abs(amp_fwd - amp_bwd), I_common)

            assert area >= 0, "Hysteresis area should be non-negative"

            # For bistable system, area should be significant
            assert area > 0, "Bistable system should have positive hysteresis area"

    def test_amplitude_zero_at_low_current(self, hysteresis_simulator):
        """Test that amplitude is near zero at very low current."""
        hyst_sol = hysteresis_simulator.solve_hysteresis()

        I_fwd, amp_fwd = hyst_sol.get_forward_amplitudes(dt_window=20.0)

        # At very low current, amplitude should be small (resting state)
        low_current_mask = I_fwd < jnp.min(I_fwd) + 0.5
        if jnp.any(low_current_mask):
            low_current_amps = amp_fwd[low_current_mask]
            assert jnp.mean(low_current_amps) < 50.0, \
                "Amplitude should be small at low current"


class TestHysteresisWithDifferentParameters:
    """Test hysteresis with different model parameters."""

    def test_hysteresis_without_calcium(self):
        """Test hysteresis with calcium currents disabled."""
        params = NeuronParameters(g_Ca=0.0, g_KCa=0.0)
        cfg = SimulationConfig(t1=400.0, dt_log=2.0, I_start=0.0, I_end=10.0)
        model = NeuronModel(params=params, config=cfg)
        sim = Simulator(model, jit_compile=False)

        hyst_sol = sim.solve_hysteresis()

        assert hyst_sol.forward is not None
        assert hyst_sol.backward is not None
        assert jnp.all(jnp.isfinite(hyst_sol.forward.ys))
        assert jnp.all(jnp.isfinite(hyst_sol.backward.ys))

    def test_hysteresis_with_high_sodium(self):
        """Test hysteresis with increased sodium conductance."""
        params = NeuronParameters(g_Na=25.0)
        cfg = SimulationConfig(t1=400.0, dt_log=2.0, I_start=0.0, I_end=10.0)
        model = NeuronModel(params=params, config=cfg)
        sim = Simulator(model, jit_compile=False)

        hyst_sol = sim.solve_hysteresis()

        assert hyst_sol.forward is not None
        assert hyst_sol.backward is not None

        # High sodium should show strong bistability
        is_bistable = hyst_sol.detect_bistability(threshold=5.0, dt_window=20.0)
        magnitude = hyst_sol.get_hysteresis_magnitude(dt_window=20.0)

        assert magnitude > 0, "High sodium should show hysteresis"

    def test_hysteresis_with_varied_dt_window(self, bistable_simulator):
        """Test that different window sizes give consistent results."""
        hyst_sol = bistable_simulator.solve_hysteresis()

        # Test with different window sizes
        for dt_window in [10.0, 20.0, 40.0]:
            I_common, amp_fwd, amp_bwd = hyst_sol.compute_hysteresis(
                dt_window=dt_window
            )

            assert len(I_common) > 0
            assert len(amp_fwd) == len(I_common)
            assert len(amp_bwd) == len(I_common)

            # Bistability should be detected regardless of window size
            is_bistable = hyst_sol.detect_bistability(
                threshold=5.0, dt_window=dt_window
            )
            assert is_bistable, f"Bistability should be detected with dt_window={dt_window}"


class TestHysteresisEdgeCases:
    """Test edge cases in hysteresis analysis."""

    def test_hysteresis_no_spikes(self):
        """Test hysteresis with very low current (no spiking)."""
        cfg = SimulationConfig(
            t1=200.0, dt_log=2.0, I_start=0.0, I_end=1.0
        )
        model = NeuronModel(config=cfg)
        sim = Simulator(model, jit_compile=False)

        hyst_sol = sim.solve_hysteresis()

        # Should complete without error
        assert hyst_sol.forward is not None
        assert hyst_sol.backward is not None

        # Amplitudes should be small (no spiking)
        I_fwd, amp_fwd = hyst_sol.get_forward_amplitudes(dt_window=20.0)
        assert jnp.all(amp_fwd < 50.0), "Amplitudes should be small without spiking"

    def test_hysteresis_continuous_spiking(self):
        """Test hysteresis with high current (continuous spiking)."""
        cfg = SimulationConfig(
            t1=200.0, dt_log=2.0, I_start=8.0, I_end=15.0
        )
        model = NeuronModel(config=cfg)
        sim = Simulator(model, jit_compile=False)

        hyst_sol = sim.solve_hysteresis()

        assert hyst_sol.forward is not None
        assert hyst_sol.backward is not None

        # Both sweeps should have high amplitudes
        I_fwd, amp_fwd = hyst_sol.get_forward_amplitudes(dt_window=20.0)
        I_bwd, amp_bwd = hyst_sol.get_backward_amplitudes(dt_window=20.0)

        assert jnp.mean(amp_fwd) > 30.0, "Forward should have high amplitude"
        assert jnp.mean(amp_bwd) > 30.0, "Backward should have high amplitude"

    def test_very_short_hysteresis(self):
        """Test hysteresis with very short duration."""
        cfg = SimulationConfig(
            t1=50.0, dt_log=5.0, I_start=0.0, I_end=5.0
        )
        model = NeuronModel(config=cfg)
        sim = Simulator(model, jit_compile=False)

        hyst_sol = sim.solve_hysteresis()

        assert hyst_sol.forward is not None
        assert hyst_sol.backward is not None


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
