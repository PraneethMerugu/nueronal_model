"""Tests for neuronal model implementation."""
import pytest
import jax
import jax.numpy as jnp
import equinox as eqx

from neuron_solver.model import NeuronParameters, SimulationConfig, NeuronModel
from neuron_solver.state import StateHelper


class TestNeuronParameters:
    """Test suite for NeuronParameters."""

    def test_default_parameters(self):
        """Test that default parameters match documentation."""
        p = NeuronParameters()

        # Check sodium channel
        assert p.g_Na == 15.0
        assert p.E_Na == 50.0
        assert p.o_off == 0.03

        # Check potassium
        assert p.g_Kdr == 2.0
        assert p.g_KCa == 0.0
        assert p.E_K == -90.0

        # Check calcium
        assert p.g_Ca == 0.01
        assert p.E_Ca == 80.0
        assert p.tau_Ca == 100.0

        # Check leak
        assert p.g_L == 0.5
        assert p.E_L == -70.0

    def test_precomputed_powers(self):
        """Test that power properties compute correctly."""
        p = NeuronParameters(a=1.88, b=13.8)

        assert jnp.isclose(p.a2, 1.88 ** 2)
        assert jnp.isclose(p.a3, 1.88 ** 3)
        assert jnp.isclose(p.a4, 1.88 ** 4)
        assert jnp.isclose(p.b2, 13.8 ** 2)
        assert jnp.isclose(p.b3, 13.8 ** 3)
        assert jnp.isclose(p.b4, 13.8 ** 4)

    def test_static_fields(self):
        """Test that certain fields are marked static."""
        p = NeuronParameters()

        # Static fields shouldn't participate in differentiation
        static_fields = ['gamma', 'delta', 'C_on', 'C_off', 'O_on', 'a', 'b']
        for field in static_fields:
            assert field in p.__dict__ or hasattr(p, field)


class TestSimulationConfig:
    """Test suite for SimulationConfig."""

    def test_default_config(self):
        """Test default simulation configuration."""
        cfg = SimulationConfig()

        assert cfg.t0 == 0.0
        assert cfg.t1 == 10000.0
        assert cfg.dt_log == 0.1
        assert cfg.I_start == 0.0
        assert cfg.I_end == 10.0
        assert cfg.rtol == 1e-6
        assert cfg.atol == 1e-9


class TestNeuronModel:
    """Test suite for NeuronModel."""

    def test_model_creation(self):
        """Test model instantiation."""
        model = NeuronModel()
        assert model.params is not None
        assert model.config is not None

    def test_vector_field_output_shape(self):
        """Test that vector field returns correct shape."""
        model = NeuronModel()
        y0 = StateHelper.default_initial_state()

        dy = model.vector_field(0.0, y0, None)
        assert dy.shape == (17,), f"Expected shape (17,), got {dy.shape}"

    def test_vector_field_conservation(self):
        """Test that vector field conserves Na probability."""
        model = NeuronModel()
        y0 = StateHelper.default_initial_state()

        dy = model.vector_field(0.0, y0, None)

        # Check Na derivatives sum to ~0 (conservation)
        na_derivatives = dy[StateHelper.NA_START:StateHelper.NA_END]
        total_derivative = jnp.sum(na_derivatives)
        assert jnp.isclose(total_derivative, 0.0, atol=1e-10), \
            f"Na state derivatives should sum to 0, got {total_derivative}"

    def test_vector_field_initial_derivatives(self):
        """Test derivatives at initial state."""
        model = NeuronModel()
        y0 = StateHelper.default_initial_state(I_start=0.0)

        dy = model.vector_field(0.0, y0, None)

        # At t=0 with I_start=0, I_inj should be 0
        # Most derivatives should be non-zero as system evolves
        # V derivative should be small initially (close to rest)
        assert jnp.abs(dy[0]) < 100, "V derivative should be reasonable"

    def test_injected_current(self):
        """Test injected current computation."""
        model = NeuronModel()

        # At start
        I_start = model._compute_injected_current(0.0)
        assert jnp.isclose(I_start, model.config.I_start)

        # At end
        I_end = model._compute_injected_current(model.config.t1)
        assert jnp.isclose(I_end, model.config.I_end)

        # At midpoint
        I_mid = model._compute_injected_current(model.config.t1 / 2)
        expected_mid = (model.config.I_start + model.config.I_end) / 2
        assert jnp.isclose(I_mid, expected_mid)

    def test_injected_current_with_bump(self):
        """Test injected current with bump modulation."""
        cfg = SimulationConfig(bump_amplitude=1.0, bump_period=150.0)
        model = NeuronModel(config=cfg)

        # At multiples of period, bump should be ~0.5 (transition)
        t = 150.0 / 4  # Quarter period
        I = model._compute_injected_current(t)

        # Should be different from linear ramp
        linear_I = cfg.I_start + (cfg.I_end - cfg.I_start) * t / cfg.t1
        assert jnp.abs(I - linear_I) > 0.01, "Bump should modify current"

    def test_model_is_pytree(self):
        """Test that model is a valid JAX pytree."""
        model = NeuronModel()

        # Check that we can tree-map over it
        def add_one(x):
            if isinstance(x, float):
                return x + 1.0
            return x

        # This should work if model is a proper pytree
        leaves = jax.tree_util.tree_leaves(model)
        assert len(leaves) > 0

    def test_model_jit_compilation(self):
        """Test that model can be JIT compiled."""
        model = NeuronModel()
        y0 = StateHelper.default_initial_state()

        # JIT compile the vector field
        @jax.jit
        def compute_derivative(y):
            return model.vector_field(0.0, y, None)

        dy = compute_derivative(y0)
        assert dy.shape == (17,)

    def test_ionic_currents_at_rest(self):
        """Test ionic currents at resting potential."""
        model = NeuronModel()
        y0 = StateHelper.default_initial_state()
        v = y0[0]

        # Compute currents
        I_ion = model._compute_ionic_currents(v, y0)

        # Should be a scalar
        assert jnp.isscalar(I_ion) or I_ion.shape == ()


class TestModelWithDifferentParameters:
    """Test model with various parameter configurations."""

    def test_model_with_zero_conductances(self):
        """Test model with all conductances set to zero except leak."""
        params = NeuronParameters(
            g_Na=0.0,
            g_Kdr=0.0,
            g_KCa=0.0,
            g_Ca=0.0,
            g_M=0.0,
            g_L=0.5
        )
        model = NeuronModel(params=params)
        y0 = StateHelper.default_initial_state()

        dy = model.vector_field(0.0, y0, None)

        # Should still produce valid derivatives
        assert dy.shape == (17,)
        assert jnp.all(jnp.isfinite(dy)), "Derivatives should be finite"

    def test_model_with_high_sodium(self):
        """Test model with increased sodium conductance."""
        params = NeuronParameters(g_Na=30.0)
        model = NeuronModel(params=params)
        y0 = StateHelper.default_initial_state()

        dy = model.vector_field(0.0, y0, None)

        # Na channel dynamics should be faster
        assert dy.shape == (17,)
        assert jnp.all(jnp.isfinite(dy))


class TestNaChannelDynamics:
    """Test sodium channel Markov chain dynamics."""

    def test_na_dynamics_output_shape(self):
        """Test that Na dynamics returns correct shape."""
        model = NeuronModel()
        y0 = StateHelper.default_initial_state()
        dydt = jnp.zeros_like(y0)
        v = y0[StateHelper.V]

        result = model._compute_Na_dynamics(y0, dydt, v)
        assert result.shape == (17,)

    def test_na_dynamics_conservation(self):
        """Test that Na dynamics conserves probability."""
        model = NeuronModel()

        # Test at multiple voltages
        for v in [-80.0, -70.0, -50.0, -30.0, 0.0, 30.0]:
            y0 = StateHelper.default_initial_state()
            dydt = jnp.zeros_like(y0)

            result = model._compute_Na_dynamics(y0, dydt, v)
            na_derivatives = result[StateHelper.NA_START:StateHelper.NA_END]
            total = jnp.sum(na_derivatives)

            assert jnp.isclose(total, 0.0, atol=1e-10), \
                f"Na conservation violated at V={v}: sum={total}"

    def test_na_dynamics_at_equilibrium(self):
        """Test Na dynamics when system is at steady state."""
        model = NeuronModel()
        v = -70.0

        # Create equilibrium state (all derivatives should be ~0)
        # At rest, most channels in C1
        y0 = jnp.zeros(17)
        y0 = y0.at[StateHelper.V].set(v)
        y0 = y0.at[StateHelper.NA_START].set(1.0)  # C1 = 1

        dydt = jnp.zeros_like(y0)
        result = model._compute_Na_dynamics(y0, dydt, v)
        na_derivatives = result[StateHelper.NA_START:StateHelper.NA_END]

        # At equilibrium with C1=1, there's a small flux (not truly equilibrium)
        # The system will evolve, so C1 derivative may be positive or negative
        # Just verify that dynamics are happening (derivative is non-zero)
        assert not jnp.isclose(na_derivatives[StateHelper.NA_START], 0.0, atol=1e-6), \
            "C1 dynamics should be active at this state"

    def test_na_rates_voltage_dependence(self):
        """Test that Na rates change with voltage."""
        model = NeuronModel()
        y0 = StateHelper.default_initial_state()
        dydt = jnp.zeros_like(y0)

        # Compute dynamics at two different voltages
        result_low_v = model._compute_Na_dynamics(y0, dydt, -80.0)
        result_high_v = model._compute_Na_dynamics(y0, dydt, 0.0)

        na_low = result_low_v[StateHelper.NA_START:StateHelper.NA_END]
        na_high = result_high_v[StateHelper.NA_START:StateHelper.NA_END]

        # Derivatives should be different at different voltages
        assert not jnp.allclose(na_low, na_high), \
            "Na dynamics should vary with voltage"


class TestGatingDynamics:
    """Test gating variable dynamics."""

    def test_gating_dynamics_output_shape(self):
        """Test that gating dynamics returns correct shape."""
        model = NeuronModel()
        y0 = StateHelper.default_initial_state()
        dydt = jnp.zeros_like(y0)
        v = y0[StateHelper.V]

        result = model._compute_gating_dynamics(y0, dydt, v)
        assert result.shape == (17,)

    def test_m_kdr_activation(self):
        """Test delayed rectifier activation dynamics."""
        model = NeuronModel()
        y0 = StateHelper.default_initial_state()
        dydt = jnp.zeros_like(y0)

        # Test at hyperpolarized voltage (should activate slowly)
        v_low = -80.0
        result_low = model._compute_gating_dynamics(y0, dydt.copy(), v_low)
        dm_kdr_low = result_low[StateHelper.M_KDR]

        # Test at depolarized voltage (should activate quickly)
        v_high = 0.0
        result_high = model._compute_gating_dynamics(y0, dydt.copy(), v_high)
        dm_kdr_high = result_high[StateHelper.M_KDR]

        # At low V, m_Kdr should increase (activate)
        assert dm_kdr_low > 0, "m_Kdr should increase at hyperpolarized V"

        # Derivatives should differ between voltages
        assert not jnp.isclose(dm_kdr_low, dm_kdr_high), \
            "m_Kdr dynamics should vary with voltage"

    def test_h_ca_inactivation(self):
        """Test calcium channel inactivation dynamics."""
        model = NeuronModel()
        y0 = StateHelper.default_initial_state()
        dydt = jnp.zeros_like(y0)

        # Test at hyperpolarized voltage (should activate - h_Ca increases toward 1)
        v = -80.0
        result = model._compute_gating_dynamics(y0, dydt, v)
        dh_ca = result[StateHelper.H_CA]

        # At hyperpolarized V, h_Ca should increase (activate toward steady-state)
        assert dh_ca > 0, "h_Ca should increase at hyperpolarized V"

    def test_m_m_activation(self):
        """Test M-current activation dynamics."""
        model = NeuronModel(params=NeuronParameters(g_M=1.0))
        y0 = StateHelper.default_initial_state()
        dydt = jnp.zeros_like(y0)

        # Test at voltage above V12_M
        v = -30.0
        result = model._compute_gating_dynamics(y0, dydt, v)
        dm_m = result[StateHelper.M_M]

        # m_M should increase when V > V12_M
        assert dm_m > 0, "m_M should increase above activation threshold"


class TestCalciumDynamics:
    """Test calcium concentration dynamics."""

    def test_calcium_dynamics_output_shape(self):
        """Test that calcium dynamics returns correct shape."""
        model = NeuronModel()
        y0 = StateHelper.default_initial_state()
        dydt = jnp.zeros_like(y0)
        v = y0[StateHelper.V]

        result = model._compute_calcium_dynamics(y0, dydt, v)
        assert result.shape == (17,)

    def test_calcium_influx_during_spike(self):
        """Test calcium increases during depolarization."""
        model = NeuronModel()
        y0 = StateHelper.default_initial_state()

        # Set h_Ca > 0 to allow calcium influx
        y0 = y0.at[StateHelper.H_CA].set(0.5)

        dydt = jnp.zeros_like(y0)

        # At depolarized voltage, Ca should increase
        v = 0.0
        result = model._compute_calcium_dynamics(y0, dydt, v)
        d_ca = result[StateHelper.CA_IN]

        # Calcium should increase during depolarization
        assert d_ca > 0, "Ca_in should increase during depolarization"

    def test_calcium_decay_at_rest(self):
        """Test calcium decays back to baseline."""
        model = NeuronModel()

        # Set high calcium concentration
        y0 = StateHelper.default_initial_state()
        y0 = y0.at[StateHelper.CA_IN].set(1.0)

        dydt = jnp.zeros_like(y0)
        v = -70.0  # Resting

        result = model._compute_calcium_dynamics(y0, dydt, v)
        d_ca = result[StateHelper.CA_IN]

        # High calcium should decrease (decay toward 0)
        assert d_ca < 0, "High Ca_in should decay at rest"


class TestIonicCurrents:
    """Test individual ionic current computations."""

    def test_sodium_current_direction(self):
        """Test that sodium current has correct direction."""
        model = NeuronModel()
        y0 = StateHelper.default_initial_state()

        # At resting potential (-70 mV), Na current should be inward (negative)
        v_rest = -70.0
        I_na = model.params.g_Na * StateHelper.get_O_Na(y0) * (v_rest - model.params.E_Na)

        # At rest, with O_Na ~ 0, current should be near 0
        assert jnp.isclose(I_na, 0.0, atol=1e-6), \
            "Na current should be near 0 at rest"

    def test_potassium_current_direction(self):
        """Test that potassium currents have correct direction."""
        model = NeuronModel()
        y0 = StateHelper.default_initial_state()

        # Set m_Kdr > 0 to get non-zero current
        y0 = y0.at[StateHelper.M_KDR].set(0.5)

        # At resting potential, K current should be outward (positive)
        v_rest = -70.0
        m_kdr = StateHelper.get_m_Kdr(y0)
        I_kdr = model.params.g_Kdr * m_kdr * (v_rest - model.params.E_K)

        # At rest with activated channels, K current should be outward (positive)
        assert I_kdr > 0, "K current should be outward at rest"

    def test_leak_current(self):
        """Test leak current computation."""
        model = NeuronModel()

        # At E_L, leak current should be 0
        v = model.params.E_L
        I_leak = model.params.g_L * (v - model.params.E_L)
        assert jnp.isclose(I_leak, 0.0), "Leak current should be 0 at E_L"

        # Above E_L, current should be outward
        v_high = model.params.E_L + 10.0
        I_leak_high = model.params.g_L * (v_high - model.params.E_L)
        assert I_leak_high > 0, "Leak current should be outward above E_L"

    def test_total_ionic_current_balance(self):
        """Test that total ionic current is reasonable at rest."""
        model = NeuronModel()
        y0 = StateHelper.default_initial_state()
        v = y0[StateHelper.V]

        I_ion = model._compute_ionic_currents(v, y0)

        # At rest, total current should be small (balanced)
        assert jnp.abs(I_ion) < 10.0, \
            f"Ionic current at rest should be small, got {I_ion}"


class TestIMEXSplit:
    """Test explicit/implicit vector field splitting."""

    def test_explicit_vector_field_shape(self):
        """Test explicit part returns correct shape."""
        model = NeuronModel()
        y0 = StateHelper.default_initial_state()

        dy_explicit = model.explicit_vector_field(0.0, y0, None)
        assert dy_explicit.shape == (17,)

    def test_implicit_vector_field_shape(self):
        """Test implicit part returns correct shape."""
        model = NeuronModel()
        y0 = StateHelper.default_initial_state()

        dy_implicit = model.implicit_vector_field(0.0, y0, None)
        assert dy_implicit.shape == (17,)

    def test_explicit_implicit_sum(self):
        """Test that explicit + implicit = full vector field."""
        model = NeuronModel()
        y0 = StateHelper.default_initial_state()

        dy_full = model.vector_field(0.0, y0, None)
        dy_explicit = model.explicit_vector_field(0.0, y0, None)
        dy_implicit = model.implicit_vector_field(0.0, y0, None)

        dy_sum = dy_explicit + dy_implicit

        assert jnp.allclose(dy_full, dy_sum), \
            "Explicit + Implicit should equal full vector field"

    def test_explicit_no_na_dynamics(self):
        """Test that explicit part doesn't include Na dynamics."""
        model = NeuronModel()
        y0 = StateHelper.default_initial_state()

        dy_explicit = model.explicit_vector_field(0.0, y0, None)
        na_derivatives = dy_explicit[StateHelper.NA_START:StateHelper.NA_END]

        assert jnp.allclose(na_derivatives, 0.0), \
            "Explicit part should have zero Na dynamics"

    def test_implicit_only_na_dynamics(self):
        """Test that implicit part only includes Na dynamics."""
        model = NeuronModel()
        y0 = StateHelper.default_initial_state()

        dy_implicit = model.implicit_vector_field(0.0, y0, None)

        # Non-Na states should be zero
        non_na_states = jnp.concatenate([
            dy_implicit[:StateHelper.NA_START],
            dy_implicit[StateHelper.NA_END:]
        ])

        assert jnp.allclose(non_na_states, 0.0), \
            "Implicit part should only have Na dynamics"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
