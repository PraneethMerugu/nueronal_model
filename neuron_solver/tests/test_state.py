"""Tests for state vector management."""
import pytest
import jax.numpy as jnp
from neuron_solver.state import StateHelper


class TestStateHelper:
    """Test suite for StateHelper class."""
    
    def test_default_initial_state_shape(self):
        """Test that default initial state has correct shape."""
        x0 = StateHelper.default_initial_state()
        assert x0.shape == (17,), f"Expected shape (17,), got {x0.shape}"
    
    def test_default_initial_state_values(self):
        """Test that default initial state matches C++ implementation."""
        I_start = 0.0
        x0 = StateHelper.default_initial_state(I_start)
        
        # Check membrane potential: -70 + I_start / 0.5
        expected_V = -70.0 + I_start / 0.5
        assert jnp.isclose(x0[0], expected_V), f"V should be {expected_V}, got {x0[0]}"
        
        # Check that only C1 is 1.0, all other Na states are 0
        assert jnp.isclose(x0[1], 1.0), "C1 should be 1.0"
        assert jnp.allclose(x0[2:13], 0.0), "All other Na states should be 0"
        
        # Check all other states are 0
        assert jnp.allclose(x0[13:], 0.0), "All non-Na states should be 0"
    
    def test_initial_state_with_nonzero_current(self):
        """Test initial state calculation with non-zero current."""
        I_start = 5.0
        x0 = StateHelper.default_initial_state(I_start)
        expected_V = -70.0 + I_start / 0.5
        assert jnp.isclose(x0[0], expected_V, atol=1e-10)
    
    def test_get_Na_states(self):
        """Test extraction of sodium channel states."""
        x0 = StateHelper.default_initial_state()
        na_states = StateHelper.get_Na_states(x0)
        
        assert na_states.shape == (12,), f"Expected shape (12,), got {na_states.shape}"
        assert jnp.isclose(na_states[0], 1.0), "First Na state (C1) should be 1.0"
        assert jnp.allclose(na_states[1:], 0.0), "Other Na states should be 0"
    
    def test_get_O_Na(self):
        """Test extraction of open sodium channel state."""
        x0 = StateHelper.default_initial_state()
        O_Na = StateHelper.get_O_Na(x0)
        
        # O_Na is at index 10 in Na block, so 1+10=11 in full vector
        assert jnp.isclose(O_Na, 0.0), "O_Na should be 0 initially"
        assert jnp.isclose(O_Na, x0[11]), "get_O_Na should return x[11]"
    
    def test_get_V(self):
        """Test extraction of membrane potential."""
        x0 = StateHelper.default_initial_state(I_start=5.0)
        V = StateHelper.get_V(x0)
        assert jnp.isclose(V, x0[0]), "get_V should return x[0]"
        assert jnp.isclose(V, -70.0 + 5.0 / 0.5)
    
    def test_get_gating_variables(self):
        """Test extraction of gating variables."""
        x0 = StateHelper.default_initial_state()
        
        assert jnp.isclose(StateHelper.get_m_Kdr(x0), x0[13])
        assert jnp.isclose(StateHelper.get_h_Ca(x0), x0[14])
        assert jnp.isclose(StateHelper.get_Ca_in(x0), x0[15])
        assert jnp.isclose(StateHelper.get_m_M(x0), x0[16])
    
    def test_check_conservation_initial(self):
        """Test that initial state conserves probability."""
        x0 = StateHelper.default_initial_state()
        total = StateHelper.check_conservation(x0)
        assert jnp.isclose(total, 1.0), f"Na states should sum to 1.0, got {total}"
    
    def test_state_indices(self):
        """Test that state indices are correct."""
        # Check main indices
        assert StateHelper.V == 0
        assert StateHelper.NA_START == 1
        assert StateHelper.NA_END == 13
        assert StateHelper.M_KDR == 13
        assert StateHelper.H_CA == 14
        assert StateHelper.CA_IN == 15
        assert StateHelper.M_M == 16
        
        # Check Na sub-indices
        assert StateHelper.NA_C1 == 0
        assert StateHelper.NA_O == 10
        assert StateHelper.NA_I6 == 11


class TestStateVectorOperations:
    """Test operations on state vectors."""
    
    def test_state_vector_mutation(self):
        """Test that we can mutate state vectors correctly."""
        x0 = StateHelper.default_initial_state()
        
        # Modify voltage
        x1 = x0.at[StateHelper.V].set(-50.0)
        assert jnp.isclose(x1[0], -50.0)
        assert jnp.isclose(x0[0], -70.0)  # Original unchanged
        
        # Modify Na state
        x2 = x0.at[StateHelper.NA_START + StateHelper.NA_O].set(0.5)
        assert jnp.isclose(x2[11], 0.5)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
