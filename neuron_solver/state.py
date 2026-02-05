"""State vector management and type definitions."""
from typing import Protocol
import jax.numpy as jnp


class StateHelper:
    """Named accessors for state vector indices.
    
    State Vector Layout (17 dimensions):
        [0]: V (Membrane Potential, mV)
        [1-12]: Sodium Channel States (12-state Markov chain)
        [13]: m_Kdr (Delayed rectifier K+ activation)
        [14]: h_Ca (Calcium channel inactivation)
        [15]: Ca_in (Intracellular calcium concentration)
        [16]: m_M (M-current activation)
    
    Sodium Channel State Mapping:
        [1]: C1 (first closed state)
        [2]: I1 (first inactivated state)
        [3]: C2
        [4]: I2
        [5]: C3
        [6]: I3
        [7]: C4
        [8]: I4
        [9]: C5
        [10]: I5
        [11]: O_Na (open state)
        [12]: I6 (final inactivated state)
    """
    
    # Main indices
    V = 0
    NA_START = 1
    NA_END = 13  # exclusive
    M_KDR = 13
    H_CA = 14
    CA_IN = 15
    M_M = 16
    
    # Sodium channel sub-indices (relative to NA_START)
    NA_C1 = 0
    NA_I1 = 1
    NA_C2 = 2
    NA_I2 = 3
    NA_C3 = 4
    NA_I3 = 5
    NA_C4 = 6
    NA_I4 = 7
    NA_C5 = 8
    NA_I5 = 9
    NA_O = 10
    NA_I6 = 11
    
    @staticmethod
    def get_Na_states(x):
        """Extract sodium channel states from full state vector."""
        return x[StateHelper.NA_START:StateHelper.NA_END]
    
    @staticmethod
    def get_O_Na(x):
        """Get the open state of sodium channel (used for I_Na)."""
        return x[StateHelper.NA_START + StateHelper.NA_O]
    
    @staticmethod
    def get_V(x):
        """Get membrane potential."""
        return x[StateHelper.V]
    
    @staticmethod
    def get_Ca_in(x):
        """Get intracellular calcium concentration."""
        return x[StateHelper.CA_IN]
    
    @staticmethod
    def get_m_Kdr(x):
        """Get delayed rectifier activation."""
        return x[StateHelper.M_KDR]
    
    @staticmethod
    def get_h_Ca(x):
        """Get calcium channel inactivation."""
        return x[StateHelper.H_CA]
    
    @staticmethod
    def get_m_M(x):
        """Get M-current activation."""
        return x[StateHelper.M_M]
    
    @staticmethod
    def default_initial_state(I_start: float = 0.0):
        """Create default initial conditions matching C++ implementation.
        
        Args:
            I_start: Starting injected current (for initial V calculation)
            
        Returns:
            Initial state vector with C1_Na = 1.0, all others 0
        """
        x0 = jnp.zeros(17)
        # Initial membrane potential: -70 + I_start / 0.5 (from C++ code)
        x0 = x0.at[StateHelper.V].set(-70.0 + I_start / 0.5)
        # Sodium channel starts in first closed state
        x0 = x0.at[StateHelper.NA_START + StateHelper.NA_C1].set(1.0)
        # All other states start at 0 (including m_M)
        return x0
    
    @staticmethod
    def check_conservation(x):
        """Check if sodium channel states sum to 1 (for debugging).
        
        Returns:
            Sum of Na states (should be ~1.0 if conservation holds)
        """
        na_states = StateHelper.get_Na_states(x)
        return jnp.sum(na_states)


class InitialConditions(Protocol):
    """Protocol for initial conditions providers."""
    
    def __call__(self, I_start: float):
        """Generate initial state vector."""
        ...
