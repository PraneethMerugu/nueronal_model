"""Neuronal model implementation with Equinox."""
from typing import Optional
import equinox as eqx
import jax
import jax.numpy as jnp
from .state import StateHelper


class NeuronParameters(eqx.Module):
    """All model parameters as an Equinox pytree.
    
    This is the core configuration object. Everything is JIT-compatible
    and can be vmapped for parameter sweeps.
    """
    # Sodium channel
    g_Na: float = eqx.field(default=15.0)
    E_Na: float = eqx.field(default=50.0)
    o_off: float = eqx.field(default=0.03)  # The configurable off-rate
    
    # Potassium currents
    g_Kdr: float = eqx.field(default=2.0)
    g_KCa: float = eqx.field(default=0.0)
    g_M: float = eqx.field(default=0.0)
    E_K: float = eqx.field(default=-90.0)
    
    # Calcium
    g_Ca: float = eqx.field(default=0.01)
    E_Ca: float = eqx.field(default=80.0)
    tau_Ca: float = eqx.field(default=100.0)
    K_d: float = eqx.field(default=0.2e-3)
    alpha_Ca: float = eqx.field(default=5e-4)
    
    # Leak
    g_L: float = eqx.field(default=0.5)
    E_L: float = eqx.field(default=-70.0)
    
    # Gating dynamics
    tau_Kdr: float = eqx.field(default=8.0)
    
    # M-current parameters
    V12_M: float = eqx.field(default=-44.0)
    k_M: float = eqx.field(default=4.3)
    tau_M_max: float = eqx.field(default=7.0)
    tau_M_min: float = eqx.field(default=0.0)
    V_tau_M: float = eqx.field(default=-44.0)
    k_tau_M: float = eqx.field(default=25.0)
    
    # Sodium channel Markov constants (usually fixed - marked static)
    gamma: float = eqx.field(default=1880.0, static=True)  # C5->O
    delta: float = eqx.field(default=32.0, static=True)    # O->C5
    C_on: float = eqx.field(default=0.026, static=True)
    C_off: float = eqx.field(default=1.235, static=True)
    O_on: float = eqx.field(default=0.84173, static=True)
    a: float = eqx.field(default=1.88, static=True)  # scaling
    b: float = eqx.field(default=13.8, static=True)  # scaling
    
    # Pre-computed powers (for efficiency)
    @property
    def a2(self) -> float:
        return self.a * self.a
    
    @property
    def a3(self) -> float:
        return self.a2 * self.a
    
    @property
    def a4(self) -> float:
        return self.a3 * self.a
    
    @property
    def b2(self) -> float:
        return self.b * self.b
    
    @property
    def b3(self) -> float:
        return self.b2 * self.b
    
    @property
    def b4(self) -> float:
        return self.b3 * self.b


class SimulationConfig(eqx.Module):
    """Simulation-specific settings."""
    t0: float = eqx.field(default=0.0)
    t1: float = eqx.field(default=10000.0)
    dt_log: float = eqx.field(default=0.1)
    
    # Injected current protocol
    I_start: float = eqx.field(default=0.0)
    I_end: float = eqx.field(default=10.0)
    bump_amplitude: float = eqx.field(default=0.0)
    bump_period: float = eqx.field(default=150.0)
    
    # IMEX solver settings (KenCarp5)
    rtol: float = eqx.field(default=1e-6)
    atol: float = eqx.field(default=1e-9)
    
    # Special flags
    reverse_sweep: bool = eqx.field(default=False)  # For hysteresis


class NeuronModel(eqx.Module):
    """Complete neuronal model as an Equinox module."""
    
    params: NeuronParameters
    config: SimulationConfig
    
    def __init__(
        self,
        params: Optional[NeuronParameters] = None,
        config: Optional[SimulationConfig] = None
    ):
        self.params = params if params is not None else NeuronParameters()
        self.config = config if config is not None else SimulationConfig()
    
    def __call__(self, t, y, args):
        """Alias for vector_field for diffrax compatibility."""
        return self.vector_field(t, y, args)
    
    def explicit_vector_field(self, t: float, y, args) -> jax.Array:
        """Explicit (non-stiff) part of the ODE.
        
        This includes all dynamics except Na channel Markov chain.
        Suitable for explicit integration.
        """
        dydt = jnp.zeros_like(y)
        v = y[StateHelper.V]
        
        # Compute ionic currents
        I_ion = self._compute_ionic_currents(v, y)
        I_inj = self._compute_injected_current(t)
        
        # Membrane potential derivative
        dydt = dydt.at[StateHelper.V].set(-I_ion + I_inj)
        
        # Other gating variables (explicit)
        dydt = self._compute_gating_dynamics(y, dydt, v)
        
        # Calcium dynamics (explicit)
        dydt = self._compute_calcium_dynamics(y, dydt, v)
        
        # Na channels are handled by implicit part - zero here
        dydt = dydt.at[StateHelper.NA_START:StateHelper.NA_END].set(0.0)
        
        return dydt
    
    def implicit_vector_field(self, t: float, y, args) -> jax.Array:
        """Implicit (stiff) part of the ODE.
        
        This includes only the Na channel Markov chain dynamics.
        Suitable for implicit integration.
        """
        dydt = jnp.zeros_like(y)
        v = y[StateHelper.V]
        
        # Only Na channel dynamics (stiff)
        dydt = self._compute_Na_dynamics(y, dydt, v)
        
        return dydt
    
    def vector_field(self, t: float, y, args) -> jax.Array:
        """The ODE right-hand side.
        
        This is the core method - pure function for JIT/autodiff.
        
        Args:
            t: Time (ms)
            y: State vector (17-dimensional)
            args: Extra arguments (unused, for diffrax compatibility)
            
        Returns:
            Derivative vector dy/dt
        """
        # Initialize derivative vector
        dydt = jnp.zeros_like(y)
        
        # Extract membrane potential
        v = y[StateHelper.V]
        
        # Compute ionic currents
        I_ion = self._compute_ionic_currents(v, y)
        I_inj = self._compute_injected_current(t)
        
        # Membrane potential derivative (C_m = 1.0)
        dydt = dydt.at[StateHelper.V].set(-I_ion + I_inj)
        
        # Sodium channel dynamics (12-state Markov chain)
        dydt = self._compute_Na_dynamics(y, dydt, v)
        
        # Other gating variables
        dydt = self._compute_gating_dynamics(y, dydt, v)
        
        # Calcium dynamics
        dydt = self._compute_calcium_dynamics(y, dydt, v)
        
        return dydt
    
    def _compute_Na_dynamics(self, y, dydt, v: float):
        """12-state Markov chain for sodium channel.
        
        State order: [C1, I1, C2, I2, C3, I3, C4, I4, C5, I5, O_Na, I6]
        """
        p = self.params
        
        # Extract sodium channel states
        x_Na = StateHelper.get_Na_states(y)
        C1, I1, C2, I2, C3, I3, C4, I4, C5, I5, O_Na, I6 = x_Na
        
        # Voltage-dependent rates
        arg = (v + 27.0) / 27.5
        alpha = 14.0 * jnp.exp(arg)
        beta = 7.45 * jnp.exp(-arg)
        
        # Compute derivatives for each state
        # Row 1 (C1): -(4α + Con)C1 + β*C2 + Coff*I1
        dC1 = -(4 * alpha + p.C_on) * C1 + beta * C2 + p.C_off * I1
        
        # Row 2 (I1): -(4αa + Coff)I1 + (β/b)*I2 + Con*C1
        dI1 = -(4 * alpha * p.a + p.C_off) * I1 + (beta / p.b) * I2 + p.C_on * C1
        
        # Row 3 (C2): -(β + Con*a + 3α)C2 + 4α*C1 + 2β*C3 + (Coff/b)*I2
        dC2 = -(beta + p.C_on * p.a + 3 * alpha) * C2 + 4 * alpha * C1 + \
              2 * beta * C3 + (p.C_off / p.b) * I2
        
        # Row 4 (I2): -(Coff/b + β/b + 3αa)I2 + 4αa*I1 + (2β/b)*I3 + Con*a*C2
        dI2 = -(p.C_off / p.b + beta / p.b + 3 * alpha * p.a) * I2 + \
              4 * alpha * p.a * I1 + (2 * beta / p.b) * I3 + p.C_on * p.a * C2
        
        # Row 5 (C3): -(2β + Con*a² + 2α)C3 + 3α*C2 + 3β*C4 + (Coff/b²)*I3
        dC3 = -(2 * beta + p.C_on * p.a2 + 2 * alpha) * C3 + \
              3 * alpha * C2 + 3 * beta * C4 + (p.C_off / p.b2) * I3
        
        # Row 6 (I3): -(Coff/b² + 2β/b + 2αa)I3 + 3αa*I2 + (3β/b)*I4 + Con*a²*C3
        dI3 = -(p.C_off / p.b2 + 2 * beta / p.b + 2 * alpha * p.a) * I3 + \
              3 * alpha * p.a * I2 + (3 * beta / p.b) * I4 + p.C_on * p.a2 * C3
        
        # Row 7 (C4): -(3β + Con*a³ + α)C4 + 2α*C3 + 4β*C5 + (Coff/b³)*I4
        dC4 = -(3 * beta + p.C_on * p.a3 + alpha) * C4 + \
              2 * alpha * C3 + 4 * beta * C5 + (p.C_off / p.b3) * I4
        
        # Row 8 (I4): -(Coff/b³ + 3β/b + αa)I4 + 2αa*I3 + (4β/b)*I5 + Con*a³*C4
        dI4 = -(p.C_off / p.b3 + 3 * beta / p.b + alpha * p.a) * I4 + \
              2 * alpha * p.a * I3 + (4 * beta / p.b) * I5 + p.C_on * p.a3 * C4
        
        # Row 9 (C5): -(4β + Con*a⁴ + γ)C5 + α*C4 + δ*O_Na + (Coff/b⁴)*I5
        dC5 = -(4 * beta + p.C_on * p.a4 + p.gamma) * C5 + \
              alpha * C4 + p.delta * O_Na + (p.C_off / p.b4) * I5
        
        # Row 10 (I5): -(Coff/b⁴ + 4β/b + γ)I5 + αa*I4 + δ*I6 + Con*a⁴*C5
        dI5 = -(p.C_off / p.b4 + 4 * beta / p.b + p.gamma) * I5 + \
              alpha * p.a * I4 + p.delta * I6 + p.C_on * p.a4 * C5
        
        # Row 11 (O_Na): -(δ + O_on)O_Na + γ*C5 + O_off*I6
        dO_Na = -(p.delta + p.O_on) * O_Na + p.gamma * C5 + p.o_off * I6
        
        # Row 12 (I6): -(O_off + δ)I6 + γ*I5 + O_on*O_Na
        dI6 = -(p.o_off + p.delta) * I6 + p.gamma * I5 + p.O_on * O_Na
        
        # Update derivative vector
        dx_Na = jnp.array([dC1, dI1, dC2, dI2, dC3, dI3, dC4, dI4, dC5, dI5, dO_Na, dI6])
        dydt = dydt.at[StateHelper.NA_START:StateHelper.NA_END].set(dx_Na)
        
        return dydt
    
    def _compute_ionic_currents(self, v: float, y) -> float:
        """Compute total ionic current (positive = outward)."""
        p = self.params
        
        # Sodium current
        O_Na = StateHelper.get_O_Na(y)
        I_Na = p.g_Na * O_Na * (v - p.E_Na)
        
        # Delayed rectifier K+ current
        m_Kdr = StateHelper.get_m_Kdr(y)
        I_Kdr = p.g_Kdr * m_Kdr * (v - p.E_K)
        
        # Calcium current
        m_Ca_inf = 1.0 / (1.0 + jnp.exp(-(v + 27.5) / 5.7))
        h_Ca = StateHelper.get_h_Ca(y)
        I_Ca = p.g_Ca * m_Ca_inf * h_Ca * (v - p.E_Ca)
        
        # Calcium-dependent K+ current
        Ca_in = StateHelper.get_Ca_in(y)
        I_KCa = p.g_KCa * Ca_in / (Ca_in + p.K_d) * (v - p.E_K)
        
        # M-current
        m_M = StateHelper.get_m_M(y)
        I_M = p.g_M * m_M * (v - p.E_K)
        
        # Leak current
        I_L = p.g_L * (v - p.E_L)
        
        # Total ionic current (positive terms = outward/inward as per convention)
        return I_Na + I_Kdr + I_Ca + I_KCa + I_M + I_L
    
    def _compute_injected_current(self, t: float) -> float:
        """Compute time-varying injected current."""
        cfg = self.config
        
        # Linear ramp
        I = cfg.I_start + (cfg.I_end - cfg.I_start) * t / cfg.t1
        
        # Optional temporal modulation (bumps) - computed always for JIT compatibility
        # When bump_amplitude is 0, this term contributes nothing
        bump = 1.0 / (1.0 + jnp.exp(
            -jnp.sin(2.0 * jnp.pi * t / cfg.bump_period) / 0.01
        ))
        I += cfg.bump_amplitude * bump
        
        return I
    
    def _compute_gating_dynamics(self, y, dydt, v: float):
        """Compute derivatives for gating variables."""
        p = self.params
        
        # Delayed rectifier activation
        m_Kdr = StateHelper.get_m_Kdr(y)
        m_Kdr_inf = 1.0 / (1.0 + jnp.exp(-(v + 43.8) / 8.5))
        dydt = dydt.at[StateHelper.M_KDR].set((m_Kdr_inf - m_Kdr) / p.tau_Kdr)
        
        # Calcium channel inactivation
        h_Ca = StateHelper.get_h_Ca(y)
        h_Ca_inf = 1.0 / (1.0 + jnp.exp((v + 52.4) / 5.2))
        dydt = dydt.at[StateHelper.H_CA].set((h_Ca_inf - h_Ca) / 18.0)
        
        # M-current activation (with voltage-dependent time constant)
        m_M = StateHelper.get_m_M(y)
        m_M_inf = 1.0 / (1.0 + jnp.exp(-(v - p.V12_M) / p.k_M))
        tau_M = p.tau_M_min + (p.tau_M_max - p.tau_M_min) / \
                jnp.cosh((v - p.V_tau_M) / p.k_tau_M)
        dydt = dydt.at[StateHelper.M_M].set((m_M_inf - m_M) / tau_M)
        
        return dydt
    
    def _compute_calcium_dynamics(self, y, dydt, v: float):
        """Compute intracellular calcium dynamics."""
        p = self.params
        
        # Calcium influx from I_Ca
        m_Ca_inf = 1.0 / (1.0 + jnp.exp(-(v + 27.5) / 5.7))
        h_Ca = StateHelper.get_h_Ca(y)
        I_Ca = p.g_Ca * m_Ca_inf * h_Ca * (v - p.E_Ca)
        
        Ca_in = StateHelper.get_Ca_in(y)
        dCa = -p.alpha_Ca * I_Ca - Ca_in / p.tau_Ca
        
        dydt = dydt.at[StateHelper.CA_IN].set(dCa)
        
        return dydt
