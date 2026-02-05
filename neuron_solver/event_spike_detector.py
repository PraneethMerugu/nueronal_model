"""Event-based spike detection using Diffrax's event system.

This module provides precise spike timing detection using root-finding
event detection, complementing the existing post-processing methods.

Usage:
    from neuron_solver.event_spike_detector import EventSpikeDetector
    
    # Create detector
    detector = EventSpikeDetector(model, threshold=-20.0)
    
    # Detect first spike with precise timing
    solution, spike_time = detector.detect_first_spike()
    
    # Or detect all spikes
    all_spike_times = detector.detect_all_spikes()
"""

from typing import List, Optional, Tuple

import diffrax
import equinox as eqx
import jax
import jax.numpy as jnp
import optimistix as optx

from .model import NeuronModel
from .solution import SimulationSolution
from .state import StateHelper


class EventSpikeDetector:
    """Detect action potential spikes using Diffrax's event system.
    
    This provides precise spike timing through root-finding, detecting
    exact threshold crossing times rather than sampling at discrete intervals.
    
    Attributes:
        model: NeuronModel instance
        threshold: Voltage threshold for spike detection (mV)
        root_finder: Optimistix root finder for precise timing
        refractory_period: Minimum time between spikes (ms)
    """
    
    def __init__(
        self,
        model: NeuronModel,
        threshold: float = -20.0,
        refractory_period: float = 2.0,
        root_finder: Optional[optx.AbstractRootFinder] = None
    ):
        """Initialize spike detector.
        
        Args:
            model: NeuronModel instance with configuration
            threshold: Voltage threshold for spike detection (mV)
            refractory_period: Minimum time between consecutive spikes (ms)
            root_finder: Optional custom root finder (default: Newton)
        """
        self.model = model
        self.threshold = threshold
        self.refractory_period = refractory_period
        
        # Default root finder if not provided
        if root_finder is None:
            self.root_finder = optx.Newton(
                rtol=model.config.rtol,
                atol=model.config.atol,
                norm=optx.rms_norm
            )
        else:
            self.root_finder = root_finder
    
    def _create_spike_event(self, direction: bool = True) -> diffrax.Event:
        """Create event condition for spike detection.
        
        Args:
            direction: True for upcrossing (default), False for downcrossing
            
        Returns:
            Diffrax Event object
        """
        def cond_fn(t, y, args, **kwargs):
            """Returns V - threshold. Zero crossing = threshold crossing."""
            V = y[0]  # V is at index 0
            return V - self.threshold
        
        return diffrax.Event(
            cond_fn=cond_fn,
            root_finder=self.root_finder,
            direction=direction
        )
    
    def _create_terms(self) -> diffrax.MultiTerm:
        """Create IMEX terms for the solver."""
        explicit_term = diffrax.ODETerm(self.model.explicit_vector_field)
        implicit_term = diffrax.ODETerm(self.model.implicit_vector_field)
        return diffrax.MultiTerm(explicit_term, implicit_term)
    
    def detect_first_spike(
        self,
        y0: Optional[jax.Array] = None,
        t0: Optional[float] = None,
        t1: Optional[float] = None,
        save_trajectory: bool = True
    ) -> Tuple[SimulationSolution, float]:
        """Detect the first spike with precise timing.
        
        Uses Diffrax's event system to stop at the exact moment the
        voltage crosses upward through the threshold.
        
        Args:
            y0: Initial state. If None, uses default initial conditions.
            t0: Start time. If None, uses model.config.t0.
            t1: End time. If None, uses model.config.t1.
            save_trajectory: If True, saves solution trajectory up to spike.
            
        Returns:
            Tuple of (solution, spike_time) where spike_time is the precise
            time of threshold crossing. If no spike detected, spike_time = inf.
        """
        cfg = self.model.config
        t0 = t0 if t0 is not None else cfg.t0
        t1 = t1 if t1 is not None else cfg.t1
        
        if y0 is None:
            y0 = StateHelper.default_initial_state(cfg.I_start)
        
        # Create event and terms
        event = self._create_spike_event(direction=True)
        terms = self._create_terms()
        
        # Setup saveat
        if save_trajectory:
            saveat = diffrax.SaveAt(ts=jnp.linspace(t0, t1, 1000))
        else:
            saveat = diffrax.SaveAt(t1=True)
        
        # Solve with event
        try:
            solution = diffrax.diffeqsolve(
                terms=terms,
                solver=diffrax.KenCarp5(),
                t0=t0,
                t1=t1,
                dt0=0.1,
                y0=y0,
                event=event,
                saveat=saveat,
                stepsize_controller=diffrax.PIDController(
                    rtol=cfg.rtol,
                    atol=cfg.atol,
                ),
                max_steps=10_000_000,
            )
            
            # Extract precise spike time (last time point is the event)
            spike_time = float(solution.ts[-1])
            
            # Check if we actually hit a spike or just reached t1
            if spike_time >= t1 - 1e-6:
                spike_time = float('inf')
            
        except Exception as e:
            # No event triggered
            spike_time = float('inf')
            # Return empty solution
            solution = diffrax.Solution(
                ts=jnp.array([t0]),
                ys=jnp.array([y0]),
                stats={},
            )
        
        # Compute I_inj at save points
        if hasattr(solution, 'ts') and len(solution.ts) > 0:
            I_inj = jax.vmap(lambda t: self.model._compute_injected_current(t))(solution.ts)
        else:
            I_inj = jnp.array([])
        
        sim_solution = SimulationSolution(
            ts=solution.ts if hasattr(solution, 'ts') else jnp.array([t0]),
            ys=solution.ys if hasattr(solution, 'ys') else jnp.array([y0]),
            I_inj=I_inj,
            t0=t0,
            t1=spike_time if spike_time != float('inf') else t1,
            solver_stats=solution.stats if hasattr(solution, 'stats') else {}
        )
        
        return sim_solution, spike_time
    
    def detect_all_spikes(
        self,
        y0: Optional[jax.Array] = None,
        t0: Optional[float] = None,
        t1: Optional[float] = None,
        max_spikes: int = 100
    ) -> Tuple[List[float], SimulationSolution]:
        """Detect all spikes using sequential event-based solves.
        
        This runs multiple solves, each stopping at the next spike,
        then continuing from that point.
        
        Args:
            y0: Initial state. If None, uses default initial conditions.
            t0: Start time. If None, uses model.config.t0.
            t1: End time. If None, uses model.config.t1.
            max_spikes: Maximum number of spikes to detect.
            
        Returns:
            Tuple of (spike_times, final_solution) where spike_times is a list
            of precise spike times and final_solution contains the full trajectory.
        """
        cfg = self.model.config
        t0 = t0 if t0 is not None else cfg.t0
        t1 = t1 if t1 is not None else cfg.t1
        
        if y0 is None:
            y0 = StateHelper.default_initial_state(cfg.I_start)
        
        spike_times = []
        all_ts = [jnp.array([t0])]
        all_ys = [jnp.array([y0])]
        
        y_current = y0
        t_current = t0
        
        for i in range(max_spikes):
            if t_current >= t1:
                break
            
            # Detect next spike
            sol, spike_t = self.detect_first_spike(
                y0=y_current,
                t0=t_current,
                t1=t1,
                save_trajectory=True
            )
            
            # Check if we found a spike
            if spike_t == float('inf') or spike_t >= t1:
                break
            
            # Record spike
            spike_times.append(spike_t)
            
            # Store trajectory (excluding last point to avoid duplication)
            if len(sol.ts) > 1:
                all_ts.append(sol.ts[:-1])
                all_ys.append(sol.ys[:-1])
            
            # Continue from after refractory period
            t_current = spike_t + self.refractory_period
            
            # Interpolate state at new starting time
            if len(sol.ts) > 1:
                # Simple linear interpolation for state
                y_current = self._interpolate_state(sol, t_current)
            else:
                y_current = sol.get_final_state()
        
        # Combine all trajectory segments
        if len(all_ts) > 1:
            combined_ts = jnp.concatenate(all_ts[1:] + [jnp.array([t_current])])
            combined_ys = jnp.concatenate(all_ys[1:] + [y_current[jnp.newaxis, :]])
        else:
            combined_ts = jnp.array([t0, t_current])
            combined_ys = jnp.array([y0, y_current])
        
        # Compute I_inj
        I_inj = jax.vmap(lambda t: self.model._compute_injected_current(t))(combined_ts)
        
        final_solution = SimulationSolution(
            ts=combined_ts,
            ys=combined_ys,
            I_inj=I_inj,
            t0=t0,
            t1=t_current,
        )
        
        return spike_times, final_solution
    
    def _interpolate_state(
        self,
        solution: SimulationSolution,
        t_target: float
    ) -> jax.Array:
        """Interpolate state at target time.
        
        Uses simple linear interpolation between time points.
        
        Args:
            solution: SimulationSolution with trajectory
            t_target: Target time for interpolation
            
        Returns:
            Interpolated state vector at t_target
        """
        ts = solution.ts
        ys = solution.ys
        
        # Find surrounding time points
        idx = jnp.searchsorted(ts, t_target)
        
        if idx == 0:
            return ys[0]
        elif idx >= len(ts):
            return ys[-1]
        
        # Linear interpolation
        t0, t1 = ts[idx-1], ts[idx]
        y0, y1 = ys[idx-1], ys[idx]
        
        if t1 == t0:
            return y0
        
        alpha = (t_target - t0) / (t1 - t0)
        return y0 + alpha * (y1 - y0)


class EnhancedSimulator:
    """Extended simulator with event-based spike detection capabilities.
    
    This wraps the standard Simulator with additional methods for
    precise spike timing detection using events.
    
    Example:
        >>> model = NeuronModel()
        >>> sim = EnhancedSimulator(model)
        >>> 
        >>> # Standard solve
        >>> sol = sim.solve()
        >>> 
        >>> # Event-based first spike detection
        >>> spike_sol, spike_time = sim.detect_first_spike()
    """
    
    def __init__(self, model: NeuronModel, jit_compile: bool = True):
        """Initialize enhanced simulator.
        
        Args:
            model: NeuronModel instance
            jit_compile: Whether to JIT-compile solve functions
        """
        self.model = model
        self.jit_compile = jit_compile
        self._detector = None
    
    def _get_detector(self, threshold: float = -20.0) -> EventSpikeDetector:
        """Get or create spike detector with specified threshold."""
        if self._detector is None or self._detector.threshold != threshold:
            self._detector = EventSpikeDetector(
                self.model,
                threshold=threshold,
                refractory_period=2.0
            )
        return self._detector
    
    def detect_first_spike(
        self,
        threshold: float = -20.0,
        y0: Optional[jax.Array] = None,
        **kwargs
    ) -> Tuple[SimulationSolution, float]:
        """Detect first spike with precise timing.
        
        Args:
            threshold: Voltage threshold for spike detection
            y0: Initial state (optional)
            **kwargs: Additional arguments passed to detector
            
        Returns:
            Tuple of (solution, spike_time)
        """
        detector = self._get_detector(threshold)
        return detector.detect_first_spike(y0=y0, **kwargs)
    
    def detect_all_spikes(
        self,
        threshold: float = -20.0,
        max_spikes: int = 100,
        y0: Optional[jax.Array] = None,
    ) -> Tuple[List[float], SimulationSolution]:
        """Detect all spikes with precise timing.
        
        Args:
            threshold: Voltage threshold for spike detection
            max_spikes: Maximum number of spikes to detect
            y0: Initial state (optional)
            
        Returns:
            Tuple of (spike_times, solution)
        """
        detector = self._get_detector(threshold)
        return detector.detect_all_spikes(y0=y0, max_spikes=max_spikes)
    
    def compare_detection_methods(
        self,
        threshold: float = -20.0,
        y0: Optional[jax.Array] = None
    ) -> dict:
        """Compare event-based vs post-processing spike detection.
        
        This is useful for validating the event-based approach and
        understanding timing differences.
        
        Args:
            threshold: Voltage threshold for spike detection
            y0: Initial state (optional)
            
        Returns:
            Dictionary with comparison results
        """
        from .simulator import Simulator
        
        # Run standard simulation
        standard_sim = Simulator(self.model, jit_compile=self.jit_compile)
        standard_sol = standard_sim.solve(y0=y0)
        
        # Post-processing detection
        pp_times, pp_voltages = standard_sol.detect_spikes(threshold=threshold)
        
        # Event-based detection
        detector = self._get_detector(threshold)
        event_times, event_sol = detector.detect_all_spikes(
            y0=y0,
            max_spikes=len(pp_times) + 5  # Try to find more if possible
        )
        
        # Compare
        results = {
            'post_processing': {
                'spike_times': pp_times.tolist() if hasattr(pp_times, 'tolist') else list(pp_times),
                'spike_voltages': pp_voltages.tolist() if hasattr(pp_voltages, 'tolist') else list(pp_voltages),
                'n_spikes': len(pp_times),
                'method': 'local_maxima_above_threshold',
                'temporal_resolution': 'dt_log',
            },
            'event_based': {
                'spike_times': event_times,
                'n_spikes': len(event_times),
                'method': 'root_finding_threshold_crossing',
                'temporal_resolution': 'exact',
            },
            'comparison': {
                'n_spikes_pp': len(pp_times),
                'n_spikes_event': len(event_times),
                'time_differences': [],
            }
        }
        
        # Compute time differences for matched spikes
        for i, (pp_t, ev_t) in enumerate(zip(pp_times[:len(event_times)], event_times)):
            diff = abs(float(pp_t) - ev_t)
            results['comparison']['time_differences'].append({
                'spike_index': i,
                'pp_time': float(pp_t),
                'event_time': ev_t,
                'difference_ms': diff
            })
        
        return results


def demo_event_detection():
    """Demonstrate event-based spike detection."""
    print("=" * 60)
    print("Event-Based Spike Detection Demo")
    print("=" * 60)
    
    # Create model
    from . import NeuronModel, SimulationConfig
    
    config = SimulationConfig(
        t0=0.0,
        t1=500.0,
        dt_log=0.5,
        I_start=0.0,
        I_end=8.0,
    )
    model = NeuronModel(config=config)
    
    # Create enhanced simulator
    sim = EnhancedSimulator(model)
    
    # Compare detection methods
    print("\nComparing detection methods...")
    comparison = sim.compare_detection_methods(threshold=-20.0)
    
    print(f"\nPost-processing detection:")
    print(f"  Spikes found: {comparison['post_processing']['n_spikes']}")
    if comparison['post_processing']['n_spikes'] > 0:
        print(f"  First spike: {comparison['post_processing']['spike_times'][0]:.3f} ms")
    
    print(f"\nEvent-based detection:")
    print(f"  Spikes found: {comparison['event_based']['n_spikes']}")
    if comparison['event_based']['n_spikes'] > 0:
        print(f"  First spike: {comparison['event_based']['spike_times'][0]:.6f} ms")
    
    print(f"\nTiming differences (first few spikes):")
    for diff in comparison['comparison']['time_differences'][:5]:
        print(f"  Spike {diff['spike_index']}: "
              f"PP={diff['pp_time']:.3f} ms, "
              f"Event={diff['event_time']:.6f} ms, "
              f"Diff={diff['difference_ms']:.6f} ms")
    
    print("\n" + "=" * 60)
    
    return comparison


if __name__ == "__main__":
    demo_event_detection()
