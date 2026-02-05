"""Structured solution objects for simulation results."""

from dataclasses import dataclass
from typing import Optional, Tuple

import jax.numpy as jnp
from jaxtyping import Array


@dataclass
class SimulationSolution:
    """Structured solution from a single simulation run.

    This provides a clean interface to simulation results with named accessors
    for each component of the solution.

    Attributes:
        ts: Time points (ms)
        ys: State vectors at each time point (n_times × 17)
        I_inj: Injected current at each time point (μA/cm²)
        t0: Initial time
        t1: Final time
        solver_stats: Optional solver statistics
    """

    ts: Array
    ys: Array
    I_inj: Array
    t0: float
    t1: float
    solver_stats: Optional[dict] = None

    @property
    def n_times(self) -> int:
        """Number of time points in solution."""
        return len(self.ts)

    @property
    def V(self) -> Array:
        """Membrane potential time series (mV)."""
        return self.ys[:, 0]

    @property
    def Na_states(self) -> Array:
        """Sodium channel states (n_times × 12)."""
        return self.ys[:, 1:13]

    @property
    def O_Na(self) -> Array:
        """Sodium channel open state probability."""
        return self.ys[:, 11]  # Index 10 in Na block, so 1+10=11

    @property
    def m_Kdr(self) -> Array:
        """Delayed rectifier activation."""
        return self.ys[:, 13]

    @property
    def h_Ca(self) -> Array:
        """Calcium channel inactivation."""
        return self.ys[:, 14]

    @property
    def Ca_in(self) -> Array:
        """Intracellular calcium concentration."""
        return self.ys[:, 15]

    @property
    def m_M(self) -> Array:
        """M-current activation."""
        return self.ys[:, 16]

    def get_final_state(self) -> Array:
        """Get the final state vector (useful for continuation)."""
        return self.ys[-1, :]

    def get_time_window(self, t_start: float, t_end: float) -> "SimulationSolution":
        """Extract a time window from the solution.

        Args:
            t_start: Start time (inclusive)
            t_end: End time (inclusive)

        Returns:
            New SimulationSolution with only the specified time window
        """
        mask = (self.ts >= t_start) & (self.ts <= t_end)
        return SimulationSolution(
            ts=self.ts[mask],
            ys=self.ys[mask, :],
            I_inj=self.I_inj[mask],
            t0=t_start,
            t1=t_end,
            solver_stats=self.solver_stats,
        )

    def detect_spikes(
        self, threshold: float = -20.0, min_peak_distance: Optional[int] = None
    ) -> Tuple[Array, Array]:
        """Detect action potential spikes.

        Uses local maxima above threshold criterion.

        Args:
            threshold: Voltage threshold for spike detection (mV)
            min_peak_distance: Minimum samples between peaks (optional)

        Returns:
            Tuple of (spike_times, spike_voltages)
        """
        V = self.V

        # Find local maxima
        is_max = (V[1:-1] > V[:-2]) & (V[1:-1] > V[2:])
        peak_indices = jnp.where(is_max)[0] + 1

        # Filter by threshold
        valid_peaks = V[peak_indices] > threshold
        peak_indices = peak_indices[valid_peaks]

        # Apply minimum distance if specified
        if min_peak_distance is not None and len(peak_indices) > 0:
            # Simple distance filtering
            filtered_indices = [peak_indices[0]]
            for idx in peak_indices[1:]:
                if idx - filtered_indices[-1] >= min_peak_distance:
                    filtered_indices.append(idx)
            peak_indices = jnp.array(filtered_indices)

        spike_times = self.ts[peak_indices]
        spike_voltages = V[peak_indices]

        return spike_times, spike_voltages

    def compute_spike_rate(self, window_size: float = 100.0) -> Tuple[Array, Array]:
        """Compute instantaneous spike rate in sliding windows.

        Args:
            window_size: Window size in ms

        Returns:
            Tuple of (window_centers, spike_rates in Hz)
        """
        spike_times, _ = self.detect_spikes()

        if len(spike_times) == 0:
            return jnp.array([]), jnp.array([])

        # Create windows
        n_windows = int((self.t1 - self.t0) / window_size)
        window_centers = jnp.linspace(
            self.t0 + window_size / 2, self.t1 - window_size / 2, n_windows
        )

        rates = []
        for center in window_centers:
            t_start = center - window_size / 2
            t_end = center + window_size / 2
            n_spikes = jnp.sum((spike_times >= t_start) & (spike_times < t_end))
            # Convert to Hz
            rate = n_spikes / (window_size / 1000.0)
            rates.append(rate)

        return window_centers, jnp.array(rates)

    def to_dataframe(self):
        """Convert solution to pandas DataFrame (if pandas available)."""
        try:
            import pandas as pd

            data = {
                "time": self.ts,
                "V": self.V,
                "I_inj": self.I_inj,
                "O_Na": self.O_Na,
                "m_Kdr": self.m_Kdr,
                "h_Ca": self.h_Ca,
                "Ca_in": self.Ca_in,
                "m_M": self.m_M,
            }
            # Add Na channel states
            for i in range(12):
                data[f"Na_{i}"] = self.Na_states[:, i]
            return pd.DataFrame(data)
        except ImportError:
            raise ImportError("pandas required for to_dataframe()")

    def compute_windowed_extrema(
        self, dt_window: Optional[float] = None
    ) -> Tuple[Array, Array, Array]:
        """Compute Vmin and Vmax within time windows (like C++ Observer).

        This tracks the minimum and maximum voltage within each time window,
        similar to the C++ implementation's Observer functor.

        Args:
            dt_window: Window size in ms. If None, uses config.dt_log.

        Returns:
            Tuple of (window_center_times, Vmin_values, Vmax_values)
        """
        if dt_window is None:
            dt_window = self.dt_log if hasattr(self, "dt_log") else 1.0

        V = self.V
        ts = self.ts

        # Calculate number of windows
        duration = self.t1 - self.t0
        n_windows = int(duration / dt_window)

        window_centers = []
        vmin_values = []
        vmax_values = []

        for i in range(n_windows):
            t_start = self.t0 + i * dt_window
            t_end = t_start + dt_window

            # Find indices within this window
            mask = (ts >= t_start) & (ts < t_end)

            if jnp.any(mask):
                window_v = V[mask]
                window_centers.append((t_start + t_end) / 2)
                vmin_values.append(float(jnp.min(window_v)))
                vmax_values.append(float(jnp.max(window_v)))

        return (
            jnp.array(window_centers),
            jnp.array(vmin_values),
            jnp.array(vmax_values),
        )

    def compute_amplitude_series(
        self, dt_window: Optional[float] = None
    ) -> Tuple[Array, Array, Array]:
        """Compute voltage amplitude (Vmax - Vmin) per time window.

        This is the key metric for bifurcation analysis - large amplitude
        indicates spiking, small amplitude indicates resting state.

        Args:
            dt_window: Window size in ms. If None, uses config.dt_log.

        Returns:
            Tuple of (window_center_times, amplitudes, I_inj_at_window)
        """
        window_centers, vmin_vals, vmax_vals = self.compute_windowed_extrema(dt_window)
        amplitudes = vmax_vals - vmin_vals

        # Interpolate injected current to window centers
        I_at_windows = jnp.interp(window_centers, self.ts, self.I_inj)

        return window_centers, amplitudes, I_at_windows

    def get_bifurcation_amplitudes(
        self, dt_window: Optional[float] = None
    ) -> Tuple[Array, Array]:
        """Get amplitude vs injected current for bifurcation diagram.

        Args:
            dt_window: Window size in ms. If None, uses config.dt_log.

        Returns:
            Tuple of (I_inj_values, amplitude_values)
        """
        _, amplitudes, I_at_windows = self.compute_amplitude_series(dt_window)
        return I_at_windows, amplitudes

    def save(self, filepath: str, format: str = "npz"):
        """Save solution to file.

        Args:
            filepath: Path to save file
            format: Format - 'npz' (numpy) or 'h5' (hdf5, requires h5py)
        """
        if format == "npz":
            jnp.savez(
                filepath,
                ts=self.ts,
                ys=self.ys,
                I_inj=self.I_inj,
                t0=self.t0,
                t1=self.t1,
            )
        elif format == "h5":
            try:
                import h5py

                with h5py.File(filepath, "w") as f:
                    f.create_dataset("ts", data=self.ts)
                    f.create_dataset("ys", data=self.ys)
                    f.create_dataset("I_inj", data=self.I_inj)
                    f.attrs["t0"] = self.t0
                    f.attrs["t1"] = self.t1
            except ImportError:
                raise ImportError("h5py required for HDF5 format")
        else:
            raise ValueError(f"Unknown format: {format}")

    @classmethod
    def load(cls, filepath: str, format: str = "npz") -> "SimulationSolution":
        """Load solution from file."""
        if format == "npz":
            data = jnp.load(filepath)
            return cls(
                ts=data["ts"],
                ys=data["ys"],
                I_inj=data["I_inj"],
                t0=float(data["t0"]),
                t1=float(data["t1"]),
            )
        elif format == "h5":
            try:
                import h5py

                with h5py.File(filepath, "r") as f:
                    return cls(
                        ts=jnp.array(f["ts"]),
                        ys=jnp.array(f["ys"]),
                        I_inj=jnp.array(f["I_inj"]),
                        t0=f.attrs["t0"],
                        t1=f.attrs["t1"],
                    )
            except ImportError:
                raise ImportError("h5py required for HDF5 format")
        else:
            raise ValueError(f"Unknown format: {format}")


@dataclass
class HysteresisSolution:
    """Solution containing forward and backward sweeps for bifurcation analysis.

    Attributes:
        forward: Solution from forward ramp (I_start → I_end)
        backward: Solution from backward ramp (I_end → I_start)
    """

    forward: SimulationSolution
    backward: SimulationSolution

    def get_forward_amplitudes(
        self, dt_window: Optional[float] = None
    ) -> Tuple[Array, Array]:
        """Get amplitude vs current for forward sweep.

        Args:
            dt_window: Window size in ms for amplitude calculation

        Returns:
            Tuple of (I_inj_values, amplitude_values)
        """
        return self.forward.get_bifurcation_amplitudes(dt_window)

    def get_backward_amplitudes(
        self, dt_window: Optional[float] = None
    ) -> Tuple[Array, Array]:
        """Get amplitude vs current for backward sweep.

        Args:
            dt_window: Window size in ms for amplitude calculation

        Returns:
            Tuple of (I_inj_values, amplitude_values)
        """
        return self.backward.get_bifurcation_amplitudes(dt_window)

    def compute_hysteresis(
        self, dt_window: Optional[float] = None
    ) -> Tuple[Array, Array, Array]:
        """Compute amplitude difference between forward and backward sweeps.

        Uses amplitude (Vmax - Vmin) per window instead of raw voltage.
        Large amplitude = spiking, small amplitude = resting.

        Args:
            dt_window: Window size in ms for amplitude calculation

        Returns:
            Tuple of (I_common, amplitude_fwd, amplitude_bwd) interpolated to common current grid
        """
        # Get amplitude data for both sweeps
        I_fwd, amp_fwd = self.get_forward_amplitudes(dt_window)
        I_bwd, amp_bwd = self.get_backward_amplitudes(dt_window)

        # Create common current grid (use forward sweep currents)
        # Interpolate backward amplitude to forward current values
        amp_bwd_interp = jnp.interp(I_fwd, I_bwd[::-1], amp_bwd[::-1])

        return I_fwd, amp_fwd, amp_bwd_interp

    def detect_bistability(
        self, threshold: float = 5.0, dt_window: Optional[float] = None
    ) -> bool:
        """Detect if system shows bistability using amplitude hysteresis.

        Bistability is detected when the amplitude vs current curves for
        forward and backward sweeps diverge, indicating different stable
        states (resting vs spiking) at the same current.

        Args:
            threshold: Minimum amplitude difference (mV) to consider bistable
            dt_window: Window size in ms for amplitude calculation

        Returns:
            True if bistability detected
        """
        I_common, amp_fwd, amp_bwd = self.compute_hysteresis(dt_window)
        hysteresis = jnp.abs(amp_fwd - amp_bwd)
        return jnp.max(hysteresis) > threshold

    def get_hysteresis_magnitude(self, dt_window: Optional[float] = None) -> float:
        """Get maximum amplitude difference between forward and backward sweeps.

        Args:
            dt_window: Window size in ms for amplitude calculation

        Returns:
            Maximum hysteresis magnitude in mV
        """
        I_common, amp_fwd, amp_bwd = self.compute_hysteresis(dt_window)
        return float(jnp.max(jnp.abs(amp_fwd - amp_bwd)))
