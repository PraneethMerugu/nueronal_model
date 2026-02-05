"""Gradio UI for Neuronal Model Solver.

This module provides an interactive web interface for running simulations,
visualizing results, and analyzing bifurcation behavior.
"""

import gradio as gr
import matplotlib.pyplot as plt
import numpy as np
import jax.numpy as jnp
from typing import Dict, List, Optional, Tuple
import io
import base64

from neuron_solver.model import NeuronParameters, SimulationConfig, NeuronModel
from neuron_solver.simulator import Simulator
from neuron_solver.state import StateHelper


# Parameter presets for different neuron types
NEURON_PRESETS = {
    "Default": {},
    "Regular Spiking": {
        "g_Na": 15.0,
        "g_Kdr": 2.0,
        "g_Ca": 0.01,
        "g_KCa": 0.0,
        "g_M": 0.0,
    },
    "Fast Spiking": {
        "g_Na": 20.0,
        "g_Kdr": 3.0,
        "g_Ca": 0.005,
        "g_KCa": 0.0,
        "g_M": 0.0,
        "tau_Kdr": 4.0,
    },
    "Bursting": {
        "g_Na": 15.0,
        "g_Kdr": 2.0,
        "g_Ca": 0.05,
        "g_KCa": 0.5,
        "g_M": 0.1,
    },
    "Low Threshold": {
        "g_Na": 12.0,
        "g_Kdr": 1.5,
        "g_Ca": 0.02,
        "g_L": 0.3,
        "E_L": -65.0,
    },
}


def create_model_from_params(
    g_Na: float, E_Na: float, o_off: float,
    g_Kdr: float, g_KCa: float, g_M: float, E_K: float,
    g_Ca: float, E_Ca: float, tau_Ca: float, K_d: float,
    g_L: float, E_L: float,
    tau_Kdr: float,
    V12_M: float, k_M: float, tau_M_max: float, tau_M_min: float,
    V_tau_M: float, k_tau_M: float,
    t0: float, t1: float, dt_log: float,
    I_start: float, I_end: float,
    bump_amplitude: float, bump_period: float,
    rtol: float, atol: float
) -> NeuronModel:
    """Create NeuronModel from UI parameters."""
    params = NeuronParameters(
        g_Na=g_Na, E_Na=E_Na, o_off=o_off,
        g_Kdr=g_Kdr, g_KCa=g_KCa, g_M=g_M, E_K=E_K,
        g_Ca=g_Ca, E_Ca=E_Ca, tau_Ca=tau_Ca, K_d=K_d,
        g_L=g_L, E_L=E_L,
        tau_Kdr=tau_Kdr,
        V12_M=V12_M, k_M=k_M, tau_M_max=tau_M_max, tau_M_min=tau_M_min,
        V_tau_M=V_tau_M, k_tau_M=k_tau_M,
    )
    config = SimulationConfig(
        t0=t0, t1=t1, dt_log=dt_log,
        I_start=I_start, I_end=I_end,
        bump_amplitude=bump_amplitude, bump_period=bump_period,
        rtol=rtol, atol=atol,
    )
    return NeuronModel(params=params, config=config)


def plot_voltage_trace(sol, figsize=(10, 4)):
    """Create voltage trace plot."""
    fig, ax = plt.subplots(figsize=figsize)
    ax.plot(sol.ts, sol.V, 'b-', linewidth=0.8)
    ax.set_xlabel('Time (ms)')
    ax.set_ylabel('Membrane Potential (mV)')
    ax.set_title('Voltage Trace')
    ax.grid(True, alpha=0.3)
    return fig


def plot_phase_portrait(sol, figsize=(8, 6)):
    """Create phase portrait (V vs I_inj)."""
    fig, ax = plt.subplots(figsize=figsize)
    ax.plot(sol.I_inj, sol.V, 'b-', linewidth=0.8)
    ax.set_xlabel('Injected Current (μA/cm²)')
    ax.set_ylabel('Membrane Potential (mV)')
    ax.set_title('Phase Portrait (V vs I_inj)')
    ax.grid(True, alpha=0.3)
    return fig


def plot_gating_variables(sol, figsize=(10, 8)):
    """Create gating variables subplot."""
    fig, axes = plt.subplots(3, 2, figsize=figsize)
    
    # Sodium open state
    axes[0, 0].plot(sol.ts, sol.O_Na, 'b-', linewidth=0.8)
    axes[0, 0].set_xlabel('Time (ms)')
    axes[0, 0].set_ylabel('O_Na')
    axes[0, 0].set_title('Sodium Channel Open State')
    axes[0, 0].grid(True, alpha=0.3)
    
    # Kdr activation
    axes[0, 1].plot(sol.ts, sol.m_Kdr, 'g-', linewidth=0.8)
    axes[0, 1].set_xlabel('Time (ms)')
    axes[0, 1].set_ylabel('m_Kdr')
    axes[0, 1].set_title('Delayed Rectifier Activation')
    axes[0, 1].grid(True, alpha=0.3)
    
    # Calcium inactivation
    axes[1, 0].plot(sol.ts, sol.h_Ca, 'r-', linewidth=0.8)
    axes[1, 0].set_xlabel('Time (ms)')
    axes[1, 0].set_ylabel('h_Ca')
    axes[1, 0].set_title('Calcium Channel Inactivation')
    axes[1, 0].grid(True, alpha=0.3)
    
    # Calcium concentration
    axes[1, 1].plot(sol.ts, sol.Ca_in * 1000, 'm-', linewidth=0.8)
    axes[1, 1].set_xlabel('Time (ms)')
    axes[1, 1].set_ylabel('Ca_in (μM)')
    axes[1, 1].set_title('Intracellular Calcium')
    axes[1, 1].grid(True, alpha=0.3)
    
    # M-current activation
    axes[2, 0].plot(sol.ts, sol.m_M, 'c-', linewidth=0.8)
    axes[2, 0].set_xlabel('Time (ms)')
    axes[2, 0].set_ylabel('m_M')
    axes[2, 0].set_title('M-Current Activation')
    axes[2, 0].grid(True, alpha=0.3)
    
    # Injected current
    axes[2, 1].plot(sol.ts, sol.I_inj, 'k-', linewidth=0.8)
    axes[2, 1].set_xlabel('Time (ms)')
    axes[2, 1].set_ylabel('I_inj (μA/cm²)')
    axes[2, 1].set_title('Injected Current')
    axes[2, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    return fig


def plot_spike_raster(sol, threshold=-20.0, figsize=(10, 4)):
    """Create spike raster plot."""
    fig, ax = plt.subplots(figsize=figsize)
    
    # Detect spikes
    spike_times, spike_voltages = sol.detect_spikes(threshold=threshold)
    
    # Plot voltage trace
    ax.plot(sol.ts, sol.V, 'b-', linewidth=0.5, alpha=0.5, label='Voltage')
    
    # Plot spikes
    if len(spike_times) > 0:
        ax.scatter(spike_times, spike_voltages, color='red', s=20, zorder=5, label='Spikes')
        ax.axhline(y=threshold, color='r', linestyle='--', alpha=0.5, label=f'Threshold ({threshold} mV)')
    
    ax.set_xlabel('Time (ms)')
    ax.set_ylabel('Membrane Potential (mV)')
    ax.set_title(f'Spike Detection (n={len(spike_times)} spikes)')
    ax.grid(True, alpha=0.3)
    ax.legend()
    
    return fig


def plot_sodium_states(sol, figsize=(12, 8)):
    """Plot all 12 sodium channel states."""
    fig, axes = plt.subplots(3, 4, figsize=figsize)
    axes = axes.flatten()
    
    state_names = ['C1', 'I1', 'C2', 'I2', 'C3', 'I3', 'C4', 'I4', 'C5', 'I5', 'O_Na', 'I6']
    
    for i, (ax, name) in enumerate(zip(axes, state_names)):
        ax.plot(sol.ts, sol.Na_states[:, i], linewidth=0.8)
        ax.set_xlabel('Time (ms)')
        ax.set_ylabel('Probability')
        ax.set_title(f'{name}')
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    return fig


def plot_hysteresis(hyst_sol, figsize=(12, 5)):
    """Plot hysteresis analysis with forward and backward sweeps."""
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    
    # Time series
    ax = axes[0]
    ax.plot(hyst_sol.forward.ts, hyst_sol.forward.V, 'b-', linewidth=0.8, label='Forward')
    ax.plot(hyst_sol.backward.ts + hyst_sol.forward.t1, hyst_sol.backward.V, 'r-', linewidth=0.8, label='Backward')
    ax.set_xlabel('Time (ms)')
    ax.set_ylabel('Membrane Potential (mV)')
    ax.set_title('Hysteresis: Voltage Trace')
    ax.grid(True, alpha=0.3)
    ax.legend()
    
    # Phase portrait overlay
    ax = axes[1]
    ax.plot(hyst_sol.forward.I_inj, hyst_sol.forward.V, 'b-', linewidth=0.8, label='Forward', alpha=0.7)
    ax.plot(hyst_sol.backward.I_inj, hyst_sol.backward.V, 'r-', linewidth=0.8, label='Backward', alpha=0.7)
    ax.set_xlabel('Injected Current (μA/cm²)')
    ax.set_ylabel('Membrane Potential (mV)')
    ax.set_title('Hysteresis Loop')
    ax.grid(True, alpha=0.3)
    ax.legend()
    
    plt.tight_layout()
    return fig


def fig_to_image(fig):
    """Convert matplotlib figure to PIL Image for Gradio."""
    import tempfile
    import os
    
    # Create a temporary file
    temp_file = tempfile.NamedTemporaryFile(suffix='.png', delete=False)
    temp_path = temp_file.name
    temp_file.close()
    
    # Save figure to temp file
    fig.savefig(temp_path, format='png', dpi=100, bbox_inches='tight')
    plt.close(fig)
    
    return temp_path


def run_simulation(
    # Plot selection
    plot_voltage: bool,
    plot_gating: bool,
    plot_phase: bool,
    plot_spikes: bool,
    plot_na_states: bool,
    # Essential params
    g_Na: float, g_Kdr: float, g_Ca: float,
    I_start: float, I_end: float,
    duration: float,
    # Secondary params
    g_L: float, E_L: float,
    tau_Kdr: float,
    V12_M: float, k_M: float,
    # Advanced params
    E_Na: float, o_off: float,
    g_KCa: float, g_M: float, E_K: float,
    E_Ca: float, tau_Ca: float, K_d: float,
    tau_M_max: float, tau_M_min: float,
    V_tau_M: float, k_tau_M: float,
    dt_log: float,
    bump_amplitude: float, bump_period: float,
    rtol: float, atol: float,
    progress=gr.Progress()
):
    """Run simulation with selected parameters and plots."""
    try:
        progress(0.1, desc="Creating model...")
        
        # Create model
        model = create_model_from_params(
            g_Na=g_Na, E_Na=E_Na, o_off=o_off,
            g_Kdr=g_Kdr, g_KCa=g_KCa, g_M=g_M, E_K=E_K,
            g_Ca=g_Ca, E_Ca=E_Ca, tau_Ca=tau_Ca, K_d=K_d,
            g_L=g_L, E_L=E_L,
            tau_Kdr=tau_Kdr,
            V12_M=V12_M, k_M=k_M, tau_M_max=tau_M_max, tau_M_min=tau_M_min,
            V_tau_M=V_tau_M, k_tau_M=k_tau_M,
            t0=0.0, t1=duration, dt_log=dt_log,
            I_start=I_start, I_end=I_end,
            bump_amplitude=bump_amplitude, bump_period=bump_period,
            rtol=rtol, atol=atol
        )
        
        progress(0.3, desc="Running simulation...")
        
        # Run simulation
        sim = Simulator(model, jit_compile=True)
        sol = sim.solve()
        
        progress(0.6, desc="Generating plots...")
        
        # Generate selected plots
        images = []
        
        if plot_voltage:
            fig = plot_voltage_trace(sol)
            images.append(fig_to_image(fig))
        
        if plot_phase:
            fig = plot_phase_portrait(sol)
            images.append(fig_to_image(fig))
        
        if plot_gating:
            fig = plot_gating_variables(sol)
            images.append(fig_to_image(fig))
        
        if plot_spikes:
            fig = plot_spike_raster(sol)
            images.append(fig_to_image(fig))
        
        if plot_na_states:
            fig = plot_sodium_states(sol)
            images.append(fig_to_image(fig))
        
        progress(1.0, desc="Done!")
        
        # Create results summary
        spike_times, _ = sol.detect_spikes()
        summary = f"""
        **Simulation Results:**
        - Duration: {sol.t1 - sol.t0:.1f} ms
        - Time points: {sol.n_times}
        - Spikes detected: {len(spike_times)}
        - Final V: {float(sol.V[-1]):.2f} mV
        - I range: {float(sol.I_inj[0]):.2f} - {float(sol.I_inj[-1]):.2f} μA/cm²
        """
        
        return images, summary
        
    except Exception as e:
        return [], f"Error: {str(e)}"


def run_phase_portrait_analysis(
    # Params
    g_Na: float, g_Kdr: float, g_Ca: float,
    g_L: float, E_L: float,
    tau_Kdr: float,
    V12_M: float, k_M: float,
    E_Na: float, o_off: float,
    g_KCa: float, g_M: float, E_K: float,
    E_Ca: float, tau_Ca: float, K_d: float,
    tau_M_max: float, tau_M_min: float,
    V_tau_M: float, k_tau_M: float,
    # Analysis params
    I_start: float, I_end: float,
    duration: float,
    dt_log: float,
    rtol: float, atol: float,
    progress=gr.Progress()
):
    """Run dedicated phase portrait analysis."""
    try:
        progress(0.2, desc="Running simulation...")
        
        model = create_model_from_params(
            g_Na=g_Na, E_Na=E_Na, o_off=o_off,
            g_Kdr=g_Kdr, g_KCa=g_KCa, g_M=g_M, E_K=E_K,
            g_Ca=g_Ca, E_Ca=E_Ca, tau_Ca=tau_Ca, K_d=K_d,
            g_L=g_L, E_L=E_L,
            tau_Kdr=tau_Kdr,
            V12_M=V12_M, k_M=k_M, tau_M_max=tau_M_max, tau_M_min=tau_M_min,
            V_tau_M=V_tau_M, k_tau_M=k_tau_M,
            t0=0.0, t1=duration, dt_log=dt_log,
            I_start=I_start, I_end=I_end,
            bump_amplitude=0.0, bump_period=150.0,
            rtol=rtol, atol=atol
        )
        
        sim = Simulator(model, jit_compile=True)
        sol = sim.solve()
        
        progress(0.7, desc="Creating phase portrait...")
        
        # Create detailed phase portrait
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        
        # Main phase portrait
        ax = axes[0, 0]
        scatter = ax.scatter(sol.I_inj, sol.V, c=sol.ts, cmap='viridis', s=1, alpha=0.5)
        ax.set_xlabel('Injected Current (μA/cm²)')
        ax.set_ylabel('Membrane Potential (mV)')
        ax.set_title('Phase Portrait (colored by time)')
        ax.grid(True, alpha=0.3)
        plt.colorbar(scatter, ax=ax, label='Time (ms)')
        
        # V vs time
        ax = axes[0, 1]
        ax.plot(sol.ts, sol.V, 'b-', linewidth=0.8)
        ax.set_xlabel('Time (ms)')
        ax.set_ylabel('Membrane Potential (mV)')
        ax.set_title('Voltage Trace')
        ax.grid(True, alpha=0.3)
        
        # I vs time
        ax = axes[1, 0]
        ax.plot(sol.ts, sol.I_inj, 'k-', linewidth=0.8)
        ax.set_xlabel('Time (ms)')
        ax.set_ylabel('Injected Current (μA/cm²)')
        ax.set_title('Current Protocol')
        ax.grid(True, alpha=0.3)
        
        # Spike rate
        ax = axes[1, 1]
        spike_times, _ = sol.detect_spikes()
        if len(spike_times) > 1:
            # Compute ISI and instantaneous rate
            isi = np.diff(spike_times)
            rate = 1000.0 / isi  # Hz
            ax.plot(spike_times[1:], rate, 'r.-')
            ax.set_xlabel('Time (ms)')
            ax.set_ylabel('Instantaneous Rate (Hz)')
            ax.set_title('Spike Rate')
            ax.grid(True, alpha=0.3)
        else:
            ax.text(0.5, 0.5, 'Not enough spikes', ha='center', va='center', transform=ax.transAxes)
            ax.set_title('Spike Rate')
        
        plt.tight_layout()
        
        progress(1.0, desc="Done!")
        
        return fig_to_image(fig)
        
    except Exception as e:
        return f"Error: {str(e)}"


def run_hysteresis_analysis(
    # Params
    g_Na: float, g_Kdr: float, g_Ca: float,
    g_L: float, E_L: float,
    tau_Kdr: float,
    V12_M: float, k_M: float,
    E_Na: float, o_off: float,
    g_KCa: float, g_M: float, E_K: float,
    E_Ca: float, tau_Ca: float, K_d: float,
    tau_M_max: float, tau_M_min: float,
    V_tau_M: float, k_tau_M: float,
    # Analysis params
    I_start: float, I_end: float,
    duration: float,
    dt_log: float,
    dt_window: float,  # Window size for amplitude calculation
    rtol: float, atol: float,
    progress=gr.Progress()
):
    """Run hysteresis analysis with forward and backward sweeps."""
    try:
        progress(0.2, desc="Running forward sweep...")
        
        model = create_model_from_params(
            g_Na=g_Na, E_Na=E_Na, o_off=o_off,
            g_Kdr=g_Kdr, g_KCa=g_KCa, g_M=g_M, E_K=E_K,
            g_Ca=g_Ca, E_Ca=E_Ca, tau_Ca=tau_Ca, K_d=K_d,
            g_L=g_L, E_L=E_L,
            tau_Kdr=tau_Kdr,
            V12_M=V12_M, k_M=k_M, tau_M_max=tau_M_max, tau_M_min=tau_M_min,
            V_tau_M=V_tau_M, k_tau_M=k_tau_M,
            t0=0.0, t1=duration, dt_log=dt_log,
            I_start=I_start, I_end=I_end,
            bump_amplitude=0.0, bump_period=150.0,
            rtol=rtol, atol=atol
        )
        
        sim = Simulator(model, jit_compile=True)
        hyst_sol = sim.solve_hysteresis()
        
        progress(0.7, desc="Analyzing hysteresis...")
        
        # Get amplitude data for bifurcation analysis
        I_fwd, amp_fwd = hyst_sol.get_forward_amplitudes(dt_window)
        I_bwd, amp_bwd = hyst_sol.get_backward_amplitudes(dt_window)
        
        # Create visualization with amplitude-based bifurcation diagram
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # Time series - full trace
        ax = axes[0, 0]
        total_ts = np.concatenate([hyst_sol.forward.ts, hyst_sol.backward.ts + hyst_sol.forward.t1])
        total_V = np.concatenate([hyst_sol.forward.V, hyst_sol.backward.V])
        ax.plot(total_ts, total_V, 'b-', linewidth=0.6)
        ax.axvline(x=hyst_sol.forward.t1, color='r', linestyle='--', alpha=0.5, label='Sweep switch')
        ax.set_xlabel('Time (ms)')
        ax.set_ylabel('Membrane Potential (mV)')
        ax.set_title('Full Time Series (Forward + Backward)')
        ax.grid(True, alpha=0.3)
        ax.legend()
        
        # Amplitude-based bifurcation diagram (the key plot!)
        ax = axes[0, 1]
        ax.plot(I_fwd, amp_fwd, 'b-', linewidth=2, label='Forward', marker='o', markersize=3)
        ax.plot(I_bwd, amp_bwd, 'r-', linewidth=2, label='Backward', marker='s', markersize=3)
        ax.set_xlabel('Injected Current (μA/cm²)')
        ax.set_ylabel('Voltage Amplitude (mV)')
        ax.set_title(f'Bifurcation Diagram (window={dt_window}ms)')
        ax.grid(True, alpha=0.3)
        ax.legend()
        # Add annotation explaining the plot
        ax.text(0.02, 0.98, 'Large amplitude = spiking\nSmall amplitude = resting', 
                transform=ax.transAxes, fontsize=9, verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
        # Current protocol
        ax = axes[1, 0]
        ax.plot(total_ts, np.concatenate([hyst_sol.forward.I_inj, hyst_sol.backward.I_inj]), 'k-', linewidth=0.8)
        ax.axvline(x=hyst_sol.forward.t1, color='r', linestyle='--', alpha=0.5)
        ax.set_xlabel('Time (ms)')
        ax.set_ylabel('Injected Current (μA/cm²)')
        ax.set_title('Current Protocol')
        ax.grid(True, alpha=0.3)
        
        # Amplitude hysteresis (difference plot)
        ax = axes[1, 1]
        I_common, amp_fwd_interp, amp_bwd_interp = hyst_sol.compute_hysteresis(dt_window)
        amp_diff = amp_fwd_interp - amp_bwd_interp
        ax.plot(I_common, amp_diff, 'g-', linewidth=1.5)
        ax.axhline(y=0, color='k', linestyle='--', alpha=0.3)
        ax.fill_between(I_common, 0, amp_diff, alpha=0.3, color='green')
        ax.set_xlabel('Injected Current (μA/cm²)')
        ax.set_ylabel('ΔAmplitude (Forward - Backward) (mV)')
        ax.set_title('Hysteresis Magnitude')
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        progress(1.0, desc="Done!")
        
        # Detect bistability using amplitude-based detection
        is_bistable = hyst_sol.detect_bistability(threshold=5.0, dt_window=dt_window)
        fwd_spikes = len(hyst_sol.forward.detect_spikes()[0])
        bwd_spikes = len(hyst_sol.backward.detect_spikes()[0])
        max_hysteresis = hyst_sol.get_hysteresis_magnitude(dt_window)
        
        summary = f"""
        **Hysteresis Analysis Results:**
        - **Bistability detected:** {'Yes' if is_bistable else 'No'}
        - Forward sweep spikes: {fwd_spikes}
        - Backward sweep spikes: {bwd_spikes}
        - Max amplitude hysteresis: {max_hysteresis:.2f} mV
        - Analysis window size: {dt_window} ms
        """
        
        return fig_to_image(fig), summary
        
    except Exception as e:
        return f"Error: {str(e)}", ""


def apply_preset(preset_name: str):
    """Apply parameter preset."""
    preset = NEURON_PRESETS.get(preset_name, {})
    
    # Return all parameter values (defaults for those not in preset)
    defaults = {
        "g_Na": 15.0, "E_Na": 50.0, "o_off": 0.03,
        "g_Kdr": 2.0, "g_KCa": 0.0, "g_M": 0.0, "E_K": -90.0,
        "g_Ca": 0.01, "E_Ca": 80.0, "tau_Ca": 100.0, "K_d": 0.0002,
        "g_L": 0.5, "E_L": -70.0,
        "tau_Kdr": 8.0,
        "V12_M": -44.0, "k_M": 4.3, "tau_M_max": 7.0, "tau_M_min": 0.0,
        "V_tau_M": -44.0, "k_tau_M": 25.0,
    }
    
    # Update with preset values
    defaults.update(preset)
    
    return (
        defaults["g_Na"], defaults["E_Na"], defaults["o_off"],
        defaults["g_Kdr"], defaults["g_KCa"], defaults["g_M"], defaults["E_K"],
        defaults["g_Ca"], defaults["E_Ca"], defaults["tau_Ca"], defaults["K_d"],
        defaults["g_L"], defaults["E_L"],
        defaults["tau_Kdr"],
        defaults["V12_M"], defaults["k_M"], defaults["tau_M_max"], defaults["tau_M_min"],
        defaults["V_tau_M"], defaults["k_tau_M"],
    )


def create_ui():
    """Create the Gradio UI."""
    
    with gr.Blocks(title="Neuronal Model Solver", theme=gr.themes.Soft()) as app:
        gr.Markdown("""
        # 🧠 Neuronal Model Solver
        
        Interactive simulation and analysis of a 17-dimensional neuronal excitability model 
        with 12-state sodium channel Markov chain.
        """)
        
        with gr.Tabs():
            # ==================== SIMULATION TAB ====================
            with gr.TabItem("Simulation", id=0):
                with gr.Row():
                    # Left column: Controls
                    with gr.Column(scale=1):
                        gr.Markdown("### ⚙️ Run Controls")
                        
                        with gr.Row():
                            preset_dropdown = gr.Dropdown(
                                choices=list(NEURON_PRESETS.keys()),
                                value="Default",
                                label="Parameter Preset"
                            )
                            apply_preset_btn = gr.Button("Apply Preset", variant="secondary")
                        
                        run_btn = gr.Button("🚀 Run Simulation", variant="primary", size="lg")
                        
                        with gr.Accordion("Solver Settings (IMEX KenCarp5)", open=False):
                            gr.Markdown("*Using IMEX KenCarp5 solver (A-L stable)*")
                            rtol = gr.Number(value=1e-4, label="Relative Tolerance")
                            atol = gr.Number(value=1e-6, label="Absolute Tolerance")
                            dt_log = gr.Slider(0.1, 5.0, value=1.0, step=0.1, label="Log Interval (ms)")
                            gr.Markdown("*Tip: Increase dt_log for faster runs with fewer points*")
                        
                        gr.Markdown("### 📊 Plot Selection")
                        plot_voltage = gr.Checkbox(value=True, label="Voltage Trace")
                        plot_phase = gr.Checkbox(value=True, label="Phase Portrait")
                        plot_gating = gr.Checkbox(value=False, label="Gating Variables")
                        plot_spikes = gr.Checkbox(value=True, label="Spike Raster")
                        plot_na_states = gr.Checkbox(value=False, label="Na Channel States")
                        
                        result_summary = gr.Markdown("*Click 'Run Simulation' to start*")
                    
                    # Right column: Plots
                    with gr.Column(scale=2):
                        gr.Markdown("### 📈 Results")
                        gallery = gr.Gallery(
                            label="Simulation Plots",
                            columns=2,
                            rows=2,
                            height="auto",
                            object_fit="contain"
                        )
                
                # Parameters section (collapsible)
                with gr.Accordion("🔧 Model Parameters", open=True):
                    with gr.Row():
                        # Essential parameters
                        with gr.Column():
                            gr.Markdown("**Essential Parameters**")
                            g_Na = gr.Slider(0, 30, value=15.0, step=0.5, label="g_Na (mS/cm²)")
                            g_Kdr = gr.Slider(0, 10, value=2.0, step=0.1, label="g_Kdr (mS/cm²)")
                            g_Ca = gr.Slider(0, 0.5, value=0.01, step=0.001, label="g_Ca (mS/cm²)")
                            I_start = gr.Slider(0, 20, value=0.0, step=0.1, label="I_start (μA/cm²)")
                            I_end = gr.Slider(0, 20, value=10.0, step=0.1, label="I_end (μA/cm²)")
                            duration = gr.Slider(100, 20000, value=1000, step=100, label="Duration (ms)")
                            gr.Markdown("*Default: 1000ms for fast exploration. Use 5000-10000ms for full hysteresis*")
                        
                        # Secondary parameters
                        with gr.Column():
                            gr.Markdown("**Secondary Parameters**")
                            g_L = gr.Slider(0.1, 2.0, value=0.5, step=0.05, label="g_L (mS/cm²)")
                            E_L = gr.Slider(-80, -50, value=-70.0, step=1.0, label="E_L (mV)")
                            tau_Kdr = gr.Slider(1, 20, value=8.0, step=0.5, label="tau_Kdr (ms)")
                            V12_M = gr.Slider(-60, -30, value=-44.0, step=1.0, label="V12_M (mV)")
                            k_M = gr.Slider(1, 10, value=4.3, step=0.1, label="k_M (mV)")
                        
                        # Advanced parameters
                        with gr.Column():
                            gr.Markdown("**Advanced Parameters**")
                            E_Na = gr.Slider(30, 70, value=50.0, step=1.0, label="E_Na (mV)")
                            o_off = gr.Slider(0.001, 0.1, value=0.03, step=0.001, label="o_off (ms⁻¹)")
                            g_KCa = gr.Slider(0, 2.0, value=0.0, step=0.05, label="g_KCa (mS/cm²)")
                            g_M = gr.Slider(0, 1.0, value=0.0, step=0.05, label="g_M (mS/cm²)")
                            E_K = gr.Slider(-100, -70, value=-90.0, step=1.0, label="E_K (mV)")
                    
                    with gr.Row():
                        with gr.Column():
                            E_Ca = gr.Slider(60, 100, value=80.0, step=1.0, label="E_Ca (mV)")
                            tau_Ca = gr.Slider(10, 500, value=100.0, step=10.0, label="tau_Ca (ms)")
                            K_d = gr.Slider(0.0001, 0.001, value=0.0002, step=0.0001, label="K_d (mM)")
                        
                        with gr.Column():
                            tau_M_max = gr.Slider(0, 20, value=7.0, step=0.5, label="tau_M_max (ms)")
                            tau_M_min = gr.Slider(0, 10, value=0.0, step=0.5, label="tau_M_min (ms)")
                            V_tau_M = gr.Slider(-60, -30, value=-44.0, step=1.0, label="V_tau_M (mV)")
                            k_tau_M = gr.Slider(5, 50, value=25.0, step=1.0, label="k_tau_M (mV)")
                        
                        with gr.Column():
                            bump_amplitude = gr.Slider(0, 5, value=0.0, step=0.1, label="Bump Amplitude")
                            bump_period = gr.Slider(10, 500, value=150.0, step=10.0, label="Bump Period (ms)")
                
                # Connect preset button
                preset_outputs = [
                    g_Na, E_Na, o_off,
                    g_Kdr, g_KCa, g_M, E_K,
                    g_Ca, E_Ca, tau_Ca, K_d,
                    g_L, E_L,
                    tau_Kdr,
                    V12_M, k_M, tau_M_max, tau_M_min,
                    V_tau_M, k_tau_M,
                ]
                
                apply_preset_btn.click(
                    fn=apply_preset,
                    inputs=preset_dropdown,
                    outputs=preset_outputs
                )
                
                # Connect run button
                run_inputs = [
                    plot_voltage, plot_gating, plot_phase, plot_spikes, plot_na_states,
                    g_Na, g_Kdr, g_Ca,
                    I_start, I_end, duration,
                    g_L, E_L,
                    tau_Kdr,
                    V12_M, k_M,
                    E_Na, o_off,
                    g_KCa, g_M, E_K,
                    E_Ca, tau_Ca, K_d,
                    tau_M_max, tau_M_min,
                    V_tau_M, k_tau_M,
                    dt_log,
                    bump_amplitude, bump_period,
                    rtol, atol,
                ]
                
                run_btn.click(
                    fn=run_simulation,
                    inputs=run_inputs,
                    outputs=[gallery, result_summary]
                )
            
            # ==================== PHASE PORTRAIT TAB ====================
            with gr.TabItem("Phase Portrait", id=1):
                gr.Markdown("### 🔬 Dedicated Phase Portrait Analysis")
                gr.Markdown("Analyze the bifurcation behavior with detailed phase portrait visualization.")
                
                with gr.Row():
                    with gr.Column(scale=1):
                        pp_preset = gr.Dropdown(
                            choices=list(NEURON_PRESETS.keys()),
                            value="Default",
                            label="Parameter Preset"
                        )
                        pp_apply_btn = gr.Button("Apply Preset", variant="secondary")
                        
                        gr.Markdown("**Analysis Parameters**")
                        pp_I_start = gr.Slider(0, 20, value=0.0, step=0.1, label="I_start (μA/cm²)")
                        pp_I_end = gr.Slider(0, 20, value=10.0, step=0.1, label="I_end (μA/cm²)")
                        pp_duration = gr.Slider(100, 20000, value=2000, step=100, label="Duration (ms)")
                        pp_dt_log = gr.Slider(0.1, 5.0, value=1.0, step=0.1, label="Log Interval (ms)")
                        
                        gr.Markdown("*Using IMEX KenCarp5 solver*")
                        pp_rtol = gr.Number(value=1e-4, label="Relative Tolerance")
                        pp_atol = gr.Number(value=1e-6, label="Absolute Tolerance")
                        
                        pp_run_btn = gr.Button("🔬 Run Analysis", variant="primary", size="lg")
                    
                    with gr.Column(scale=2):
                        pp_output = gr.Image(label="Phase Portrait Analysis")
                
                # PP parameters
                with gr.Accordion("Model Parameters", open=False):
                    with gr.Row():
                        with gr.Column():
                            pp_g_Na = gr.Slider(0, 30, value=15.0, step=0.5, label="g_Na")
                            pp_g_Kdr = gr.Slider(0, 10, value=2.0, step=0.1, label="g_Kdr")
                            pp_g_Ca = gr.Slider(0, 0.5, value=0.01, step=0.001, label="g_Ca")
                            pp_g_L = gr.Slider(0.1, 2.0, value=0.5, step=0.05, label="g_L")
                            pp_E_L = gr.Slider(-80, -50, value=-70.0, step=1.0, label="E_L")
                        
                        with gr.Column():
                            pp_tau_Kdr = gr.Slider(1, 20, value=8.0, step=0.5, label="tau_Kdr")
                            pp_V12_M = gr.Slider(-60, -30, value=-44.0, step=1.0, label="V12_M")
                            pp_k_M = gr.Slider(1, 10, value=4.3, step=0.1, label="k_M")
                            pp_E_Na = gr.Slider(30, 70, value=50.0, step=1.0, label="E_Na")
                            pp_o_off = gr.Slider(0.001, 0.1, value=0.03, step=0.001, label="o_off")
                        
                        with gr.Column():
                            pp_g_KCa = gr.Slider(0, 2.0, value=0.0, step=0.05, label="g_KCa")
                            pp_g_M = gr.Slider(0, 1.0, value=0.0, step=0.05, label="g_M")
                            pp_E_K = gr.Slider(-100, -70, value=-90.0, step=1.0, label="E_K")
                            pp_E_Ca = gr.Slider(60, 100, value=80.0, step=1.0, label="E_Ca")
                            pp_tau_Ca = gr.Slider(10, 500, value=100.0, step=10.0, label="tau_Ca")
                        
                        with gr.Column():
                            pp_K_d = gr.Slider(0.0001, 0.001, value=0.0002, step=0.0001, label="K_d")
                            pp_tau_M_max = gr.Slider(0, 20, value=7.0, step=0.5, label="tau_M_max")
                            pp_tau_M_min = gr.Slider(0, 10, value=0.0, step=0.5, label="tau_M_min")
                            pp_V_tau_M = gr.Slider(-60, -30, value=-44.0, step=1.0, label="V_tau_M")
                            pp_k_tau_M = gr.Slider(5, 50, value=25.0, step=1.0, label="k_tau_M")
                
                # Connect PP preset
                pp_preset_outputs = [
                    pp_g_Na, pp_E_Na, pp_o_off,
                    pp_g_Kdr, pp_g_KCa, pp_g_M, pp_E_K,
                    pp_g_Ca, pp_E_Ca, pp_tau_Ca, pp_K_d,
                    pp_g_L, pp_E_L,
                    pp_tau_Kdr,
                    pp_V12_M, pp_k_M, pp_tau_M_max, pp_tau_M_min,
                    pp_V_tau_M, pp_k_tau_M,
                ]
                
                pp_apply_btn.click(
                    fn=apply_preset,
                    inputs=pp_preset,
                    outputs=pp_preset_outputs
                )
                
                # Connect PP run
                pp_inputs = [
                    pp_g_Na, pp_g_Kdr, pp_g_Ca,
                    pp_g_L, pp_E_L,
                    pp_tau_Kdr,
                    pp_V12_M, pp_k_M,
                    pp_E_Na, pp_o_off,
                    pp_g_KCa, pp_g_M, pp_E_K,
                    pp_E_Ca, pp_tau_Ca, pp_K_d,
                    pp_tau_M_max, pp_tau_M_min,
                    pp_V_tau_M, pp_k_tau_M,
                    pp_I_start, pp_I_end, pp_duration,
                    pp_dt_log, pp_rtol, pp_atol,
                ]
                
                pp_run_btn.click(
                    fn=run_phase_portrait_analysis,
                    inputs=pp_inputs,
                    outputs=pp_output
                )
            
            # ==================== HYSTERESIS TAB ====================
            with gr.TabItem("Hysteresis", id=2):
                gr.Markdown("### 🔄 Hysteresis Analysis")
                gr.Markdown("Run forward and backward current sweeps to detect bistability and hysteresis loops.")
                
                with gr.Row():
                    with gr.Column(scale=1):
                        hyst_preset = gr.Dropdown(
                            choices=list(NEURON_PRESETS.keys()),
                            value="Default",
                            label="Parameter Preset"
                        )
                        hyst_apply_btn = gr.Button("Apply Preset", variant="secondary")
                        
                        gr.Markdown("**Analysis Parameters**")
                        hyst_I_start = gr.Slider(0, 20, value=0.0, step=0.1, label="I_start (μA/cm²)")
                        hyst_I_end = gr.Slider(0, 20, value=10.0, step=0.1, label="I_end (μA/cm²)")
                        hyst_duration = gr.Slider(100, 20000, value=5000, step=100, label="Duration (ms)")
                        hyst_dt_log = gr.Slider(0.1, 5.0, value=1.0, step=0.1, label="Log Interval (ms)")
                        hyst_dt_window = gr.Slider(0.1, 10.0, value=1.0, step=0.1, label="Amplitude Window (ms)")
                        gr.Markdown("*Smaller windows show more detail; larger windows smooth noise*")
                        
                        gr.Markdown("*Using IMEX KenCarp5 solver*")
                        hyst_rtol = gr.Number(value=1e-4, label="Relative Tolerance")
                        hyst_atol = gr.Number(value=1e-6, label="Absolute Tolerance")
                        
                        hyst_run_btn = gr.Button("🔄 Run Hysteresis Analysis", variant="primary", size="lg")
                        
                        hyst_summary = gr.Markdown("*Click 'Run' to start hysteresis analysis*")
                    
                    with gr.Column(scale=2):
                        hyst_output = gr.Image(label="Hysteresis Analysis")
                
                # Hyst parameters
                with gr.Accordion("Model Parameters", open=False):
                    with gr.Row():
                        with gr.Column():
                            hyst_g_Na = gr.Slider(0, 30, value=15.0, step=0.5, label="g_Na")
                            hyst_g_Kdr = gr.Slider(0, 10, value=2.0, step=0.1, label="g_Kdr")
                            hyst_g_Ca = gr.Slider(0, 0.5, value=0.01, step=0.001, label="g_Ca")
                            hyst_g_L = gr.Slider(0.1, 2.0, value=0.5, step=0.05, label="g_L")
                            hyst_E_L = gr.Slider(-80, -50, value=-70.0, step=1.0, label="E_L")
                        
                        with gr.Column():
                            hyst_tau_Kdr = gr.Slider(1, 20, value=8.0, step=0.5, label="tau_Kdr")
                            hyst_V12_M = gr.Slider(-60, -30, value=-44.0, step=1.0, label="V12_M")
                            hyst_k_M = gr.Slider(1, 10, value=4.3, step=0.1, label="k_M")
                            hyst_E_Na = gr.Slider(30, 70, value=50.0, step=1.0, label="E_Na")
                            hyst_o_off = gr.Slider(0.001, 0.1, value=0.03, step=0.001, label="o_off")
                        
                        with gr.Column():
                            hyst_g_KCa = gr.Slider(0, 2.0, value=0.0, step=0.05, label="g_KCa")
                            hyst_g_M = gr.Slider(0, 1.0, value=0.0, step=0.05, label="g_M")
                            hyst_E_K = gr.Slider(-100, -70, value=-90.0, step=1.0, label="E_K")
                            hyst_E_Ca = gr.Slider(60, 100, value=80.0, step=1.0, label="E_Ca")
                            hyst_tau_Ca = gr.Slider(10, 500, value=100.0, step=10.0, label="tau_Ca")
                        
                        with gr.Column():
                            hyst_K_d = gr.Slider(0.0001, 0.001, value=0.0002, step=0.0001, label="K_d")
                            hyst_tau_M_max = gr.Slider(0, 20, value=7.0, step=0.5, label="tau_M_max")
                            hyst_tau_M_min = gr.Slider(0, 10, value=0.0, step=0.5, label="tau_M_min")
                            hyst_V_tau_M = gr.Slider(-60, -30, value=-44.0, step=1.0, label="V_tau_M")
                            hyst_k_tau_M = gr.Slider(5, 50, value=25.0, step=1.0, label="k_tau_M")
                
                # Connect hyst preset
                hyst_preset_outputs = [
                    hyst_g_Na, hyst_E_Na, hyst_o_off,
                    hyst_g_Kdr, hyst_g_KCa, hyst_g_M, hyst_E_K,
                    hyst_g_Ca, hyst_E_Ca, hyst_tau_Ca, hyst_K_d,
                    hyst_g_L, hyst_E_L,
                    hyst_tau_Kdr,
                    hyst_V12_M, hyst_k_M, hyst_tau_M_max, hyst_tau_M_min,
                    hyst_V_tau_M, hyst_k_tau_M,
                ]
                
                hyst_apply_btn.click(
                    fn=apply_preset,
                    inputs=hyst_preset,
                    outputs=hyst_preset_outputs
                )
                
                # Connect hyst run
                hyst_inputs = [
                    hyst_g_Na, hyst_g_Kdr, hyst_g_Ca,
                    hyst_g_L, hyst_E_L,
                    hyst_tau_Kdr,
                    hyst_V12_M, hyst_k_M,
                    hyst_E_Na, hyst_o_off,
                    hyst_g_KCa, hyst_g_M, hyst_E_K,
                    hyst_E_Ca, hyst_tau_Ca, hyst_K_d,
                    hyst_tau_M_max, hyst_tau_M_min,
                    hyst_V_tau_M, hyst_k_tau_M,
                    hyst_I_start, hyst_I_end, hyst_duration,
                    hyst_dt_log, hyst_dt_window, hyst_rtol, hyst_atol,
                ]
                
                hyst_run_btn.click(
                    fn=run_hysteresis_analysis,
                    inputs=hyst_inputs,
                    outputs=[hyst_output, hyst_summary]
                )
    
    return app


if __name__ == "__main__":
    app = create_ui()
    app.launch(share=False)
