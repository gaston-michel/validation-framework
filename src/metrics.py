import numpy as np
from src.receiver import find_zero_crossings

def calculate_ber(tx_bits, rx_bits, max_delay=30):
    """
    Aligns the transmitted and received bitstreams using cross-correlation-like search
    to account for channel and clock recovery propagation delay, then computes the Bit Error Rate (BER).
    
    Parameters:
        tx_bits: 1D array of original transmitted bits.
        rx_bits: 1D array of recovered received bits.
        max_delay: Maximum bit shift to search for alignment.
        
    Returns:
        ber: Bit Error Rate (float).
        num_errors: Count of bit discrepancies.
        aligned_rx: Aligned received bits array.
        optimal_shift: The shift offset applied to rx_bits.
    """
    # Ensure they are numpy arrays
    tx_bits = np.array(tx_bits, dtype=np.int8)
    rx_bits = np.array(rx_bits, dtype=np.int8)
    
    n_tx = len(tx_bits)
    n_rx = len(rx_bits)
    n_compare = min(n_tx, n_rx) - max_delay
    
    if n_compare <= 0:
        raise ValueError("Bitstreams are too short relative to max_delay for alignment.")
        
    best_errors = len(tx_bits)
    optimal_shift = 0
    
    # Slide rx_bits relative to tx_bits to find minimum error count
    for shift in range(max_delay + 1):
        # We test if rx_bits is delayed (shifted right) relative to tx_bits
        # tx_bits: [b0, b1, b2, b3, ...]
        # rx_bits: [d,  d,  b0, b1, ...] where d is garbage/delay
        errors = np.sum(tx_bits[:n_compare] != rx_bits[shift:shift + n_compare])
        if errors < best_errors:
            best_errors = errors
            optimal_shift = shift
            
    # Align and slice
    aligned_rx = rx_bits[optimal_shift:optimal_shift + n_compare]
    aligned_tx = tx_bits[:n_compare]
    
    num_errors = int(np.sum(aligned_tx != aligned_rx))
    ber = float(num_errors) / n_compare if n_compare > 0 else 1.0
    
    return ber, num_errors, aligned_rx, optimal_shift

def measure_eye(waveform, samples_per_symbol=16, threshold=0.5, skip_initial_bits=50, sampling_indices=None, cdr_phases=None):
    """
    Performs high-fidelity statistical measurements on the continuous-time waveform
    to calculate Eye Height, Eye Width, Signal-to-Noise Ratio (SNR), and Jitter RMS.
    
    Skips the initial settling/lock period of the filter and CDR loop.
    If sampling_indices and cdr_phases are provided, performs "CDR-aligned" vertical and horizontal 
    characterization, compensating for channel propagation delays and timing drift.

    Parameters:
        waveform: 1D array representing the continuous-time signal.
        samples_per_symbol: Number of samples per symbol.
        threshold: Decision threshold voltage (typically 0.5V for 0-1V swing).
        skip_initial_bits: Number of initial bits to skip for settling.
        sampling_indices: Optional 1D array of recovered receiver CDR sampling indices.
        cdr_phases: Optional 1D array of recovered receiver CDR clock phases.

    Returns:
        eye_metrics: Dictionary containing Eye Height, Eye Width, SNR, and Jitter RMS.
    """
    n_samples = len(waveform)
    total_bits = n_samples // samples_per_symbol
    
    if total_bits <= skip_initial_bits + 10:
        skip_initial_bits = 0  # Fallback if waveform is too short
        
    # Start analysis after initial settling time
    start_sample = skip_initial_bits * samples_per_symbol
    analysis_waveform = waveform[start_sample:]
    
    num_bits_analysis = len(analysis_waveform) // samples_per_symbol
    
    # 1. Measure Eye Height (Vertical opening in UI center)
    # Look at a small central aperture (+/- 5% UI) to be robust against single-point noise
    aperture = max(1, int(0.05 * samples_per_symbol))
    
    if sampling_indices is not None:
        # CDR-aligned vertical analysis: slice centered around recovered sampling clock edges
        center_slices = []
        for i in range(num_bits_analysis):
            bit_idx = i + skip_initial_bits
            if bit_idx < len(sampling_indices):
                center_sample = sampling_indices[bit_idx]
                # Extract vertical slice around sampling edge
                slice_data = waveform[center_sample - aperture : center_sample + aperture + 1]
                # Ensure valid slice shape
                if len(slice_data) == 2 * aperture + 1:
                    center_slices.append(slice_data)
        center_slices = np.array(center_slices)
    else:
        # Fallback to Tx-triggered ideal clock centering
        eye_grid = np.zeros((num_bits_analysis, samples_per_symbol))
        for i in range(num_bits_analysis):
            eye_grid[i, :] = analysis_waveform[i * samples_per_symbol : (i + 1) * samples_per_symbol]
        center_idx = samples_per_symbol // 2
        center_slices = eye_grid[:, center_idx - aperture : center_idx + aperture + 1]
        
    # Flatten the center slice values and group into One levels and Zero levels
    center_vals = center_slices.flatten()
    ones = center_vals[center_vals >= threshold]
    zeros = center_vals[center_vals < threshold]
    
    if len(ones) > 0 and len(zeros) > 0:
        # Statistical Eye Height = min(ones) - max(zeros)
        # Using a robust 1st percentile for ones and 99th percentile for zeros to ignore single outlier spikes
        one_level = np.percentile(ones, 1.0)
        zero_level = np.percentile(zeros, 99.0)
        eye_height = max(0.0, one_level - zero_level)
        
        # Calculate Effective SNR at UI center
        mu_one = np.mean(ones)
        mu_zero = np.mean(zeros)
        sigma_one = np.std(ones)
        sigma_zero = np.std(zeros)
        
        noise_floor = (sigma_one + sigma_zero) / 2.0
        if noise_floor > 1e-6:
            snr_q = (mu_one - mu_zero) / noise_floor
            snr_db = 20.0 * np.log10(max(1e-3, snr_q))
        else:
            snr_db = 40.0
    else:
        eye_height = 0.0
        snr_db = 0.0
        
    # 3. Measure Eye Width & Jitter RMS (Horizontal timing opening at threshold)
    # Find all crossings of the entire analysis waveform
    crossings = find_zero_crossings(analysis_waveform, threshold)
    
    if len(crossings) > 2:
        # Wrap crossing times to UI boundary: modulo samples_per_symbol
        crossings_mod = crossings % samples_per_symbol
        
        if cdr_phases is not None and len(cdr_phases) > 0:
            # Shift crossings by the mean recovered clock phase to center transitions at samples_per_symbol / 2
            mean_phase = np.mean(cdr_phases[skip_initial_bits:])
            crossings_centered = (crossings_mod - mean_phase) % samples_per_symbol
        else:
            # Fallback: static shift assuming ideal boundary transition
            crossings_centered = (crossings_mod - samples_per_symbol / 2.0) % samples_per_symbol
        
        # Calculate Jitter RMS on the centered transition cluster
        transition_mean = np.mean(crossings_centered)
        jitter_rms_samples = np.std(crossings_centered)
        jitter_rms_ui = jitter_rms_samples / samples_per_symbol
        
        # Estimate robust Eye Width by assuming a standard 6-sigma timing budget:
        # Eye Width = 1.0 UI - (6 * Jitter RMS)
        eye_width = max(0.0, 1.0 - 6.0 * jitter_rms_ui)
    else:
        # If no crossings, eye is either completely open (no transitions) or completely closed
        eye_width = 1.0 if eye_height > 0.5 else 0.0
        jitter_rms_ui = 0.0
        
    return {
        "eye_height": float(eye_height),
        "eye_width": float(eye_width),
        "jitter_rms_ui": float(jitter_rms_ui),
        "snr_db": float(snr_db)
    }
