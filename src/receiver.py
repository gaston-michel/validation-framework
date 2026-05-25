import numpy as np

def find_zero_crossings(waveform, threshold=0.5):
    """
    Finds the exact sub-sample indices where the waveform crosses the threshold voltage.
    Uses linear interpolation between adjacent samples.

    Parameters:
        waveform: 1D array representing the continuous-time signal.
        threshold: Decision threshold voltage (typically 0.5V for 0-1V swing).

    Returns:
        numpy.ndarray: Array of sub-sample indices where the waveform crosses the threshold.
    """
    crossings = []
    for i in range(len(waveform) - 1):
        v1 = waveform[i]
        v2 = waveform[i+1]
        
        # Check if threshold is crossed between i and i+1
        if (v1 < threshold <= v2) or (v1 > threshold >= v2):
            if v2 != v1:
                # Linear interpolation for sub-sample crossing time
                fraction = (threshold - v1) / (v2 - v1)
                t_cross = float(i) + fraction
                crossings.append(t_cross)
    return np.array(crossings)

def clock_recovery_cdr(waveform, samples_per_symbol=16, threshold=0.5, loop_gain=0.1):
    """
    Reconstructs the sampling clock using a first-order Phase-Locked Loop (PLL)
    Clock and Data Recovery (CDR) loop.
    
    Parameters:
        waveform: 1D analog signal array.
        samples_per_symbol: Nominal samples per UI.
        threshold: Decision threshold voltage (typically 0.5V for 0-1V swing).
        loop_gain: PLL feedback gain (smaller = more jitter filtering, slower tracking).
        
    Returns:
        sampling_indices: Array of integer sample indices where decision sampling should occur.
        recovered_phases: History of the CDR clock phase offset.
    """
    n_samples = len(waveform)
    total_bits = n_samples // samples_per_symbol
    
    sampling_indices = []
    recovered_phases = []
    
    # Reconstruct crossings
    crossings = find_zero_crossings(waveform, threshold)
    
    # Initialize clock phase using the first transition crossing (calibration phase / receiver training).
    # This automatically tracks arbitrary channel group delays.
    if len(crossings) > 0:
        first_crossing = crossings[0]
        # Optimal sampling point is 0.5 UI (half symbol) after the transition
        current_phase = (first_crossing + samples_per_symbol / 2.0) % samples_per_symbol
    else:
        current_phase = samples_per_symbol / 2.0
        
    crossing_idx = 0
    
    for b in range(total_bits):
        # Calculate sampling time for current symbol
        nominal_center = b * samples_per_symbol + current_phase
        sample_time = int(np.round(nominal_center))
        
        # Clamp sample_time to actual waveform boundaries
        sample_time = max(0, min(sample_time, n_samples - 1))
        sampling_indices.append(sample_time)
        recovered_phases.append(current_phase)
        
        # Transition boundary (expected edge) is 0.5 UI before sampling center
        expected_boundary = nominal_center - samples_per_symbol / 2.0
        
        # Search window is +/- 0.4 UI around the expected transition edge
        window_start = expected_boundary - 0.4 * samples_per_symbol
        window_end = expected_boundary + 0.4 * samples_per_symbol
        
        # Find the first crossing that falls in the search window
        while crossing_idx < len(crossings) and crossings[crossing_idx] < window_start:
            crossing_idx += 1
            
        if crossing_idx < len(crossings) and crossings[crossing_idx] <= window_end:
            # Timing phase error = (actual crossing time) - (expected boundary)
            phase_error = crossings[crossing_idx] - expected_boundary
            
            # Update the clock phase (negative feedback)
            current_phase += loop_gain * phase_error
            
            # Keep phase offset within [0, samples_per_symbol) using modulo wrap-around
            current_phase = current_phase % samples_per_symbol
            
            crossing_idx += 1
            
    return np.array(sampling_indices, dtype=int), np.array(recovered_phases)

def sample_waveform(waveform, sampling_indices, threshold=0.5):
    """
    Samples the continuous-time waveform at the specified sampling clock indices
    and performs threshold decision logic to recover the digital bits.

    Parameters:
        waveform: 1D array representing the continuous-time signal.
        sampling_indices: Array of integer sample indices where decision sampling should occur.
        threshold: Decision threshold voltage (typically 0.5V for 0-1V swing).

    Returns:
        recovered_bits: Array of recovered digital bits (0s and 1s).
        sampled_voltages: Array of sampled voltage values before threshold decision.
    """
    sampled_voltages = waveform[sampling_indices]
    recovered_bits = np.where(sampled_voltages >= threshold, 1, 0).astype(np.int8)
    return recovered_bits, sampled_voltages
