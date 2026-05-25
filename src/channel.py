import numpy as np
from scipy.signal import butter, lfilter
from scipy.interpolate import interp1d

def apply_bandwidth_limit(waveform, cutoff_freq_ratio=0.5, samples_per_symbol=16):
    """
    Simulates high-frequency channel attenuation (Inter-Symbol Interference - ISI)
    using a low-pass Butterworth filter.
    
    Parameters:
        waveform: 1D array representing the continuous-time signal.
        cutoff_freq_ratio: Cutoff frequency relative to the Baud rate.
                           e.g., 0.5 means cutoff is at 0.5 * Baud rate (Nyquist).
                           If `None`, no filtering is applied.
        samples_per_symbol: Number of samples per symbol.

    Returns:
        numpy.ndarray: Filtered waveform with bandwidth limitation applied.
    """
    if cutoff_freq_ratio is None:
        return waveform.copy()
        
    # Sampling frequency is samples_per_symbol * Baud.
    # The Nyquist frequency of the simulation is (samples_per_symbol * Baud) / 2.
    # Therefore, the normalized cutoff frequency Wn = cutoff_freq / Nyquist
    # Wn = (cutoff_freq_ratio * Baud) / (samples_per_symbol * Baud / 2)
    # Wn = 2 * cutoff_freq_ratio / samples_per_symbol
    wn = 2.0 * cutoff_freq_ratio / samples_per_symbol
    
    # Ensure Wn is in the valid open interval (0, 1)
    wn = max(0.001, min(wn, 0.999))
    
    # Create a 2nd-order low-pass Butterworth filter
    b, a = butter(N=2, Wn=wn, btype='low')
    
    # Filter the signal
    filtered_waveform = lfilter(b, a, waveform)
    return filtered_waveform

def add_noise(waveform, snr_db):
    """
    Adds Additive White Gaussian Noise (AWGN) to the waveform based on a target SNR (dB).
    
    Parameters:
        waveform: 1D array representing the continuous-time signal.
        snr_db: Target Signal-to-Noise Ratio in dB.
                If `None` or >= 100.0, no noise is added.

    Returns:
        numpy.ndarray: Signal with AWGN added.
    """
    if snr_db is None or snr_db >= 100.0:
        return waveform.copy()
        
    # Calculate average signal power (P_signal = E[V^2])
    sig_power = np.mean(waveform ** 2)
    
    # Calculate required noise power: P_noise = P_signal / (10^(SNR_db / 10))
    noise_power = sig_power / (10 ** (snr_db / 10.0))
    
    # Noise standard deviation (RMS voltage)
    sigma_noise = np.sqrt(noise_power)
    
    # Generate Gaussian white noise
    noise = np.random.normal(loc=0.0, scale=sigma_noise, size=len(waveform))
    
    # Add noise to signal
    return waveform + noise

def apply_jitter(waveform, jitter_rms_ui=0.05, samples_per_symbol=16, seed=42):
    """
    Simulates clock phase/timing jitter by resampling the waveform at perturbed timing intervals.
    Uses linear interpolation to map the original waveform to the jittered timeline.
    
    Parameters:
        waveform: 1D array representing the continuous-time signal.
        jitter_rms_ui: Root-Mean-Square (RMS) jitter in Unit Intervals (UI).
                       e.g., 0.05 UI jitter on a 16 samples/symbol system is 0.8 samples RMS.
                       If `None` or <= 0.0, no jitter is added.
        samples_per_symbol: Number of samples per symbol.
        seed: Random seed for reproducibility.

    Returns:
        numpy.ndarray: Signal with timing jitter applied.
    """
    if jitter_rms_ui is None or jitter_rms_ui <= 0.0:
        return waveform.copy()
        
    np.random.seed(seed)
    
    # Jitter standard deviation in sample index domain
    jitter_std_samples = jitter_rms_ui * samples_per_symbol
    
    # Original time indices: 0, 1, 2, ..., N-1
    n_samples = len(waveform)
    t_ideal = np.arange(n_samples, dtype=float)
    
    # For simplicity, we simulate timing phase noise (jitter) as independent 
    # high-frequency white jitter, which represents uncorrelated phase noise 
    # at the sampling node. A more complex simulation could combine a random 
    # walk (accumulating jitter/wander) with this white noise.
    t_perturbed = t_ideal + np.random.normal(loc=0.0, scale=jitter_std_samples, size=n_samples)
    
    # Ensure timing remains monotonic and doesn't exceed signal boundaries
    t_perturbed = np.clip(t_perturbed, 0, n_samples - 1)
    t_perturbed = np.sort(t_perturbed)  # Keep chronological order
    
    # Interpolate the original signal at the perturbed times to simulate sampling timing errors
    interp_func = interp1d(t_ideal, waveform, kind='linear', fill_value='extrapolate')
    jittered_waveform = interp_func(t_perturbed)
    
    return jittered_waveform
