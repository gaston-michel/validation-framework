import numpy as np
from src.channel import add_noise, apply_bandwidth_limit, apply_jitter

def test_add_noise():
    """Verify that adding noise creates a noisy signal with expected variance."""
    # Constant signal at 1.0 V (power = 1.0)
    waveform = np.ones(10000, dtype=float)
    snr_db = 20.0
    
    noisy = add_noise(waveform, snr_db)
    
    # Noise added = noisy - waveform
    noise = noisy - waveform
    
    # Expected noise power = P_signal / (10^(SNR/10)) = 1.0 / 100 = 0.01
    measured_noise_power = np.var(noise)
    
    # Statistical bounds check: 20dB SNR should yield noise power around 0.01
    assert 0.008 < measured_noise_power < 0.012

def test_apply_bandwidth_limit():
    """Verify that a low-pass filter rounds and attenuates sharp edges."""
    samples_per_symbol = 16
    # Alternating bits creating high-frequency square wave
    bits = np.array([1, 0, 1, 0, 1, 0], dtype=np.int8)
    waveform = np.repeat(np.where(bits == 1, 1.0, 0.0), samples_per_symbol)
    
    # Deep filtering: cutoff at 0.1x Baud (heavy ISI)
    filtered = apply_bandwidth_limit(waveform, cutoff_freq_ratio=0.1, samples_per_symbol=samples_per_symbol)
    
    # The peaks of the filtered signal should be rounded/attenuated
    # Perfect square waves hit 1.0V and 0.0V. Filtered should never reach full swing.
    assert np.max(filtered) < 0.95
    # Skip the first symbol's startup transient to check the steady-state valley
    assert np.min(filtered[samples_per_symbol:]) > 0.05
    assert len(filtered) == len(waveform)

def test_apply_jitter_constant():
    """Verify that timing jitter does not affect a flat constant signal."""
    waveform = np.ones(100, dtype=float) * 0.7
    jittered = apply_jitter(waveform, jitter_rms_ui=0.2, samples_per_symbol=16, seed=33)
    
    # Constant flat signal should remain flat (all 0.7s)
    np.testing.assert_allclose(jittered, waveform, rtol=1e-5)
