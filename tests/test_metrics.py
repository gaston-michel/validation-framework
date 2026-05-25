import numpy as np
from src.metrics import calculate_ber, measure_eye

def test_calculate_ber_exact():
    """Test BER calculation for identical sequences."""
    tx = np.array([1, 0, 1, 1, 0, 0, 1, 0], dtype=np.int8)
    rx = np.array([1, 0, 1, 1, 0, 0, 1, 0], dtype=np.int8)
    ber, num_errors, _, optimal_shift = calculate_ber(tx, rx, max_delay=0)
    assert ber == 0.0
    assert num_errors == 0
    assert optimal_shift == 0

def test_calculate_ber_errors():
    """Test BER calculation with errors."""
    tx = np.array([1, 0, 1, 1, 0, 0, 1, 0], dtype=np.int8)
    rx = np.array([1, 1, 1, 0, 0, 0, 1, 1], dtype=np.int8) # Errors at pos 1, 3, 7 (3 errors)
    ber, num_errors, _, optimal_shift = calculate_ber(tx, rx, max_delay=0)
    assert ber == 3.0 / 8.0
    assert num_errors == 3

def test_calculate_ber_aligned():
    """Test BER alignment when receiver bitstream is delayed."""
    tx = np.array([1, 0, 1, 1, 0, 0, 1, 0, 1, 1], dtype=np.int8)
    # Received signal is delayed by 2 bits (prefixed with garbage/0s)
    rx = np.array([0, 0, 1, 0, 1, 1, 0, 0, 1, 0, 1, 1], dtype=np.int8)
    
    # We compare min(10, 12) - max_delay = 10 - 2 = 8 bits
    ber, num_errors, _, optimal_shift = calculate_ber(tx, rx, max_delay=5)
    assert optimal_shift == 2
    assert num_errors == 0
    assert ber == 0.0

def test_measure_eye_perfect():
    """Test eye metrics calculation on a perfect noise-free square wave."""
    samples_per_symbol = 16
    bits = np.array([1, 0, 1, 0, 1, 0, 1, 0] * 20, dtype=np.int8)  # 160 bits
    
    # Generate perfect ideal waveform
    waveform = np.repeat(np.where(bits == 1, 1.0, 0.0), samples_per_symbol)
    
    eye_metrics = measure_eye(waveform, samples_per_symbol=samples_per_symbol, threshold=0.5, skip_initial_bits=5)
    
    # Perfect eye height should be exactly 1.0V (or very close)
    assert eye_metrics["eye_height"] > 0.95
    # Perfect eye width should be close to 1.0 UI
    assert eye_metrics["eye_width"] > 0.9
    # Jitter RMS should be close to 0
    assert eye_metrics["jitter_rms_ui"] < 0.01
