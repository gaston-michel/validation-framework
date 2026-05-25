import numpy as np

def generate_prbs(pattern_type="PRBS7", length=5000, seed=33):
    """
    Generates a pseudo-random binary sequence (PRBS) using a Linear Feedback Shift Register (LFSR).
    Supports PRBS7 and PRBS15, falling back to numpy random if another pattern is requested.
    
    PRBS7 polynomial: x^7 + x^6 + 1 (feedback from taps 7 and 6)
    PRBS15 polynomial: x^15 + x^14 + 1 (feedback from taps 15 and 14)

    Parameters:
    pattern_type : str, optional
        PRBS pattern to generate.
        Supported values:
            - "PRBS7"  : uses the polynomial x^7 + x^6 + 1
            - "PRBS15" : uses the polynomial x^15 + x^14 + 1
        If another value is provided, the function falls back to generating
        random bits using NumPy.

    length : int, optional
        Number of bits to generate. Default is 5000.

    seed : int, optional
        Seed used to initialize the pseudo-random number generator or LFSR
        state. For reproducible results, use the same seed value.

    Returns:
        numpy.ndarray: Array of 0s and 1s representing the generated binary sequence.
    """
    np.random.seed(seed)
    
    if pattern_type.upper() == "PRBS7":
        # 7-bit LFSR (states from 1 to 127)
        reg = seed & 0x7F
        if reg == 0:
            reg = 0x7F  # avoid all-zero state

        bits = []

        for _ in range(length):
            # Feedback bit = tap 7 ^ tap 6 (0-indexed: reg bit 6 and bit 5)
            fb = ((reg >> 6) ^ (reg >> 5)) & 1
            bits.append(reg & 1)
            reg = ((reg << 1) | fb) & 0x7F
        return np.array(bits, dtype=np.int8)
        
    elif pattern_type.upper() == "PRBS15":
        # 15-bit LFSR
        reg = seed & 0x7FFF
        if reg == 0:
            reg = 0x7FFF  # avoid all-zero state

        bits = []
        
        for _ in range(length):
            # Feedback bit = tap 15 ^ tap 14 (0-indexed: reg bit 14 and bit 13)
            fb = ((reg >> 14) ^ (reg >> 13)) & 1
            bits.append(reg & 1)
            reg = ((reg << 1) | fb) & 0x7FFF
        return np.array(bits, dtype=np.int8)
        
    else:
        # Fallback to random sequence
        return np.random.randint(0, 2, size=length, dtype=np.int8)

def bits_to_waveform(bits, samples_per_symbol=16, v_min=0.0, v_max=1.0, rise_fall_ratio=0.1):
    """
    Converts a binary sequence into a continuous-time analog voltage waveform.
    Simulates a transmitter driver with finite rise and fall times (slew rate).
    
    Parameters:
        bits: 1D array of 0s and 1s.
        samples_per_symbol: Number of analog samples representing one bit.
        v_min: Voltage representing logical '0' (V).
        v_max: Voltage representing logical '1' (V).
        rise_fall_ratio: Transition duration as a fraction of the symbol period (0.0 to 0.5).
    """
    num_bits = len(bits)
    total_samples = num_bits * samples_per_symbol
    
    # Initialize nominal ideal waveform (square waves)
    waveform = np.zeros(total_samples)
    
    # Calculate transition length in samples
    rf_samples = int(np.round(rise_fall_ratio * samples_per_symbol))
    rf_samples = max(1, min(rf_samples, samples_per_symbol // 2))  # Ensure valid transition length
    
    # Target voltage levels
    levels = np.where(bits == 1, v_max, v_min)
    
    # Generate the trapezoidal waveform
    current_val = levels[0]
    
    for i in range(num_bits):
        target_val = levels[i]
        start_idx = i * samples_per_symbol
        end_idx = (i + 1) * samples_per_symbol
        
        if target_val == current_val:
            # No transition: maintain level
            waveform[start_idx:end_idx] = current_val
        else:
            # Transition period (linear ramp)
            ramp = np.linspace(current_val, target_val, rf_samples)
            ramp_end = start_idx + rf_samples
            
            waveform[start_idx:ramp_end] = ramp
            waveform[ramp_end:end_idx] = target_val
            
            current_val = target_val
            
    return waveform
