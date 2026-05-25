# Design Validation Testing (DVT) Methodology

This document outlines the signal processing models, clock recovery algorithms, and metric measurement mathematics utilized in the **Digital Communication Link Validation Framework**.

---

## 1. Stimulus Waveform Generation

High-speed serial links use controlled patterns to characterize physical links.
- **PRBS (Pseudo-Random Binary Sequence)**: Implemented as a Linear Feedback Shift Register (LFSR).
  - **PRBS7**: Operates on a 7-bit register with feedback tap polynomial $G(x) = x^7 + x^6 + 1$:
    $$b[n] = r[6] \oplus r[5]$$
  - **PRBS15**: Operates on a 15-bit register with polynomial $G(x) = x^{15} + x^{14} + 1$:
    $$b[n] = r[14] \oplus r[13]$$
- **Trapezoidal Waveform Shaping**:
  Continuous-time digital bits undergo slew rate limitation. We model the rising/falling edge transitions linearly over $N_{rf}$ samples:
  $$N_{rf} = \text{round}(\text{rise\_fall\_ratio} \times \text{samples\_per\_symbol})$$
  This simulates a transmitter physical driver with finite rise/fall times.

---

## 2. Channel Impairments Math Models

### A. High-Frequency Attenuation (Inter-Symbol Interference)
A physical transmission transmission line (copper trace on PCB, coaxial cable) acts as a high-frequency lossy channel. We model this as a 2nd-order digital low-pass Butterworth IIR filter.
- Sampling rate: $f_s = \text{samples\_per\_symbol} \times f_{Baud}$
- Nyquist rate: $f_{nyq} = f_s / 2$
- Normalized Cutoff Frequency:
  $$W_n = \frac{2 \times \text{cutoff\_freq\_ratio}}{\text{samples\_per\_symbol}}$$
- Discrete filtering equation (applied via scipy `lfilter`):
  $$y[n] = b_0 x[n] + b_1 x[n-1] + b_2 x[n-2] - a_1 y[n-1] - a_2 y[n-2]$$
This bandwidth limitation causes symbols to overlap, generating Inter-Symbol Interference (ISI) where historical bit levels distort current symbol levels.

### B. Additive White Gaussian Noise (AWGN)
Thermal noise in transceivers is modeled as zero-mean white Gaussian noise.
- Signal Power: $P_{sig} = \frac{1}{N}\sum_{n=0}^{N-1} V[n]^2$
- Noise Power for target $SNR_{dB}$:
  $$P_{noise} = \frac{P_{sig}}{10^{SNR_{dB} / 10}}$$
- Added noise distribution: $\epsilon[n] \sim \mathcal{N}(0, \sigma_{noise}^2)$ where $\sigma_{noise} = \sqrt{P_{noise}}$.

### C. Timing Jitter Phase Noise
Transmitter oscillator imperfections shift signal transition edges horizontally.
- Jitter Standard Deviation in sample domain: $\sigma_{jitter\_samples} = \text{jitter\_rms\_ui} \times \text{samples\_per\_symbol}$
- Perturbed timeline grid: $t_{perturbed}[k] = k + \delta[k]$, where $\delta[k] \sim \mathcal{N}(0, \sigma_{jitter\_samples}^2)$.
- Resampling is performed via 1D linear interpolation mapping:
  $$V_{jitter}[k] = \text{interpolate}(t_{perturbed}[k])$$

---

## 3. Clock and Data Recovery (CDR) PLL Loop

A digital first-order Phase-Locked Loop (PLL) tracks transitions to maintain optimal receiver sampling clock phase in the presence of low-frequency timing jitter.
1. **Zero-Crossing Detection**: We search adjacent sample points $i$ and $i+1$ where the voltage crosses $V_{thresh} = 0.5$ V. Sub-sample crossing times are linearly interpolated:
   $$t_{cross} = i + \frac{V_{thresh} - V[i]}{V[i+1] - V[i]}$$
2. **First-Order Tracking Loop**: 
   - Ideal symbol boundary is nominal center offset by half symbol.
   - For symbol $b$, the expected transition edge is at:
     $$t_{edge, exp} = (b+1) \cdot T_{symbol} + \phi_{cdr} - \frac{T_{symbol}}{2}$$
   - When a zero-crossing falls within a search window of $\pm 0.4\text{ UI}$ around $t_{edge, exp}$, timing phase error is computed:
     $$e = t_{cross} - t_{edge, exp}$$
   - The CDR phase offset $\phi_{cdr}$ is updated via negative feedback:
     $$\phi_{cdr} \leftarrow \phi_{cdr} + K_{loop} \cdot e$$
   - Decision sampling occurs exactly at the center of the UI adjusted by the recovered clock phase:
     $$t_{sample} = b \cdot T_{symbol} + \phi_{cdr}$$

---

## 4. Signal Integrity Metrics Calculation

### A. Bitstream Delay Alignment
Low-pass filtering and CDR lock times introduce startup propagation delay. To compute BER objectively:
- The received bitstream is cross-correlated against the transmitted bitstream over a search window of shifts $s \in [0, 30]$ bits.
- The optimal shift $s_{opt}$ is selected by minimizing error count:
  $$s_{opt} = \arg\min_{s} \sum_{k} (tx[k] \neq rx[k + s])$$
- The BER is then calculated on the aligned arrays:
  $$BER = \frac{1}{N_{aligned}} \sum_{n=0}^{N_{aligned}-1} (tx[n] \neq rx[n + s_{opt}])$$

### B. Vertical Eye Height (EH) & SNR
At the horizontal center of each Unit Interval (UI), we sample the voltage traces:
- Signals are split: $V_{one} \ge 0.5$ V and $V_{zero} < 0.5$ V.
- **Eye Height**: Measured at the robust boundaries (1st percentile of $V_{one}$ and 99th percentile of $V_{zero}$) to avoid outlier skewing:
  $$EH = \text{percentile}(V_{one}, 1\%) - \text{percentile}(V_{zero}, 99\%)$$
- **Quality Factor (Q-factor) SNR**:
  $$SNR_Q = \frac{\mu_{one} - \mu_{zero}}{\sigma_{one} + \sigma_{zero}}$$
  $$SNR_{dB} = 20 \log_{10}(SNR_Q)$$

### C. Horizontal Eye Width (EW) & Jitter RMS
Zero-crossings represent timing deviations.
- Modulo crossing phase: $t_{mod} = t_{cross} \pmod{T_{symbol}}$.
- Standard deviation of these phase offsets provides the **Jitter RMS**:
  $$J_{RMS\_UI} = \frac{\text{std}(t_{mod})}{\text{samples\_per\_symbol}}$$
- **Eye Width**: Horizontal timing window opening calculated using standard 6-sigma timing budgeting:
  $$EW = 1.0\text{ UI} - 6 \cdot J_{RMS\_UI}$$
  This represents the statistical timing window remaining open for error-free sampling.
