# Digital Communication Link Validation Framework

This project was developed as a hands-on learning exercise to explore and reinforce key concepts in high-speed digital communications and signal integrity.

It is a software-only Python framework that simulates a high-speed NRZ (PAM-2) communication link and characterizes its behavior under configurable physical channel impairments.

Through this implementation, core topics such as PRBS generation, channel-induced ISI, noise and jitter modeling, clock-data recovery (CDR), and signal integrity metrics are studied in a practical and system-level context, with results visualized via automated reports and oscilloscope-style eye diagrams.

---

## Key Capabilities & Architecture

1.  **Signal Generation (`src/signal_gen.py`)**: LFSR implementations of standard telecom pseudorandom binary sequences (`PRBS7` & `PRBS15`) and continuous-time voltage wave mapping with adjustable slew rise/fall limits.
2.  **Impairments Channel (`src/channel.py`)**: 2nd-order Butterworth IIR filters for Inter-Symbol Interference (ISI) bandwidth limitations, Additive White Gaussian Noise (AWGN) injection, and timing clock phase jitter resampling.
3.  **Receiver CDR PLL (`src/receiver.py`)**: A digital first-order Phase-Locked Loop (PLL) Clock and Data Recovery (CDR) tracker that dynamically aligns sampling edges using signal zero-crossing timing errors.
4.  **Signal Integrity Metrics (`src/metrics.py`)**: Cross-correlation bitstream delay alignment, vertical Eye Height (EH) voltage openings, Signal-to-Noise Ratio (SNR) Q-factor, horizontal Eye Width (EW) temporal budgets, and Jitter RMS zero-crossing variance.
5.  **DVT Test Runner (`src/runner.py`)**: Structured orchestrator that executes a test matrix configuration against dynamic acceptance threshold rules, logging details for compliance audits.
6.  **Oscilloscope Plotting & DVT Reports (`src/reporting.py`)**: High-performance 2-UI overlapping density Eye Diagram generator (dark mode scope look) and an interactive, glassmorphic HTML report summary.

---

## Directory Layout

```text
validation_framework/
├── README.md                   # Setup and execution guide
├── requirements.txt            # Package dependencies (numpy, scipy, matplotlib, pyyaml, pytest)
├── run_validation.py           # CLI main execution entry point
├── config/
│   ├── test_matrix.yaml        # Stimulus parameters for characterization corners
│   └── test_thresholds.yaml    # Global pass/fail limits for metrics
├── src/
│   ├── __init__.py
│   ├── signal_gen.py           # Bit generators & trapezoidal shaper
│   ├── channel.py              # Butterworth filtering, AWGN, and timeline jitter
│   ├── receiver.py             # Phase-locked loop clock recovery (CDR) and sampler
│   ├── metrics.py              # Aligned BER, Eye Height, Eye Width, SNR, Jitter RMS
│   ├── runner.py               # Orchestrator & threshold comparator
│   └── reporting.py            # Scope-style eye plots & HTML report compiler
├── results/
│   ├── raw/                    # Reproducibility JSON metadata for runs
│   ├── plots/                  # Scope-style Eye Diagram PNGs
│   └── reports/                # Dynamic validation_report.html summary dashboard
└── tests/
    ├── test_metrics.py         # Unit tests for alignment and eye calculations
    └── test_channel.py         # Unit tests for filter group delay & AWGN variance
```

---

## Setup & Quickstart

This framework uses a standard scientific Python environment. A virtual environment is highly recommended.

### 1. Initialize Virtual Environment & Install Dependencies

Open a terminal (e.g., PowerShell on Windows) in the root project folder:

```powershell
# Create the virtual environment
python -m venv .venv

# Activate the virtual environment
# On Windows PowerShell:
& .venv\Scripts\Activate.ps1
# On Windows Cmd:
.venv\Scripts\activate.bat

# Install all standard scientific packages & pytest
pip install -r requirements.txt
```

### 2. Execute the Test Suite

Run the verified test suite of unit tests checking filter math and metric engines:

```bash
python -m pytest
```

### 3. Run the Characterization Validation Suite

Execute the main validation orchestrator to run the characterization scenarios:

```bash
python run_validation.py
```

This runs the five configured validation scenarios (Nominal, ISI Attenuation, AWGN Noise, Timing Jitter, and Worst-Case Corner) defined in `config/test_matrix.yaml` and checks them against limits in `config/test_thresholds.yaml`.

---

## Reviewing the Reports

*   **HTML Dashboard**: Open `results/reports/validation_report.html` in any browser. It displays a premium glassmorphic dashboard showcasing passed/failed counts, a table of measured specifications, and detailed test cards with embedded dark-mode eye diagrams.
*   **Trace Logs**: Check the generated raw logs in `results/validation_run_*.log` for step-by-step verification traces.
*   **Raw Metadata**: Explore the JSON summaries under `results/raw/*_raw.json` containing numeric values for programmatic post-processing.
