import os
import yaml
import json
import logging
import datetime

from src.signal_gen import generate_prbs, bits_to_waveform
from src.channel import apply_bandwidth_limit, add_noise, apply_jitter
from src.receiver import clock_recovery_cdr, sample_waveform
from src.metrics import calculate_ber, measure_eye
from src.reporting import plot_eye_diagram, generate_html_report

# Configure basic logging format
logging.basicConfig(
    level=logging.INFO,
    format='[%(asctime)s] %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler()
    ]
)

def setup_logger(results_dir):
    """
    Sets up a file logger in the results directory for execution traceability.

    Parameters:
        results_dir: Directory to save the log file.

    Returns:
        logger: Logger object.
        log_file_path: Path to the log file.
    """
    os.makedirs(results_dir, exist_ok=True)
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = os.path.join(results_dir, f"validation_run_{timestamp}.log")
    
    logger = logging.getLogger("validation_framework")
    # Avoid duplicate handlers if setup multiple times
    if not logger.handlers:
        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(logging.Formatter('[%(asctime)s] %(levelname)s - %(message)s'))
        logger.addHandler(file_handler)
        logger.setLevel(logging.INFO)
        
    return logger, log_file

def load_yaml(file_path):
    with open(file_path, 'r') as f:
        return yaml.safe_load(f)

def run_test_suite(matrix_path, thresholds_path, results_dir):
    """
    Executes the entire validation test suite, checking measured metrics against threshold rules,
    saving raw outputs, plotting eye diagrams, and compiling the HTML report.

    Parameters:
        matrix_path: Path to the test matrix YAML file.
        thresholds_path: Path to the thresholds YAML file.
        results_dir: Directory to save the results.

    Returns:
        None
    """
    # 1. Setup outputs and logger
    raw_dir = os.path.join(results_dir, "raw")
    plots_dir = os.path.join(results_dir, "plots")
    reports_dir = os.path.join(results_dir, "reports")
    
    os.makedirs(raw_dir, exist_ok=True)
    os.makedirs(plots_dir, exist_ok=True)
    os.makedirs(reports_dir, exist_ok=True)
    
    logger, log_file_path = setup_logger(results_dir)
    logger.info("=== DIGITAL COMMUNICATION LINK VALIDATION RUN ===")
    logger.info(f"Loading Test Matrix: {matrix_path}")
    logger.info(f"Loading Thresholds Rules: {thresholds_path}")
    
    # 2. Load configurations
    matrix_config = load_yaml(matrix_path)
    thresholds_config = load_yaml(thresholds_path)
    
    scenarios = matrix_config.get('scenarios', [])
    limits = thresholds_config.get('thresholds', {})
    
    results = []
    overall_passed = True
    
    # 3. Iterate through scenarios
    for idx, sc in enumerate(scenarios):
        sc_id = sc['id']
        sc_name = sc['name']
        logger.info(f"--- Running Test Scenario {idx+1}/{len(scenarios)}: {sc_name} (ID: {sc_id}) ---")
        
        # Unpack parameters
        sig_len = sc.get('signal_length', 5000)
        sps = sc.get('samples_per_symbol', 16)
        snr = sc.get('snr_db', 40.0)
        cutoff = sc.get('cutoff_freq_ratio', None)
        jitter = sc.get('jitter_rms_ui', 0.0)
        
        logger.info(f"Stimulus: PRBS7 bitstream of length {sig_len} bits, mapped to {sps} samples/symbol.")
        logger.info(f"Impairments applied: AWGN SNR = {snr:.1f} dB, LPF Cutoff = {cutoff if cutoff else 'None'}, Jitter = {jitter:.3f} UI.")
        
        try:
            # Phase A: Stimulus generation
            tx_bits = generate_prbs("PRBS7", length=sig_len, seed=33)
            tx_waveform = bits_to_waveform(tx_bits, samples_per_symbol=sps, rise_fall_ratio=sc.get('rise_fall_ratio', 0.1))
            
            # Phase B: Channel simulation
            rx_waveform = tx_waveform.copy()
            rx_waveform = apply_bandwidth_limit(rx_waveform, cutoff_freq_ratio=cutoff, samples_per_symbol=sps)
            rx_waveform = add_noise(rx_waveform, snr_db=snr)
            rx_waveform = apply_jitter(rx_waveform, jitter_rms_ui=jitter, samples_per_symbol=sps, seed=33)
            
            # Phase C: Receiver CDR & sampling
            sampling_indices, cdr_phases = clock_recovery_cdr(rx_waveform, samples_per_symbol=sps, threshold=0.5)
            rx_bits, sampled_v = sample_waveform(rx_waveform, sampling_indices, threshold=0.5)
            
            # Phase D: Metrics processing
            ber, num_errors, aligned_rx, optimal_shift = calculate_ber(tx_bits, rx_bits, max_delay=30)
            eye_metrics = measure_eye(rx_waveform, samples_per_symbol=sps, threshold=0.5, skip_initial_bits=50, sampling_indices=sampling_indices, cdr_phases=cdr_phases)
            
            # Combine all measurements
            measured = {
                "ber": ber,
                "bit_errors": num_errors,
                "eye_height": eye_metrics["eye_height"],
                "eye_width": eye_metrics["eye_width"],
                "jitter_rms_ui": eye_metrics["jitter_rms_ui"],
                "snr_db": eye_metrics["snr_db"]
            }
            
            # Phase E: Pass/Fail Threshold evaluation
            failed_rules = []
            if ber > limits['ber']['max_value']:
                failed_rules.append(f"BER: {ber:.2e} > Max {limits['ber']['max_value']:.2e}")
            if measured['eye_height'] < limits['eye_height']['min_value']:
                failed_rules.append(f"Eye Height: {measured['eye_height']:.3f}V < Min {limits['eye_height']['min_value']:.2f}V")
            if measured['eye_width'] < limits['eye_width']['min_value']:
                failed_rules.append(f"Eye Width: {measured['eye_width']:.3f}UI < Min {limits['eye_width']['min_value']:.2f}UI")
            if measured['jitter_rms_ui'] > limits['jitter_rms']['max_value']:
                failed_rules.append(f"Jitter RMS: {measured['jitter_rms_ui']:.3f}UI > Max {limits['jitter_rms']['max_value']:.2f}UI")
                
            status = "PASS" if not failed_rules else "FAIL"
            if status == "FAIL":
                overall_passed = False
                logger.warning(f"Verification Failed! Violations: {', '.join(failed_rules)}")
            else:
                logger.info("Verification Passed successfully.")
                
            # Phase F: Visual and raw artifacts generation
            eye_plot_path = os.path.join(plots_dir, f"{sc_id}_eye.png")
            plot_eye_diagram(rx_waveform, samples_per_symbol=sps, title=f"Eye Diagram - {sc_name}", save_path=eye_plot_path, threshold=0.5, sampling_indices=sampling_indices, cdr_phases=cdr_phases)
            logger.info(f"Generated eye diagram saved to: {eye_plot_path}")
            
            # Construct result structure
            scenario_res = {
                "scenario": sc,
                "status": status,
                "metrics": measured,
                "violations": failed_rules,
                "delay_shift": int(optimal_shift)
            }
            results.append(scenario_res)
            
            # Save raw JSON metadata for reproducibility
            raw_json_path = os.path.join(raw_dir, f"{sc_id}_raw.json")
            with open(raw_json_path, 'w') as f_raw:
                # Exclude numpy types in json serialization
                serializable = {
                    "scenario": sc,
                    "status": status,
                    "metrics": measured,
                    "violations": failed_rules,
                    "delay_shift": int(optimal_shift),
                    "timestamp": datetime.datetime.now().isoformat()
                }
                json.dump(serializable, f_raw, indent=2)
                
        except Exception as e:
            logger.error(f"Error executing scenario {sc_name}: {str(e)}", exc_info=True)
            overall_passed = False
            results.append({
                "scenario": sc,
                "status": "ERROR",
                "error": str(e),
                "metrics": {}
            })
            
    # 4. Generate visual HTML report
    report_html_path = os.path.join(reports_dir, "validation_report.html")
    generate_html_report(results, report_html_path, thresholds_config)
    
    logger.info("=== VALIDATION RUN COMPLETED ===")
    logger.info(f"Overall Status: {'PASSED' if overall_passed else 'FAILED'}")
    logger.info(f"Interactive HTML Report compiled at: {report_html_path}")
    logger.info(f"Trace log saved to: {log_file_path}")
    
    return overall_passed, results
