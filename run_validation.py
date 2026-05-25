#!/usr/bin/env python
import os
import sys
import argparse
from src.runner import run_test_suite

def main():
    parser = argparse.ArgumentParser(
        description="Software-Only Digital Communication Link Validation Framework",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument(
        "--matrix",
        type=str,
        default="config/test_matrix.yaml",
        help="Path to the YAML test scenarios matrix configuration"
    )
    parser.add_argument(
        "--thresholds",
        type=str,
        default="config/test_thresholds.yaml",
        help="Path to the YAML metric pass/fail thresholds configuration"
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default="results",
        help="Output directory to save logs, plots, and HTML reports"
    )
    
    args = parser.parse_args()
    
    # Verify input configurations exist
    if not os.path.exists(args.matrix):
        print(f"Error: Test matrix file not found at '{args.matrix}'")
        sys.exit(1)
    if not os.path.exists(args.thresholds):
        print(f"Error: Thresholds file not found at '{args.thresholds}'")
        sys.exit(1)
        
    # Execute validation suite
    success, results = run_test_suite(
        matrix_path=args.matrix,
        thresholds_path=args.thresholds,
        results_dir=args.out_dir
    )
    
    # Return exit code based on verification status
    if success:
        sys.exit(0)
    else:
        sys.exit(1)

if __name__ == "__main__":
    main()
