import os
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for server-side plotting
import matplotlib.pyplot as plt

def plot_eye_diagram(waveform, samples_per_symbol=16, title="Eye Diagram", save_path=None, threshold=0.5, skip_initial_bits=50, sampling_indices=None, cdr_phases=None):
    """
    Generates and saves a high-quality 2-UI overlapping eye diagram plot,
    simulating a real digital communications sampling oscilloscope.

    Uses sub-sample interpolation for precise CDR-triggered centering, 
    eliminating integer-rounding artifacts that misalign transitions.

    Parameters:
        waveform: 1D array representing the continuous-time signal.
        samples_per_symbol: Number of samples per symbol.
        title: Title for the plot.
        save_path: Path to save the plot image.
        threshold: Decision threshold voltage (typically 0.5V for 0-1V swing).
        skip_initial_bits: Number of initial bits to skip for settling.
        sampling_indices: Optional 1D array of recovered receiver CDR sampling indices.
                          If provided, enables a "CDR-triggered" eye diagram, centering 
                          the eye perfectly by compensating for channel propagation delay.
        cdr_phases: Optional 1D array of recovered CDR clock phases. When provided
                    together with sampling_indices, enables sub-sample-accurate centering
                    by interpolating the waveform at the exact fractional CDR phase.

    Returns:
        None
    """
    from scipy.interpolate import interp1d
    
    n_samples = len(waveform)
    total_bits = n_samples // samples_per_symbol
    
    if total_bits <= skip_initial_bits + 10:
        skip_initial_bits = 0
        
    start_sample = skip_initial_bits * samples_per_symbol
    analysis_waveform = waveform[start_sample:]
    
    num_bits_analysis = len(analysis_waveform) // samples_per_symbol
    
    # We slice the waveform into overlapping 2-UI segments (length = 2 * samples_per_symbol)
    # in order to capture complete transitions (rising, falling, steady) clearly.
    # The step size is 1 UI (samples_per_symbol) so that segments overlap.
    segment_len = 2 * samples_per_symbol
    time_grid = np.linspace(-0.5, 1.5, segment_len)  # Time axis in Unit Intervals (UI)
    
    plt.figure(figsize=(10, 6), dpi=150)
    plt.style.use('default')  # Minimal light background style
    
    # Trace color: muted slate/charcoal with transparency to show density
    trace_color = '#2d3748'
    alpha = max(0.01, min(0.12, 12.0 / num_bits_analysis))  # Adapt alpha based on trace count
    
    # Plot traces either CDR-triggered (perfectly centered) or Tx-triggered (showing propagation delay)
    if sampling_indices is not None and cdr_phases is not None:
        # Sub-sample-accurate CDR-triggered eye diagram using interpolation.
        # For each bit, the exact fractional sampling center is:
        #   center_exact = bit_idx * samples_per_symbol + cdr_phases[bit_idx]
        # We extract a 2-UI window centered on this exact point by interpolating
        # the waveform at fractional sample positions, so transitions align
        # precisely at 0.0 UI and 1.0 UI without integer-rounding artifacts.
        interp_func = interp1d(np.arange(n_samples), waveform, kind='linear',
                               bounds_error=False, fill_value='extrapolate')
        
        for i in range(num_bits_analysis - 2):
            bit_idx = i + skip_initial_bits
            if bit_idx < len(cdr_phases):
                # Exact fractional center of this bit's sampling window
                center_exact = bit_idx * samples_per_symbol + cdr_phases[bit_idx]
                
                # Generate fractional sample positions for the 2-UI segment
                # centered on center_exact, spanning from -1 UI to +1 UI
                seg_times = center_exact + np.linspace(-samples_per_symbol,
                                                        samples_per_symbol,
                                                        segment_len,
                                                        endpoint=False)
                
                # Bounds check
                if seg_times[0] >= 0 and seg_times[-1] < n_samples:
                    segment = interp_func(seg_times)
                    plt.plot(time_grid, segment, color=trace_color, alpha=alpha, linewidth=0.8)
    elif sampling_indices is not None:
        # Integer-indexed CDR-triggered fallback (no sub-sample correction)
        for i in range(num_bits_analysis - 2):
            bit_idx = i + skip_initial_bits
            if bit_idx < len(sampling_indices):
                center_idx = sampling_indices[bit_idx]
                start_idx = center_idx - samples_per_symbol
                if start_idx >= 0 and start_idx + segment_len <= n_samples:
                    segment = waveform[start_idx : start_idx + segment_len]
                    plt.plot(time_grid, segment, color=trace_color, alpha=alpha, linewidth=0.8)
    else:
        # Fallback: Tx-triggered (offset by exactly half-symbol)
        half_symbol = samples_per_symbol // 2
        for i in range(1, num_bits_analysis - 2):
            start_idx = i * samples_per_symbol - half_symbol
            segment = analysis_waveform[start_idx : start_idx + segment_len]
            if len(segment) == segment_len:
                plt.plot(time_grid, segment, color=trace_color, alpha=alpha, linewidth=0.8)
            
    # Add measurement indicators (threshold and decision lines) using professional muted colors
    plt.axhline(y=threshold, color='#e53e3e', linestyle='--', linewidth=1.0, alpha=0.6, label='Decision Threshold (0.5V)')
    plt.axvline(x=0.5, color='#3182ce', linestyle=':', linewidth=1.2, alpha=0.6, label='Sampling Center (0.5 UI)')
    
    plt.title(title, fontsize=12, color='#1a202c', fontweight='bold', pad=15)
    plt.xlabel("Time (Unit Intervals - UI)", fontsize=10, color='#4a5568', labelpad=10)
    plt.ylabel("Voltage (V)", fontsize=10, color='#4a5568', labelpad=10)
    
    plt.xlim(-0.2, 1.2)
    plt.ylim(-0.2, 1.2)
    plt.grid(True, which='both', color='#e2e8f0', linestyle='-', linewidth=0.5)
    
    # Customize ticks
    plt.xticks(np.arange(0, 1.1, 0.2))
    plt.yticks(np.arange(0, 1.1, 0.2))
    plt.tick_params(colors='#718096')
    
    # Clean legend
    handles, labels = plt.gca().get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    plt.legend(by_label.values(), by_label.keys(), loc='upper right', framealpha=0.8, facecolor='#ffffff', edgecolor='#e2e8f0')
    
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, facecolor='#ffffff', edgecolor='none')
    plt.close()

def generate_html_report(results, report_path, threshold_config):
    """
    Generates a HTML report summarizing the link validation results.

    Parameters:
        results: Dictionary containing the validation results.
        report_path: Path to save the report.
        threshold_config: Dictionary containing the threshold configuration.

    Returns:
        None
    """
    total_scenarios = len(results)
    passed_scenarios = sum(1 for r in results if r['status'] == 'PASS')
    failed_scenarios = total_scenarios - passed_scenarios
    
    overall_status = "PASS" if failed_scenarios == 0 else "FAIL"
    
    # Build detailed HTML contents
    rows_html = ""
    cards_html = ""
    
    # Load metric limits for display
    limits = threshold_config['thresholds']
    
    for r in results:
        scenario = r['scenario']
        metrics = r['metrics']
        ber_val = metrics.get('ber', 0.0)
        eh_val = metrics.get('eye_height', 0.0)
        ew_val = metrics.get('eye_width', 0.0)
        jitter_val = metrics.get('jitter_rms_ui', 0.0)
        snr_val = metrics.get('snr_db', 0.0)
        
        # Color coding for values relative to threshold limits
        ber_failed = ber_val > limits['ber']['max_value']
        eh_failed = eh_val < limits['eye_height']['min_value']
        ew_failed = ew_val < limits['eye_width']['min_value']
        jitter_failed = jitter_val > limits['jitter_rms']['max_value']
        
        row_status_class = "pass" if r['status'] == 'PASS' else "fail"
        row_status_label = "PASSED" if r['status'] == 'PASS' else "FAILED"
        
        # Format individual metric strings
        ber_cls = ' class="metric-failed"' if ber_failed else ''
        eh_cls = ' class="metric-failed"' if eh_failed else ''
        ew_cls = ' class="metric-failed"' if ew_failed else ''
        jitter_cls = ' class="metric-failed"' if jitter_failed else ''
        
        rows_html += f"""
        <tr>
            <td>{scenario['name']}</td>
            <td><span class="badge badge-{row_status_class}">{row_status_label}</span></td>
            <td><code{ber_cls}>{ber_val:.2e}</code></td>
            <td><code{eh_cls}>{eh_val:.3f} V</code></td>
            <td><code{ew_cls}>{ew_val:.3f} UI</code></td>
            <td><code{jitter_cls}>{jitter_val:.3f} UI</code></td>
            <td><code>{snr_val:.1f} dB</code></td>
        </tr>
        """
        
        # Build individual cards for each test scenario
        eye_image_rel = f"../plots/{scenario['id']}_eye.png"
        
        # Logic to display failing parameters
        failure_reasons = []
        if ber_failed: failure_reasons.append(f"BER ({ber_val:.2e}) > Max ({limits['ber']['max_value']:.2e})")
        if eh_failed: failure_reasons.append(f"Eye Height ({eh_val:.3f}V) < Min ({limits['eye_height']['min_value']:.3f}V)")
        if ew_failed: failure_reasons.append(f"Eye Width ({ew_val:.3f}UI) < Min ({limits['eye_width']['min_value']:.3f}UI)")
        if jitter_failed: failure_reasons.append(f"Jitter RMS ({jitter_val:.3f}UI) > Max ({limits['jitter_rms']['max_value']:.3f}UI)")
        
        failures_html = ""
        if failure_reasons:
            failures_list = "".join(f"<li>{reason}</li>" for reason in failure_reasons)
            failures_html = f"""
            <aside class="failure-box">
                <strong>Verification Violations</strong>
                <ul>{failures_list}</ul>
            </aside>
            """
            
        cards_html += f"""
        <article class="card card-{r['status'].lower()}">
            <div class="card-header">
                <h3>{scenario['name']}</h3>
                <span class="badge badge-{r['status'].lower()}">{r['status']}</span>
            </div>
            <p class="scenario-desc">{scenario['description']}</p>
            
            <div class="card-body">
                <div class="card-info">
                    <h4>Test Parameters</h4>
                    <table class="params-table">
                        <tr><td>Target SNR</td><td>{scenario['snr_db']:.1f} dB</td></tr>
                        <tr><td>Bandwidth Cutoff</td><td>{f"{scenario['cutoff_freq_ratio']}× Baud" if scenario['cutoff_freq_ratio'] else "Unlimited"}</td></tr>
                        <tr><td>RMS Jitter</td><td>{scenario['jitter_rms_ui']:.3f} UI</td></tr>
                        <tr><td>Signal bits</td><td>{scenario['signal_length']}</td></tr>
                    </table>
                    
                    <h4>Measurements vs. Limits</h4>
                    <dl class="metric-list">
                        <div class="metric-row {'metric-failed' if ber_failed else ''}">
                            <dt>BER</dt>
                            <dd><code>{ber_val:.2e}</code> <span class="limit">&le; {limits['ber']['max_value']:.1e}</span></dd>
                        </div>
                        <div class="metric-row {'metric-failed' if eh_failed else ''}">
                            <dt>Eye Height</dt>
                            <dd><code>{eh_val:.3f} V</code> <span class="limit">&ge; {limits['eye_height']['min_value']:.2f} V</span></dd>
                        </div>
                        <div class="metric-row {'metric-failed' if ew_failed else ''}">
                            <dt>Eye Width</dt>
                            <dd><code>{ew_val:.3f} UI</code> <span class="limit">&ge; {limits['eye_width']['min_value']:.2f} UI</span></dd>
                        </div>
                        <div class="metric-row {'metric-failed' if jitter_failed else ''}">
                            <dt>Jitter RMS</dt>
                            <dd><code>{jitter_val:.3f} UI</code> <span class="limit">&le; {limits['jitter_rms']['max_value']:.2f} UI</span></dd>
                        </div>
                    </dl>
                    {failures_html}
                </div>
                <figure class="card-visual">
                    <img src="{eye_image_rel}" alt="Eye Diagram for {scenario['name']}" />
                    <figcaption>Eye diagram — {scenario['name']}</figcaption>
                </figure>
            </div>
        </article>
        """
        
    html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Design Validation Report</title>
    <style>
        /* ── Reset & base ─────────────────────────────────── */
        *, *::before, *::after {{ box-sizing: border-box; margin: 0; padding: 0; }}

        body {{
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto,
                         Oxygen, Ubuntu, Cantarell, "Helvetica Neue", sans-serif;
            color: #1a1a2e;
            background: #ffffff;
            line-height: 1.7;
            -webkit-font-smoothing: antialiased;
        }}

        /* ── Layout ───────────────────────────────────────── */
        .container {{
            max-width: 900px;
            margin: 0 auto;
            padding: 60px 24px 80px;
        }}

        /* ── Header ───────────────────────────────────────── */
        header {{
            border-bottom: 1px solid #e5e5e5;
            padding-bottom: 32px;
            margin-bottom: 48px;
        }}

        header h1 {{
            font-size: 1.75rem;
            font-weight: 700;
            letter-spacing: -0.02em;
            color: #111;
            margin-bottom: 4px;
        }}

        header .subtitle {{
            font-size: 0.95rem;
            color: #666;
        }}

        .verdict {{
            display: inline-flex;
            align-items: center;
            gap: 8px;
            margin-top: 20px;
            padding: 6px 16px;
            border-radius: 4px;
            font-size: 0.85rem;
            font-weight: 600;
            letter-spacing: 0.03em;
        }}

        .verdict-pass {{
            background: #f0fdf4;
            color: #15803d;
            border: 1px solid #bbf7d0;
        }}

        .verdict-fail {{
            background: #fef2f2;
            color: #b91c1c;
            border: 1px solid #fecaca;
        }}

        .verdict-icon {{
            font-size: 1rem;
        }}

        /* ── Summary counters ─────────────────────────────── */
        .summary {{
            display: flex;
            gap: 32px;
            margin-bottom: 48px;
        }}

        .summary-item {{
            display: flex;
            flex-direction: column;
        }}

        .summary-item .label {{
            font-size: 0.75rem;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: #888;
            margin-bottom: 2px;
        }}

        .summary-item .number {{
            font-size: 1.75rem;
            font-weight: 700;
            font-variant-numeric: tabular-nums;
            color: #111;
        }}

        .summary-item .number.pass {{ color: #15803d; }}
        .summary-item .number.fail {{ color: #b91c1c; }}

        /* ── Section headings ─────────────────────────────── */
        h2 {{
            font-size: 1.15rem;
            font-weight: 600;
            color: #111;
            margin-bottom: 16px;
            letter-spacing: -0.01em;
        }}

        h4 {{
            font-size: 0.8rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: #888;
            margin-bottom: 10px;
        }}

        /* ── Tables ───────────────────────────────────────── */
        .table-wrap {{
            margin-bottom: 56px;
            overflow-x: auto;
        }}

        table {{
            width: 100%;
            border-collapse: collapse;
            font-size: 0.875rem;
        }}

        th {{
            text-align: left;
            font-weight: 600;
            font-size: 0.7rem;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: #888;
            padding: 10px 12px;
            border-bottom: 2px solid #e5e5e5;
        }}

        td {{
            padding: 10px 12px;
            border-bottom: 1px solid #f0f0f0;
            vertical-align: middle;
        }}

        code {{
            font-family: "SF Mono", "Fira Code", "Fira Mono", Menlo, Consolas,
                         "DejaVu Sans Mono", monospace;
            font-size: 0.82em;
            color: #1a1a2e;
        }}

        .metric-failed {{
            color: #b91c1c;
            font-weight: 600;
        }}

        /* ── Badges ───────────────────────────────────────── */
        .badge {{
            display: inline-block;
            padding: 2px 10px;
            border-radius: 3px;
            font-size: 0.7rem;
            font-weight: 600;
            letter-spacing: 0.04em;
            text-transform: uppercase;
        }}

        .badge-pass {{ background: #f0fdf4; color: #15803d; border: 1px solid #bbf7d0; }}
        .badge-fail {{ background: #fef2f2; color: #b91c1c; border: 1px solid #fecaca; }}

        /* ── Scenario cards ───────────────────────────────── */
        .card {{
            border: 1px solid #e5e5e5;
            border-radius: 6px;
            padding: 28px 28px 24px;
            margin-bottom: 32px;
        }}

        .card-header {{
            display: flex;
            justify-content: space-between;
            align-items: baseline;
            margin-bottom: 6px;
        }}

        .card-header h3 {{
            font-size: 1.05rem;
            font-weight: 600;
            color: #111;
        }}

        .scenario-desc {{
            font-size: 0.88rem;
            color: #666;
            margin-bottom: 24px;
        }}

        .card-body {{
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 28px;
            align-items: start;
        }}

        @media (max-width: 760px) {{
            .card-body {{ grid-template-columns: 1fr; }}
        }}

        /* Params sub-table */
        .params-table {{
            width: 100%;
            margin-bottom: 20px;
            font-size: 0.84rem;
        }}

        .params-table td {{
            padding: 5px 0;
            border: none;
        }}

        .params-table td:first-child {{
            color: #666;
            padding-right: 16px;
        }}

        .params-table td:last-child {{
            font-family: "SF Mono", "Fira Code", Menlo, Consolas, monospace;
            font-size: 0.82em;
            text-align: right;
            color: #1a1a2e;
        }}

        /* Metric definition list */
        .metric-list {{
            display: flex;
            flex-direction: column;
            gap: 6px;
        }}

        .metric-row {{
            display: flex;
            justify-content: space-between;
            align-items: baseline;
            padding: 4px 0;
            border-bottom: 1px solid #f5f5f5;
            font-size: 0.84rem;
        }}

        .metric-row dt {{
            color: #555;
            min-width: 90px;
        }}

        .metric-row dd {{
            text-align: right;
            display: flex;
            align-items: baseline;
            gap: 8px;
        }}

        .metric-row.metric-failed dt,
        .metric-row.metric-failed dd code {{
            color: #b91c1c;
            font-weight: 600;
        }}

        .limit {{
            font-size: 0.75rem;
            color: #aaa;
        }}

        /* Failure callout */
        .failure-box {{
            background: #fef2f2;
            border: 1px solid #fecaca;
            border-radius: 4px;
            padding: 12px 16px;
            margin-top: 16px;
            font-size: 0.82rem;
        }}

        .failure-box strong {{
            display: block;
            color: #b91c1c;
            font-size: 0.72rem;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            margin-bottom: 6px;
        }}

        .failure-box ul {{
            padding-left: 18px;
            color: #991b1b;
        }}

        .failure-box li {{
            margin-bottom: 2px;
        }}

        /* Eye diagram figure */
        .card-visual {{
            display: flex;
            flex-direction: column;
            align-items: center;
            border: 1px solid #eee;
            border-radius: 4px;
            overflow: hidden;
            background: #fafafa;
        }}

        .card-visual img {{
            width: 100%;
            height: auto;
            max-height: 360px;
            object-fit: contain;
            display: block;
        }}

        .card-visual figcaption {{
            font-size: 0.75rem;
            color: #999;
            padding: 6px 0 8px;
        }}

        /* ── Footer ───────────────────────────────────────── */
        footer {{
            margin-top: 56px;
            padding-top: 20px;
            border-top: 1px solid #e5e5e5;
            font-size: 0.75rem;
            color: #aaa;
        }}
    </style>
</head>
<body>
    <div class="container">
        <header>
            <h1>Design Validation Report</h1>
            <p class="subtitle">Digital Communication Link Characterization &amp; Verification</p>
            <div class="verdict {"verdict-pass" if overall_status == "PASS" else "verdict-fail"}">
                Overall: {overall_status}
            </div>
        </header>
        
        <div class="summary">
            <div class="summary-item">
                <span class="label">Total</span>
                <span class="number">{total_scenarios}</span>
            </div>
            <div class="summary-item">
                <span class="label">Passed</span>
                <span class="number pass">{passed_scenarios}</span>
            </div>
            <div class="summary-item">
                <span class="label">Failed</span>
                <span class="number {"fail" if failed_scenarios > 0 else ""}">{failed_scenarios}</span>
            </div>
        </div>
        
        <section class="table-wrap">
            <h2>Results Summary</h2>
            <table>
                <thead>
                    <tr>
                        <th>Scenario</th>
                        <th>Status</th>
                        <th>BER</th>
                        <th>Eye Height</th>
                        <th>Eye Width</th>
                        <th>Jitter RMS</th>
                        <th>SNR</th>
                    </tr>
                </thead>
                <tbody>
                    {rows_html}
                </tbody>
            </table>
        </section>
        
        <h2>Detailed Scenarios</h2>
        {cards_html}

        <footer>
            Generated by validation-framework
        </footer>
    </div>
</body>
</html>
"""
    os.makedirs(os.path.dirname(report_path), exist_ok=True)
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(html_content)
