# 2026-10-07: copy of analysis.py (original unchanged) in which analyze_grid takes the TI duration from the
# .npz key 'ti_duration_s' (saved by run_grid since 2026-10-07); files without it are taken as 1 s.
"""
Analysis: firing rates, phase-locking, thresholds from grid search results.
"""
import numpy as np


def compute_firing_rate(spike_times, duration=1.0, discard=0.1):
    """Compute mean firing rate, discarding initial transient."""
    if len(spike_times) == 0:
        return 0.0
    valid = spike_times[spike_times > discard]
    return len(valid) / (duration - discard)


def compute_plv(spike_times, beat_freq, discard=0.1):
    """Compute phase-locking value (vector strength) to TI envelope.

    PLV = |mean(exp(i*phase))|
    phase = 2*pi*beat_freq*spike_time (mod 2*pi)

    Returns PLV, mean_phase, p_value (Rayleigh test).
    """
    if beat_freq <= 0 or len(spike_times) < 3:
        return 0.0, 0.0, 1.0

    valid = spike_times[spike_times > discard]
    n = len(valid)
    if n < 3:
        return 0.0, 0.0, 1.0

    phases = 2.0 * np.pi * beat_freq * valid
    phases = phases % (2.0 * np.pi)

    # Vector strength
    mean_vec = np.mean(np.exp(1j * phases))
    plv = np.abs(mean_vec)
    mean_phase = np.angle(mean_vec)

    # Rayleigh test: p ≈ exp(-n*R^2) for large n
    R2 = n * plv**2
    p_value = np.exp(-R2) * (1.0 + (2.0 * R2 - R2**2) / (4.0 * n))
    p_value = max(0.0, min(1.0, p_value))

    return plv, mean_phase, p_value


def find_threshold(rates, E_fields, rate_thresh=1.0):
    """Find minimum E-field for firing rate > threshold."""
    above = np.where(rates > rate_thresh)[0]
    if len(above) == 0:
        return np.inf
    return E_fields[above[0]]


def analyze_grid(results_file):
    """Analyze a grid search results file.

    Args:
        results_file: path to .npz file with keys:
            beat_freqs, E_fields, spike_times_list, f1

    Returns dict with rate_map, plv_map, threshold_curve.
    """
    data = np.load(results_file, allow_pickle=True)
    beat_freqs = data['beat_freqs']
    E_fields = data['E_fields']
    spike_data = data['spike_times']  # object array (n_beat, n_field)
    f1 = float(data['f1'])
    # 2026-10-07: seconds of TI per run; files written before 2026-10-07 have no such key and are 1 s runs
    duration = float(data['ti_duration_s']) if 'ti_duration_s' in data.files else 1.0

    n_beat = len(beat_freqs)
    n_field = len(E_fields)

    rate_map = np.zeros((n_beat, n_field))
    plv_map = np.zeros((n_beat, n_field))
    phase_map = np.zeros((n_beat, n_field))
    pval_map = np.ones((n_beat, n_field))

    for i in range(n_beat):
        for j in range(n_field):
            st = spike_data[i, j]
            if st is None:
                st = np.array([])
            rate_map[i, j] = compute_firing_rate(st, duration=duration)
            if beat_freqs[i] > 0:
                plv_map[i, j], phase_map[i, j], pval_map[i, j] = \
                    compute_plv(st, beat_freqs[i])

    # Threshold curve
    thresholds = np.array([find_threshold(rate_map[i], E_fields) for i in range(n_beat)])

    return dict(
        beat_freqs=beat_freqs, E_fields=E_fields,
        rate_map=rate_map, plv_map=plv_map, phase_map=phase_map,
        pval_map=pval_map, thresholds=thresholds
    )
