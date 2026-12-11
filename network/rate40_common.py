#!/usr/bin/env python3
"""TI_pyramidal's indefinite-firing test, for the VC2010 40 Hz scan (added 2026-10-18).

Constants and repeat_check: verbatim copies of neuron/burnin.py (repeat_check with its
docstring shortened). status() and whole_cycle_rate(): the logic of TI_pyramidal/rate40_2026_10_07/
rate40_scan.run_one. Times in s from the start of the burn-in (after the 0.5 s settle); a spike's
time is the start of the step in which the detector crossing is found (as simulate_sections).
selftest() runs this copy and TI_pyramidal's own repeat_check on the same inputs (only where TI_pyramidal's
module imports, i.e. in the GPU venv) and checks the constants.
"""
import numpy as np

SETTLE = 0.5           # s
RUN = 20.0             # s, first part of the burn-in
CHUNK = 5.0            # s, extension step while firing but not yet repeating
RUN_MAX = 120.0        # s, longest burn-in after the settle
LATE = 5.0             # s, final window for the rate and the drift check
RATE_TARGET = 2.0      # Hz
N_LAST = 10            # spikes checked cycle to cycle
P_MAX = 8              # longest cycle (spikes) allowed
TOL_FACTOR = 4.0
TOL_ABS = 1e-12
TOL_REL = 1e-9
RATE_MIN = 40.0        # Hz (rate40_scan)
I_TOL = 1e-4           # nA, final bracket width (rate40_scan)


def repeat_check(spike_times, sections, bounds, run, late=LATE,
                 n_last=N_LAST, p_max=P_MAX):
    """Does the state at the spikes repeat? Copy of
    burnin.repeat_check."""
    n = len(spike_times)
    out = dict(cycle_p=0, dev_cycle=np.inf, dev_late=np.inf,
               worst_comp=-1, worst_var=-1, repeats=False)
    if n < n_last + p_max:
        return out

    def scaled(a, b):
        tol = (TOL_FACTOR * (bounds[a] + bounds[b]) + TOL_ABS
               + TOL_REL * np.abs(sections[a]))
        return np.abs(sections[a] - sections[b]) / tol

    best = None
    for p in range(1, p_max + 1):
        devs = [scaled(m, m - p) for m in range(n - n_last, n)]
        worst = max(float(d.max()) for d in devs)
        if best is None or worst < best[0]:
            best = (worst, p, devs)
    dev_cycle, p, devs = best

    late_idx = np.flatnonzero(spike_times > run - late)
    dev_late, d_late = np.inf, None
    if late_idx.size:
        first = n - 1 - p * ((n - 1 - late_idx[0]) // p)
        if first < n - 1:
            d_late = scaled(n - 1, first)
            dev_late = float(d_late.max())

    candidates = devs + ([d_late] if d_late is not None else [])
    worst_d = max(candidates, key=lambda d: d.max())
    wc, wv = np.unravel_index(int(np.argmax(worst_d)), worst_d.shape)
    out.update(cycle_p=p, dev_cycle=dev_cycle, dev_late=dev_late,
               worst_comp=int(wc), worst_var=int(wv),
               repeats=bool(dev_cycle <= 1.0 and dev_late <= 1.0))
    return out


def status(rate_count, res, n_ext, n_ext_max, buffer_full=False):
    """rate40_scan.run_one's status after a check, or None (extend by CHUNK)."""
    if buffer_full:
        return 'buffer_full'
    if rate_count >= RATE_TARGET and res['repeats']:
        return 'settled'
    if rate_count < RATE_TARGET:
        return 'stopped'
    if n_ext >= n_ext_max:
        return 'unsettled'
    return None


def whole_cycle_rate(spikes, t_end, cycle_p, late=LATE):
    """rate40_scan.run_one's rate: k / (t[-1] - t[-1-k]) over the last `late` s, k = p x whole cycles."""
    late_sp = spikes[spikes > t_end - late]
    p = max(int(cycle_p), 1)
    k = p * ((len(late_sp) - 1) // p) if len(late_sp) > 1 else 0
    return (float(k / (late_sp[-1] - late_sp[-1 - k])) if k > 0 else 0.0), late_sp


def selftest(ti_dir):
    """Compare with TI_pyramidal's burnin (constants; repeat_check on random and periodic inputs)."""
    import sys
    sys.path.insert(0, ti_dir)
    import burnin as bi
    for k in ('SETTLE', 'RUN', 'CHUNK', 'RUN_MAX', 'LATE', 'RATE_TARGET', 'N_LAST', 'P_MAX', 'TOL_FACTOR',
              'TOL_ABS', 'TOL_REL'):
        assert getattr(bi, k) == globals()[k], k
    rng = np.random.default_rng(0)
    for case in range(6):
        n = 40
        st = np.sort(rng.uniform(0, 20, n))
        base = rng.normal(size=(3, 5, 4))
        sec = np.array([base[i % (case % 3 + 1)] + (rng.normal(size=(5, 4)) * 1e-9 if case > 2 else 0)
                        for i in range(n)])
        bnd = np.abs(rng.normal(size=(n, 5, 4))) * 1e-9
        a, b = repeat_check(st, sec, bnd, 20.0), bi.repeat_check(st, sec, bnd, 20.0)
        assert a == b, (case, a, b)
    return True
