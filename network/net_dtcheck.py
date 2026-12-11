#!/usr/bin/env python3
"""Field-on dt check (protocol A) of TI_pyramidal's dtcheck.py, adapted to the VC2010 port and run on
the GPU port vc2010_gpu.py (added 2026-10-15; choices of the user, 2026-10-15).

Models: isolated RS, FS and LTS cells, and the noise-free network (NET spec of vc2010_export.py:
recurrent synapses kept, no light drive, Gfluct2 fluctuations off; the noise draws new random numbers every
step, so runs at different dt could not be compared spike for spike). All at vc.CELSIUS (36 degC).
Protocol A, as in dtcheck: finitialize(-65 mV), 0.1 s without field, then 1.0 s of TI: two fields of
amplitude E/2 along the axis (E = peak of the sum, as TI_pyramidal's E_field), carriers F1 and F1 + beat.
Spikes: soma(1) crossing 0 mV (VC2010's NetCon detector), counted after a 0.1 s discard from the field onset;
in the network, counted per population (RS, FS, LTS).
Points, per model (16, as in dtcheck): beats 0, 20 and 150 Hz at indices k0, k0+2, k0+3, k0+4 and
k0+6 of run_grid's field grid (GRID_K: np.round(np.logspace(1, log10(800), 30), 1), extended upward with the
same step), plus 20 Hz at k0+6 along +x; k0 = the lowest index with >= 1 counted spike (network: in the RS
population) at 20 Hz along +y at the reference dt (survey of net_dtcheck_all.py). These are
TI_pyramidal's offsets: its points 323.1, 437.1, 508.4, 591.3 and 800 V/m are indices 23, 25, 26, 27, 29, and
323.1 V/m was its threshold for a 20 Hz beat.
Reference dt: the smallest dt checked (user's choice). Tolerance per point (and population), as in
dtcheck: the largest change in the reference count when the onset is shifted by 1/4, 1/2 and 3/4 of
the envelope period (carrier period for a 0 Hz beat), at least 1 spike, and at least REL_FLOOR (10 %) of the
reference count. A dt passes a model when every point passes, and passes when every model passes.
"""
import math

import numpy as np

import vc2010_gpu as gpu

F1 = 1000.0                 # Hz, first carrier (as dtcheck / run_grid)
SETTLE_A = 100.0            # ms, field-free settle (0.1 s)
RUN = 1000.0                # ms of TI (1.0 s)
DISCARD = 100.0             # ms after onset (0.1 s, analysis.compute_firing_rate)
REL_FLOOR = 0.10            # relative floor of the tolerance (dtcheck, user's choice 2026-10-03)
SHIFTS = (0.25, 0.5, 0.75)  # onset shifts, fractions of the envelope (carrier) period
BEATS = (0.0, 20.0, 150.0)
OFFSETS = (0, 2, 3, 4, 6)   # grid offsets of TI_pyramidal's points from its 20 Hz threshold (index 23)
SURVEY_BEAT = 20.0
K_GRID, K_MAX = 30, 49      # run_grid's 30 values; extension to index 49 (about 16 kV/m)
DT_VALUES = (0.00003125, 0.0000625, 0.000125, 0.00025,                       # below 0.25 us (user)
             0.0005, 0.00075, 0.001, 0.0015, 0.002, 0.0025, 0.003, 0.004,   # TI_pyramidal's 18 scan values
             0.005, 0.0075, 0.01, 0.015, 0.02, 0.025, 0.03, 0.04, 0.05, 0.075, 0.1)   # + 0.025 (VC2010 paper)
DT_REF = min(DT_VALUES)
MODELS = ('RS', 'FS', 'LTS', 'NET')
POPS = ('RS', 'FS', 'LTS')
TOL_METHOD = ("automatic, per point (and population): the largest change in the reference-dt spike count when "
              "the TI onset is shifted by 1/4, 1/2 and 3/4 of the envelope period (carrier period for a 0 Hz beat), "
              "and at least 1 spike, and at least %.0f%% of the reference count" % (100 * REL_FLOOR))


def grid_value(k):
    """Index k of run_grid's field grid (V/m); k >= 30 continues the same log step above 800 V/m."""
    if k < K_GRID:
        return float(np.round(np.logspace(np.log10(10), np.log10(800), K_GRID), 1)[k])
    step = (np.log10(800) - np.log10(10)) / (K_GRID - 1)
    return float(np.round(10 ** (np.log10(10) + k * step), 1))


def points_from_k0(k0):
    """The 16 protocol-A points (axis, beat, E) for threshold index k0."""
    pts = [('y', b, grid_value(k0 + o)) for b in BEATS for o in OFFSETS]
    return pts + [('x', SURVEY_BEAT, grid_value(k0 + OFFSETS[-1]))]


def shift_ms(beat, frac):
    period = 1.0 / beat if beat > 0 else 1.0 / F1      # s, as dtcheck._shifts
    return frac * period * 1000.0


def pop_index(sp):
    return np.array([int(x) for x in sp['raw']['cell_type']])          # 0 RS, 1 FS, 2 LTS


def counts(res, sp):
    """Counted spikes per simulation and population: array [sim, 3] (absent populations are 0)."""
    ct = pop_index(sp)
    out = np.zeros((len(res['spikes']), 3), np.int64)
    for k, cells in enumerate(res['spikes']):
        for c, s in enumerate(cells):
            out[k, ct[c]] += int(np.sum(s - res['t_on'][k] > DISCARD))
    return out


def run_points(sp, points, dt, fracs=(0.0,)):
    """Protocol A at every point and onset shift: counts [point, shift, population], GPU wall time (s)."""
    sims = [dict(E=E, beat=b, f1=F1, axis=ax, shift_ms=shift_ms(b, f)) for (ax, b, E) in points for f in fracs]
    res = gpu.protocol_a(sp, sims, dt, SETTLE_A, RUN)
    return counts(res, sp).reshape(len(points), len(fracs), 3), res['wall_s']


def run_points_multi(groups, dt, fracs=(0.0,)):
    """run_points for several models at once (concurrent GPU batches).
    groups: {model: (spec, points)}. Returns {model: (counts [point, shift, population], GPU wall s)}."""
    names = list(groups)
    gl = []
    for m in names:
        sp, points = groups[m]
        gl.append(dict(sp=sp, sims=[dict(E=E, beat=b, f1=F1, axis=ax, shift_ms=shift_ms(b, f))
                                    for (ax, b, E) in points for f in fracs]))
    res = gpu.run_protocol_a(gl, dt, SETTLE_A, RUN)
    return {m: (counts(r, groups[m][0]).reshape(len(groups[m][1]), len(fracs), 3), r['wall_s'])
            for m, r in zip(names, res)}


def evaluate(ref_all, at_dt):
    """ref_all [point, 1 + len(SHIFTS), pop] at the reference dt (shift 0 first); at_dt [point, 1, pop].
    Returns the arrays of dtcheck (per point and population) and the pass flag."""
    ref = ref_all[:, 0, :]
    shifted = ref_all[:, 1:, :]
    tol = np.maximum(1, np.abs(shifted - ref[:, None, :]).max(axis=1, initial=0)).astype(float)
    tol = np.maximum(tol, REL_FLOOR * ref)
    diff = np.abs(at_dt[:, 0, :] - ref)
    ok = diff <= tol
    return dict(n_ref=ref, n_ref_shift=shifted, n_dt=at_dt[:, 0, :], tol=tol, diff=diff, ok=ok,
                passed=bool(ok.all()))


def table(model, points, ev, pops):
    """Printed table, one row per point (and population for the network)."""
    lines = ['  %-4s field  beat (Hz)  E (V/m)  pop    ref     dt  |diff|    tol  ok' % model]
    for p, (ax, b, E) in enumerate(points):
        for j in pops:
            lines.append('  %-4s %-5s %9.0f %8.1f  %-4s %6d %6d %7d %6.1f  %s' % (
                model, {'y': 'para', 'x': 'perp'}[ax], b, E, POPS[j], ev['n_ref'][p, j], ev['n_dt'][p, j],
                ev['diff'][p, j], ev['tol'][p, j], 'yes' if ev['ok'][p, j] else 'NO'))
    return '\n'.join(lines)


def check_math():
    """TI_pyramidal's grid values at its point indices, and the extension, for the record."""
    assert [grid_value(k) for k in (23, 24, 25, 26, 27, 29)] == [323.1, 375.8, 437.1, 508.4, 591.3, 800.0]
    assert math.isclose(grid_value(49), 16427.4, rel_tol=1e-4)
    return True
