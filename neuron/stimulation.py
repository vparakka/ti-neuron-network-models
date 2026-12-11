"""
TI extracellular field computation.
"""
import numpy as np
import numba as nb


@nb.njit(cache=True)
def compute_vext(t, f1, f2, E_field, positions, n_comp):
    """Compute extracellular potential at each compartment.

    V_ext_j(t) = -E(t) * pos_j * 1e-3  (mV)
    where E(t) = (E_field/2)*sin(2*pi*f1*t) + (E_field/2)*sin(2*pi*f2*t)

    Args:
        t: time in seconds
        f1, f2: carrier frequencies (Hz)
        E_field: peak field strength (V/m)
        positions: (n_comp,) position array (x or y) in um
        n_comp: number of compartments
    Returns:
        vext: (n_comp,) extracellular potential in mV
    """
    E = (E_field / 2.0) * np.sin(2.0 * np.pi * f1 * t) + \
        (E_field / 2.0) * np.sin(2.0 * np.pi * f2 * t)
    vext = np.empty(n_comp)
    for i in range(n_comp):
        vext[i] = -E * positions[i] * 1e-3  # um * V/m * 1e-3 → mV
    return vext


@nb.njit(cache=True)
def compute_dvext_dt(t, f1, f2, E_field, positions, n_comp):
    """Analytic time derivative of V_ext for source term in cable equation.

    dV_ext_j/dt = -dE/dt * pos_j * 1e-3  (mV/ms)

    dE/dt = (E_field/2)*2*pi*f1*cos(2*pi*f1*t) + (E_field/2)*2*pi*f2*cos(2*pi*f2*t)

    Note: t in seconds, but we want mV/ms output, so multiply by 1e-3 (s→ms).
    """
    twopi = 2.0 * np.pi
    dEdt = (E_field / 2.0) * twopi * f1 * np.cos(twopi * f1 * t) + \
           (E_field / 2.0) * twopi * f2 * np.cos(twopi * f2 * t)
    dvext = np.empty(n_comp)
    for i in range(n_comp):
        # dV_ext/dt in mV/s = -dEdt * pos * 1e-3, then convert to mV/ms: *1e-3
        dvext[i] = -dEdt * positions[i] * 1e-3 * 1e-3  # mV/ms
    return dvext
