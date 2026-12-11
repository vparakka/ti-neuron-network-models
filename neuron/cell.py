# 2026-10-02 model package: copy of cell_2026_09_24.py using conductances (Hay soma and AIS, Hay leak
# and Ca2+ dynamics) and channels. Original unchanged.
"""
Cell assembly: combine morphology, conductances, geometry into a flat
parameter structure suitable for Numba-compiled simulation.
"""
import numpy as np
from morphology import build_morphology, compute_geometry, N_COMP
from conductances import build_conductances, CA_FACTOR


def build_cell(tuned=None):
    """Assemble cell parameters into flat arrays for the simulator.

    tuned: tuning factors passed to conductances.build_conductances (None = its TUNED).

    Returns a dict of arrays (all float64) that can be passed to numba functions.
    """
    morph = build_morphology()
    geom = compute_geometry(morph)
    g, E, ca = build_conductances(morph, tuned)

    area = geom['area']          # cm2
    axial_g = geom['axial_g']    # mS
    parent = morph['parent']
    cm = morph['cm']             # uF/cm2

    # The tree solver in simulator.step needs the soma first and every parent before its children
    n = parent.shape[0]
    if parent[0] != -1 or np.any(parent[1:] < 0) or np.any(parent[1:] >= np.arange(1, n)):
        raise ValueError("parent must satisfy parent[0] == -1 and 0 <= parent[i] < i for i >= 1 "
                         "(required by the tree solver in simulator.step)")

    # Pack conductance densities into a 2D array (N_COMP x 11)
    # Order: NaTa_t, Nap_Et2, SKv3_1, K_Pst, K_Tst, Im, Ca_HVA, Ca_LVAst, Ih, SK_E2, pas
    chan_names = ['NaTa_t', 'Nap_Et2', 'SKv3_1', 'K_Pst', 'K_Tst',
                  'Im', 'Ca_HVA', 'Ca_LVAst', 'Ih', 'SK_E2', 'pas']
    n_chan = len(chan_names)
    gbar = np.zeros((N_COMP, n_chan))
    for k, name in enumerate(chan_names):
        gbar[:, k] = g[name]

    # Convert g_pas from S/cm2 to mS/cm2 for consistency
    gbar[:, 10] *= 1e3  # pas: S/cm2 → mS/cm2

    return dict(
        n_comp=N_COMP,
        area=area,
        axial_g=axial_g,
        parent=parent.astype(np.int64),
        cm=cm,
        gbar=gbar,
        E_Na=E['Na'],
        E_K=E['K'],
        E_h=E['h'],
        E_pas=E['pas'],
        x_pos=morph['x_pos'],
        y_pos=morph['y_pos'],
        length=morph['length'],
        diam=morph['diam'],
        region=morph['region'].astype(np.int64),
        ca_gamma=ca['gamma'] * CA_FACTOR,  # 2026-10-02: mM/ms per uA/cm2 (Hay's gamma x 1e4/(2 F depth))
        ca_tau=ca['decay'].copy(),         # 2026-10-02: ms (Hay's decay)
        path_dist=morph['path_dist'],      # 2026-10-02: um from the soma centre along the tree
        max_path_apical=morph['max_path_apical'],  # 2026-10-02: longest apical path (um)
        apical_origin=morph['apical_origin'],      # 2026-10-02: start of the trunk (um from the soma centre)
    )


def init_state(cell, V0=-75.0):
    """Initialize state variables: V, gates, [Ca]_i.

    State layout per compartment (18 vars):
        0: V (mV)
        1: NaTa_m, 2: NaTa_h
        3: Nap_m, 4: Nap_h
        5: SKv3_m
        6: KPst_m, 7: KPst_h
        8: KTst_m, 9: KTst_h
        10: Im_m
        11: CaHVA_m, 12: CaHVA_h
        13: CaLVA_m, 14: CaLVA_h
        15: Ih_m
        16: SK_z
        17: Ca_i (mM)

    V0: initial membrane potential (mV); -75 as before by default (2026-10-02: argument added; Hay's
        protocols use v_init = -80)
    Returns: state array (N_COMP, 18)
    """
    from channels import (NaTa_t_m_inf, NaTa_t_h_inf, Nap_Et2_m_inf, Nap_Et2_h_inf,
                                     SKv3_1_m_inf, K_Pst_m_inf, K_Pst_h_inf, K_Tst_m_inf,
                                     K_Tst_h_inf, Im_m_inf, Ca_HVA_m_inf, Ca_HVA_h_inf,
                                     Ca_LVAst_m_inf, Ca_LVAst_h_inf, Ih_m_inf, SK_E2_z_inf)

    n = cell['n_comp']
    state = np.zeros((n, 18))
    ca0 = 1e-4  # mM

    for i in range(n):
        state[i, 0] = V0
        state[i, 1] = NaTa_t_m_inf(V0)
        state[i, 2] = NaTa_t_h_inf(V0)
        state[i, 3] = Nap_Et2_m_inf(V0)
        state[i, 4] = Nap_Et2_h_inf(V0)
        state[i, 5] = SKv3_1_m_inf(V0)
        state[i, 6] = K_Pst_m_inf(V0)
        state[i, 7] = K_Pst_h_inf(V0)
        state[i, 8] = K_Tst_m_inf(V0)
        state[i, 9] = K_Tst_h_inf(V0)
        state[i, 10] = Im_m_inf(V0)
        state[i, 11] = Ca_HVA_m_inf(V0)
        state[i, 12] = Ca_HVA_h_inf(V0)
        state[i, 13] = Ca_LVAst_m_inf(V0)
        state[i, 14] = Ca_LVAst_h_inf(V0)
        state[i, 15] = Ih_m_inf(V0)
        state[i, 16] = SK_E2_z_inf(ca0)
        state[i, 17] = ca0

    return state
