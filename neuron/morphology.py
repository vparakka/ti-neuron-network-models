"""
15-compartment Layer 5 pyramidal cell morphology.
Simplified from Hay et al. 2011.

2026-10-02 model package: copy of morphology.py with the geometry inconsistency fixed (user request: "Fix only
the geometry inconsistency. Make the centre spacing match the lengths."). Where a compartment's centre was
farther from its parent's centre than half their two lengths allow, it is moved toward the parent, along the
same direction, to exactly that distance, and its subtree moves with it; all other offsets are kept. Lengths,
diameters, tree, cm and Ra are unchanged. Also returned: path distance of each compartment centre from the
soma centre along the tree, and the longest apical path (to the far end of the farthest apical tip), which
Hay's code uses to normalise the Ih distribution, and apical_origin, the path distance of the start of the
apical trunk from the soma centre: Hay's code measures every apical distance from there (getLongestBranch and
locateSites call `apic distance()`, which puts the origin at apic[0](0)). Original unchanged.
"""

import numpy as np

# Compartment indices
SOMA = 0
AIS_PROX = 1
AIS_DIST = 2
APICAL_BASE = 3  # 3-7: apical trunk
APICAL_END = 7
TUFT1 = 8
TUFT2 = 9
TUFT3 = 10
BASAL1A = 11
BASAL1B = 12
BASAL2A = 13
BASAL2B = 14

N_COMP = 15 

# Region tags
REGION_SOMA = 0
REGION_AIS = 1
REGION_APICAL = 2
REGION_TUFT = 3
REGION_BASAL = 4


def build_morphology():
    """Return morphology arrays for the 15-compartment cell.

    Returns dict with:
        length: (15,) compartment lengths in um
        diam: (15,) diameters in um
        x_pos: (15,) position along somatodendritic axis in um
        y_pos: (15,) lateral position in um
        region: (15,) integer region tag
        parent: (15,) parent compartment index (-1 for soma)
        cm: (15,) specific membrane capacitance uF/cm2
        Ra: axial resistivity ohm·cm
    """
    length = np.zeros(N_COMP)
    diam = np.zeros(N_COMP)
    x_pos = np.zeros(N_COMP)
    y_pos = np.zeros(N_COMP)
    region = np.zeros(N_COMP, dtype=np.int32)
    parent = np.full(N_COMP, -1, dtype=np.int32)
    cm = np.zeros(N_COMP)

    # Soma
    length[0] = 20.0;  diam[0] = 20.0
    x_pos[0] = 0.0;    y_pos[0] = 0.0
    region[0] = REGION_SOMA; cm[0] = 1.0

    # AIS proximal
    length[1] = 25.0;  diam[1] = 1.5
    x_pos[1] = -22.5;  y_pos[1] = 0.0
    region[1] = REGION_AIS; parent[1] = 0; cm[1] = 1.0

    # AIS distal
    length[2] = 25.0;  diam[2] = 1.0
    x_pos[2] = -47.5;  y_pos[2] = 0.0
    region[2] = REGION_AIS; parent[2] = 1; cm[2] = 1.0

    # Apical trunk: 5 compartments, 160 um each, taper 5→2 um
    apical_diams = np.linspace(5.0, 2.0, 5)
    for i in range(5):
        idx = 3 + i
        length[idx] = 160.0
        diam[idx] = apical_diams[i]
        x_pos[idx] = 90.0 + i * 160.0  # starts at 90 um from soma center
        y_pos[idx] = 0.0
        region[idx] = REGION_APICAL
        parent[idx] = 0 if i == 0 else (idx - 1)
        cm[idx] = 2.0

    # Apical tuft branches (connect to end of apical trunk, comp 7)
    length[8] = 100.0;  diam[8] = 1.0
    x_pos[8] = 880.0;   y_pos[8] = -50.0
    region[8] = REGION_TUFT; parent[8] = 7; cm[8] = 2.0

    length[9] = 100.0;  diam[9] = 0.8
    x_pos[9] = 980.0;   y_pos[9] = -100.0
    region[9] = REGION_TUFT; parent[9] = 8; cm[9] = 2.0

    length[10] = 100.0; diam[10] = 0.7
    x_pos[10] = 880.0;  y_pos[10] = 50.0
    region[10] = REGION_TUFT; parent[10] = 7; cm[10] = 2.0

    # Basal dendrites
    length[11] = 100.0; diam[11] = 2.0
    x_pos[11] = -30.0;  y_pos[11] = -75.0
    region[11] = REGION_BASAL; parent[11] = 0; cm[11] = 2.0

    length[12] = 100.0; diam[12] = 1.5
    x_pos[12] = -30.0;  y_pos[12] = -150.0
    region[12] = REGION_BASAL; parent[12] = 11; cm[12] = 2.0

    length[13] = 100.0; diam[13] = 2.0
    x_pos[13] = -30.0;  y_pos[13] = 75.0
    region[13] = REGION_BASAL; parent[13] = 0; cm[13] = 2.0

    length[14] = 100.0; diam[14] = 1.5
    x_pos[14] = -30.0;  y_pos[14] = 150.0
    region[14] = REGION_BASAL; parent[14] = 13; cm[14] = 2.0

    Ra = 100.0  # ohm·cm

    # 2026-10-02: fix centre spacings that exceed half the two lengths; path distances
    x_orig, y_orig = x_pos.copy(), y_pos.copy()
    x_pos, y_pos = fix_spacing(length, x_pos, y_pos, parent)
    path_dist = path_distances(length, parent)
    apical = (region == REGION_APICAL) | (region == REGION_TUFT)
    is_tip = np.array([not np.any(parent == i) for i in range(N_COMP)])
    max_path_apical = float(np.max((path_dist + length / 2.0)[apical & is_tip]))
    trunk0 = int(np.flatnonzero((region == REGION_APICAL) & (parent == 0))[0])  # first trunk compartment
    apical_origin = float(path_dist[trunk0] - length[trunk0] / 2.0)  # start of the trunk (Hay's apic[0](0))

    return dict(
        length=length, diam=diam, x_pos=x_pos, y_pos=y_pos,
        region=region, parent=parent, cm=cm, Ra=Ra,
        x_pos_orig=x_orig, y_pos_orig=y_orig, path_dist=path_dist, max_path_apical=max_path_apical,
        apical_origin=apical_origin
    )


def fix_spacing(length, x_pos, y_pos, parent):
    """2026-10-02. Parents come before children (parent[i] < i). For each compartment, the offset from its
    parent's original centre is kept, except that it is shortened, along the same direction, to half the two
    lengths if it is longer; the compartment is then placed at its parent's new centre plus that offset."""
    x_new, y_new = x_pos.copy(), y_pos.copy()
    for i in range(1, len(length)):
        p = parent[i]
        dx, dy = x_pos[i] - x_pos[p], y_pos[i] - y_pos[p]
        dist, allowed = np.hypot(dx, dy), (length[i] + length[p]) / 2.0
        if dist > allowed:
            dx, dy = dx * allowed / dist, dy * allowed / dist
        x_new[i], y_new[i] = x_new[p] + dx, y_new[p] + dy
    return x_new, y_new


def path_distances(length, parent):
    """2026-10-02. Path distance (um) of each compartment centre from the soma centre along the tree."""
    d = np.zeros(len(length))
    for i in range(1, len(length)):
        p = parent[i]
        d[i] = d[p] + (length[p] + length[i]) / 2.0
    return d


def compute_geometry(morph):
    """Compute derived geometry: surface area, cross-section area, axial conductance.

    Returns dict with:
        area: (15,) membrane surface area in cm2
        axial_g: (15,) axial conductance to parent in mS
    """
    L = morph['length']  # um
    d = morph['diam']    # um
    Ra = morph['Ra']     # ohm·cm
    parent = morph['parent']

    N_COMP = len(morph['length'])


    if np.any(L <= 0) or np.any(d <= 0):
        raise ValueError("morph['length'] and morph['diam'] must be strictly positive for every compartment")

    # Surface area = pi * d * L (um2) → cm2 (1 um = 1e-4 cm)
    area = np.pi * d * L * 1e-8  # cm2

    # Axial conductance: series resistance of half-compartments
    # R_half = (L/2) * Ra / (pi * (d/2)^2)  in ohm (with L,d in cm)
    # g_axial = 1 / (R_half_i + R_half_p) in S → *1e3 for mS
    axial_g = np.zeros(N_COMP)
    for i in range(N_COMP):
        p = parent[i]
        if p < 0:
            continue
        # Half-compartment resistances (ohm)
        Li_cm = L[i] * 1e-4 / 2.0
        Lp_cm = L[p] * 1e-4 / 2.0
        Ai = np.pi * (d[i] * 1e-4 / 2.0)**2  # cross-section area cm2
        Ap = np.pi * (d[p] * 1e-4 / 2.0)**2
        R_i = Ra * Li_cm / Ai  # ohm
        R_p = Ra * Lp_cm / Ap
        axial_g[i] = (1.0 / (R_i + R_p)) * 1e3  # mS

    return dict(area=area, axial_g=axial_g)
