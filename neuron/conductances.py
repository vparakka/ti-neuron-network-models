"""
Channel densities, passive parameters and Ca2+ dynamics of the 2026-10-02 model package.

User requests (2026-10-02): "Option A, retune toward Hay" and "Dendritic channels, moved to Hay's Figure 4
values", with the user's choices:
  soma        Hay et al. 2011 Figure 4 model: ModelDB 139653 models/L5PCbiophys3.hoc, somatic section
              (= paper Table 3)
  AIS         Hay et al. 2011 model with AP initiation in the axon: L5PCbiophys4.hoc, axonal section
              (= paper Table S2), on both AIS compartments ("channels were distributed uniformly", Text S1)
  apical+tuft Figure 4 model, apical section (biophys3 lines 47-69; Hay's "apic" sections include the tuft):
              NaTa_t, SKv3_1, Im, SK_E2 uniform; Ca_LVAst and Ca_HVA as Hay's step ("hot" zone between 685 and
              885 um of path distance from the soma, 1x inside, 0.01x and 0.1x outside); Ih as Hay's code
              distribution, normalised by the longest apical path of this morphology
  basal       Figure 4 model, basal section (biophys3 lines 71-76): Ih and leak only
  leak        Hay's values everywhere (biophys3; biophys4 axon for the AIS); e_pas = -90 mV
  Ca2+        Hay's CaDynamics_E2 gamma and decay (biophys3 soma and apical; biophys4 axon for the AIS). The basal
              dendrites have no Ca2+ channels; they are given the apical values, which then have no effect.
Apical distances are path distances from the start of the apical trunk, as in Hay's code: distribute_channels
calls getLongestBranch, which runs `apic distance()` and so puts the origin at apic[0](0) before the distances are
taken; the normalising length (maxLength) is the longest path from there to an apical tip end. In this morphology the
trunk starts at the soma's edge, morphology apical_origin = 10 um from the soma centre.

Hay's values are stored exactly as written in his hoc files (S/cm2, with the hoc line number) and converted:
1 S/cm2 = 1e3 mS/cm2 = 1e4 pS/um2. Hay doubled every dendritic density in his code to account for spines and
lists half the code value in Tables 2-3 ("all dendritic conductance densities were doubled, although reported
here in actual (not doubled) value"); this cell has cm = 2 in the dendrites, as Hay, so the code values are used.
Two values differ between Hay's paper and his code: somatic Ih (paper "gsoma = 1 pS/um2", biophys3 0.0002 S/cm2
= 2 pS/um2) and the Ih length scale (paper e^(x/323) with x in um; code e^(3.6161 d/maxLength)); the code
values are used, as for every other parameter.

TUNED: multiplicative factors on these values, found by tune.py inside Hay's Table 2 limits
(user's choice: tune only if Hay's values miss the Table 1 targets). Empty = Hay's values unchanged.
"""
import numpy as np
from morphology import (N_COMP, REGION_SOMA, REGION_AIS, REGION_APICAL,
                                   REGION_TUFT, REGION_BASAL)

# CaDynamics_E2.mod: cai' = -(10000)*(ica*gamma/(2*FARADAY*depth)) - (cai - minCai)/decay
# with ica in mA/cm2 and depth = 0.1 um (biophys3/4 leave the default). The simulator uses I_Ca in uA/cm2:
FARADAY = 96485.33212   # C/mol
DEPTH = 0.1             # um
CA_FACTOR = 1e4 / (2.0 * FARADAY * DEPTH) * 1e-3   # mM/ms per uA/cm2 for gamma = 1 (= 5.182e-4)

CHANNELS = ('NaTa_t', 'Nap_Et2', 'SKv3_1', 'K_Pst', 'K_Tst', 'Im', 'Ca_HVA', 'Ca_LVAst', 'Ih', 'SK_E2')

# Hay's values, S/cm2 (ms for decay; gamma dimensionless). Channels not listed for a region are absent (0).
HAY = {
    # L5PCbiophys3.hoc, forsec $o1.somatic (lines 20-45); Im is not inserted at the soma
    'soma': dict(NaTa_t=2.04,          # :44 gNaTa_tbar_NaTa_t
                 Nap_Et2=0.00172,      # :43 gNap_Et2bar_Nap_Et2
                 SKv3_1=0.693,         # :39 gSKv3_1bar_SKv3_1
                 K_Pst=0.00223,        # :42 gK_Pstbar_K_Pst
                 K_Tst=0.0812,         # :41 gK_Tstbar_K_Tst
                 Ca_HVA=0.000992,      # :38 gCa_HVAbar_Ca_HVA
                 Ca_LVAst=0.00343,     # :37 gCa_LVAstbar_Ca_LVAst
                 Ih=0.0002,            # :33 gIhbar_Ih
                 SK_E2=0.0441,         # :40 gSK_E2bar_SK_E2
                 g_pas=0.0000338,      # :34 g_pas
                 gamma=0.000501,       # :36 gamma_CaDynamics_E2
                 decay=460.0),         # :35 decay_CaDynamics_E2
    # L5PCbiophys4.hoc, forsec $o1.axonal (lines 21-48)
    'ais': dict(NaTa_t=3.89618,        # :47
                Nap_Et2=0.005834,      # :46
                SKv3_1=0.473799,       # :42
                K_Pst=0.188851,        # :45
                K_Tst=0.077274,        # :44
                Im=0.013322,           # :37
                Ca_HVA=0.000222,       # :41
                Ca_LVAst=0.000813,     # :40
                Ih=0.0001,             # :35
                SK_E2=0.000047,        # :43
                g_pas=3e-5,            # :36
                gamma=0.000525,        # :39
                decay=277.300774),     # :38
    # L5PCbiophys3.hoc, forsec $o1.apical (lines 47-66) and distribute_channels (lines 67-69)
    'apical': dict(NaTa_t=0.0213,      # :63 gNaTa_tbar_NaTa_t
                   SKv3_1=0.000261,    # :62 gSKv3_1bar_SKv3_1
                   Im=0.0000675,       # :64 gImbar_Im
                   SK_E2=0.0012,       # :61 gSK_E2bar_SK_E2
                   Ca_LVAst=0.0187,    # :68 distribute_channels(..., 3, 1.0, 0.01, 685, 885, 0.0187)
                   Ca_HVA=0.000555,    # :69 distribute_channels(..., 3, 1.0, 0.1, 685, 885, 0.000555)
                   Ih=0.0002,          # :67 distribute_channels(..., 2, -0.8696, 3.6161, 0.0, 2.0870, 0.0002)
                   g_pas=0.0000589,    # :65 g_pas
                   gamma=0.000509,     # :60 gamma_CaDynamics_E2
                   decay=122.0),       # :59 decay_CaDynamics_E2
    # L5PCbiophys3.hoc, forsec $o1.basal (lines 71-76): Ih and leak only (Ca2+ dynamics: see the docstring)
    'basal': dict(Ih=0.0002,           # :74 gIhbar_Ih
                  g_pas=0.0000467,     # :75 g_pas
                  gamma=0.000509,
                  decay=122.0),
}
# Hay's distribution rules (L5PCtemplate.hoc calculate_distribution; biophys3 lines 67-69)
HOT_ZONE = (685.0, 885.0)          # um; type 3 step: inside if dist > 685 and dist < 885
HOT_OUTSIDE = dict(Ca_LVAst=0.01, Ca_HVA=0.1)   # outside / inside density
IH_DIST = (-0.8696, 3.6161, 0.0, 2.0870)        # type 2: value = a + d * exp(b * (dist/maxLength - c))
E_REV = dict(Na=50.0, K=-85.0, h=-45.0, pas=-90.0)   # biophys3: ena = 50, ek = -85, e_pas = -90; Ih.mod ehcn = -45

# Factors found by tune.py: {('soma' | 'ais' | 'apical', parameter): factor}. Empty = Hay's values.
# Tuned 2026-10-02 by tune.py (hay_retune_2026_10_02/tune_20261002_184032, best.json: generation 119, cost 6.1526 = distance 6.1526 (sum of ln(factor)^2); every gated Table 1 feature within 3 SD at dt 0.01 ms).
TUNED = {
    ('soma', 'NaTa_t'): 0.3934955574170407,
    ('soma', 'Nap_Et2'): 0.8798967026836201,
    ('soma', 'K_Pst'): 0.5960587505419925,
    ('soma', 'K_Tst'): 0.986729989514196,
    ('soma', 'SKv3_1'): 0.5987013307505615,
    ('soma', 'Ca_HVA'): 0.9113626077939561,
    ('soma', 'Ca_LVAst'): 0.6534860317244614,
    ('soma', 'SK_E2'): 0.6214206812118445,
    ('soma', 'decay'): 0.8019593352609422,
    ('soma', 'gamma'): 0.998003992015968,
    ('apical', 'NaTa_t'): 0.4797745068207256,
    ('apical', 'SKv3_1'): 1.345228182006116,
    ('apical', 'Ca_HVA'): 3.032658369054974,
    ('apical', 'Ca_LVAst'): 3.2806469028138805,
    ('apical', 'SK_E2'): 1.128123593381378,
    ('apical', 'Im'): 0.44254950298433315,
    ('apical', 'decay'): 1.203583111742123,
    ('apical', 'gamma'): 1.7094833308699704,
}


def S_cm2_to_mS_cm2(val):
    return val * 1e3


def region_values(tuned=None):
    """Hay's values with the tuning factors applied."""
    tuned = TUNED if tuned is None else tuned
    out = {r: dict(v) for r, v in HAY.items()}
    for (r, p), f in tuned.items():
        if r not in out or p not in out[r]:
            raise KeyError(f"tuning factor for unknown parameter {(r, p)}")
        out[r][p] = out[r][p] * f
    return out


def build_conductances(morph, tuned=None):
    """Densities for all 11 channel types, reversal potentials and Ca2+ dynamics.

    Returns (g, E, ca):
      g:  dict of (15,) arrays, mS/cm2, except g['pas'] in S/cm2 (as conductances.py; cell converts)
      E:  reversal potentials (mV)
      ca: dict of (15,) arrays: 'gamma' (Hay's gamma), 'decay' (ms)
    tuned: tuning factors (None = TUNED).
    """
    region = morph['region']
    dist = morph['path_dist'] - morph['apical_origin']           # from the start of the trunk (Hay's apic[0](0))
    max_len = morph['max_path_apical'] - morph['apical_origin']  # Hay's getLongestBranch("apic")
    hay = region_values(tuned)
    g = {name: np.zeros(N_COMP) for name in CHANNELS}
    g_pas = np.zeros(N_COMP)
    gamma = np.zeros(N_COMP)
    decay = np.zeros(N_COMP)
    a, b, c, d = IH_DIST

    for i in range(N_COMP):
        r = region[i]
        key = {REGION_SOMA: 'soma', REGION_AIS: 'ais', REGION_APICAL: 'apical',
               REGION_TUFT: 'apical', REGION_BASAL: 'basal'}[r]
        v = hay[key]
        for name in CHANNELS:
            g[name][i] = S_cm2_to_mS_cm2(v.get(name, 0.0))
        if key == 'apical':
            inside = HOT_ZONE[0] < dist[i] < HOT_ZONE[1]
            for name, out_factor in HOT_OUTSIDE.items():
                if not inside:
                    g[name][i] *= out_factor
            g['Ih'][i] = S_cm2_to_mS_cm2(v['Ih'] * (a + d * np.exp(b * (dist[i] / max_len - c))))
        g_pas[i] = v['g_pas']
        gamma[i] = v['gamma']
        decay[i] = v['decay']

    g['pas'] = g_pas
    return g, dict(E_REV), dict(gamma=gamma, decay=decay)
