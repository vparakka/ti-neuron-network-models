#!/usr/bin/env python3
"""Export VC2010 models from NEURON for the GPU port, and NEURON reference runs (added 2026-10-15).

Models (each built alone, at vc.CELSIUS, with extracellular + tifield inserted at zero amplitude by
vc.Network.add_ti):
  RS, FS, LTS  one isolated cell: no noise, no synapses (Layer2_pyr moved to y + 535 um as in the
               network; the same cells as ti_dtcheck_2026_10_14.py)
  NET          vc.Network('fs_rs_lts', drive='none'): the 48 cells and their recurrent synapses; Gfluct2
               fluctuations off (std_e = std_i = 0; the mean conductances g_e0, g_i0 stay)

The spec holds what vc2010_gpu.py needs to repeat NEURON's fixed-step method:
  nodes        every NEURON node (segment centres, the zero-area 1-end of every section and the 0-end
               of the root), parents first within each cell; NEURON's matrix coefficients
               a = -100 rinv / area(parent), b = -100 rinv / area (zero-area nodes count as 100 um2);
               cm, field positions along +y and +x (as in add_ti), extracellular weights of the
               zero-area nodes (their vext is the xraxial-weighted mean of their neighbours)
  mechanisms   parameters per node (pas, na, kv, km, kca, ca, cad, ar, cat), ion reversal potentials,
               the E_Ca style (Nernst or fixed), GLOBAL parameters, TABLEs rebuilt as nocmodl builds them
  synapses     (NET) Exp2Syn / FDSExp2Syn instances that receive NetCons, the NetCons (pre cell,
               weight, delay), Gfluct2 instances (constant g_e0, g_i0)
  state        everything after finitialize(V_INIT) and fcurrent()

Usage (NEURON venv):
  vc2010_export.py spec MODEL OUT.npz
  vc2010_export.py ref MODEL JOBS.json OUT.npz      (runs for the GPU validation)
JOBS.json: {"dt": ms, "n_settle": steps, "n_run": steps, "rec_every": steps, "jobs": [{"E": V/m (peak),
"beat": Hz, "f1": Hz, "axis": "y"|"x", "shift_ms": ms, "iclamp": [nA, delay ms, dur ms] or null}, ...]}
Each run: finitialize(V_INIT), fcurrent(), n_settle steps with no field, then the field (amp1 = amp2 =
E/2, ton = t - shift) for n_run steps, as in net_dtcheck.py.
"""
import json
import math
import os
import sys
import types

sys.dont_write_bytecode = True
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import vc2010_net as vc
from neuron import h

AXES = {'y': (0.0, 1.0, 0.0), 'x': (1.0, 0.0, 0.0)}
CELL_TYPE = {'RS': 0, 'FS': 1, 'LTS': 2}
TEMPLATE = {'RS': 'Layer2_pyr', 'FS': 'Layer2_basket', 'LTS': 'Layer2_som'}
STATE_VARS = ('na_m', 'na_h', 'kv_n', 'km_n', 'kca_n', 'ca_m', 'ca_h', 'cad_ca', 'ar_m', 'cat_m', 'cat_h')
GLOBALS = ('tha_na', 'thi1_na', 'thi2_na', 'qa_na', 'qi_na', 'qinf_na', 'thinf_na', 'Ra_na', 'Rb_na', 'Rd_na',
           'Rg_na', 'temp_na', 'q10_na', 'vmin_na', 'vmax_na', 'tadj_na',
           'tha_kv', 'qa_kv', 'Ra_kv', 'Rb_kv', 'temp_kv', 'q10_kv', 'vmin_kv', 'vmax_kv', 'tadj_kv',
           'tha_km', 'qa_km', 'Ra_km', 'Rb_km', 'temp_km', 'q10_km', 'vmin_km', 'vmax_km', 'tadj_km',
           'Ra_kca', 'Rb_kca', 'caix_kca', 'temp_kca', 'q10_kca', 'tadj_kca',
           'vshift_ca', 'temp_ca', 'q10_ca', 'vmin_ca', 'vmax_ca', 'tadj_ca',
           'depth_cad', 'taur_cad', 'cainf_cad', 'erev_ar', 'usetable_na', 'usetable_kv', 'usetable_km',
           'usetable_ca', 'usetable_ar', 'usetable_cat')


def build(model):
    """The model's cells; extracellular + tifield inserted (amplitude 0)."""
    if model == 'NET':
        net = vc.Network('fs_rs_lts', drive='none', connections=True)
        for g in net.noise:
            g.std_e = g.std_i = 0.0
        net.add_ti(0.0, 0.0, 0.0, 0.0)
        return dict(obj=net, cells=net.cells, pop=list(net.pop), netcons=list(net.netcons), noise=list(net.noise))
    c = getattr(h, TEMPLATE[model])()
    if model == 'RS':
        c.position(0, 535, 0)
    obj = types.SimpleNamespace(cells=[c])
    obj.shape_mismatch = lambda: vc.Network.shape_mismatch(obj)
    vc.Network.add_ti(obj, 0.0, 0.0, 0.0, 0.0)
    return dict(obj=obj, cells=[c], pop=[model], netcons=[], noise=[])


def positions(sec, axis):
    """Segment-centre positions on the axis, computed as vc.Network.add_ti does."""
    u = np.asarray(AXES[axis], float) / np.linalg.norm(AXES[axis])
    arc = np.array([sec.arc3d(i) for i in range(sec.n3d())])
    pos = np.array([[sec.x3d(i), sec.y3d(i), sec.z3d(i)] for i in range(sec.n3d())]) @ u
    return [float(np.interp(seg.x * sec.L, arc, pos)) for seg in sec]


def set_axis(cells, axis):
    """Point the TI field along `axis` (sets tifield.pos as add_ti does for that axis)."""
    for c in cells:
        for sec in c.all:
            for seg, p in zip(sec, positions(sec, axis)):
                seg.tifield.pos = p


def node_table(cells):
    """NEURON's nodes, parents first within each cell. Returns a list of dicts and a key map."""
    nodes, key = [], {}

    def add(k, **kw):
        key[k] = len(nodes)
        nodes.append(kw)
        return key[k]

    for ci, c in enumerate(cells):
        secs = list(c.all)
        roots = [s for s in secs if s.parentseg() is None]
        if len(roots) != 1:
            raise RuntimeError('cell %d has %d root sections' % (ci, len(roots)))
        root = roots[0]
        order, stack = [], [root]
        while stack:                                   # depth first, parents before children
            s = stack.pop()
            order.append(s)
            stack.extend(reversed(list(s.children())))
        if len(order) != len(secs):
            raise RuntimeError('cell %d: unconnected sections' % ci)
        add((root.name(), 'x0'), cell=ci, sec=root, x=0.0, zero=True, parent=-1)
        for s in order:
            if s == root:
                par = key[(root.name(), 'x0')]
            else:
                ps = s.parentseg()
                if ps.x == 1.0:
                    par = key[(ps.sec.name(), 'x1')]
                elif ps.x == 0.0 and ps.sec == root:
                    par = key[(root.name(), 'x0')]
                else:
                    raise RuntimeError('%s attached at %s(%g): not handled' % (s.name(), ps.sec.name(), ps.x))
            for j, seg in enumerate(s):
                par = add((s.name(), j), cell=ci, sec=s, x=seg.x, zero=False, parent=par)
            add((s.name(), 'x1'), cell=ci, sec=s, x=1.0, zero=True, parent=par)
    return nodes, key


def seg_index(seg):
    """Index j of a segment in its section."""
    return min(int(seg.x * seg.sec.nseg), seg.sec.nseg - 1)


def exp2_factor(tau1, tau2):
    """Exp2Syn / FDSExp2Syn INITIAL: tau1 limit and the peak normalisation factor."""
    if tau1 / tau2 > 0.9999:
        tau1 = 0.9999 * tau2
    tp = (tau1 * tau2) / (tau2 - tau1) * math.log(tau2 / tau1)
    factor = -math.exp(-tp / tau1) + math.exp(-tp / tau2)
    return tau1, 1 / factor


# ---------------------------------------------------------------- TABLEs, rebuilt as nocmodl does
def trap0(v, th, a, q):
    if math.fabs((v - th) / q) > 1e-6:
        return a * (v - th) / (1 - math.exp(-(v - th) / q))
    return a * q


def rates_na(vm, G):
    a = trap0(vm, G['tha_na'], G['Ra_na'], G['qa_na'])
    b = trap0(-vm, -G['tha_na'], G['Rb_na'], G['qa_na'])
    tadj = G['q10_na'] ** ((G['celsius'] - G['temp_na']) / 10)
    mtau = 1 / tadj / (a + b)
    minf = a / (a + b)
    a = trap0(vm, G['thi1_na'], G['Rd_na'], G['qi_na'])
    b = trap0(-vm, -G['thi2_na'], G['Rg_na'], G['qi_na'])
    htau = 1 / tadj / (a + b)
    hinf = 1 / (1 + math.exp((vm - G['thinf_na']) / G['qinf_na']))
    return (minf, hinf, mtau, htau)


def rates_k(v, G, m):          # kv and km
    a = G['Ra_' + m] * (v - G['tha_' + m]) / (1 - math.exp(-(v - G['tha_' + m]) / G['qa_' + m]))
    b = -G['Rb_' + m] * (v - G['tha_' + m]) / (1 - math.exp((v - G['tha_' + m]) / G['qa_' + m]))
    tadj = G['q10_' + m] ** ((G['celsius'] - G['temp_' + m]) / 10)
    ntau = 1 / tadj / (a + b)
    ninf = a / (a + b)
    return (ninf, ntau)


def rates_ca(vm, G):
    tadj = G['q10_ca'] ** ((G['celsius'] - G['temp_ca']) / 10)
    a = 0.055 * (-27 - vm) / (math.exp((-27 - vm) / 3.8) - 1)
    b = 0.94 * math.exp((-75 - vm) / 17)
    mtau = 1 / tadj / (a + b)
    minf = a / (a + b)
    a = 0.000457 * math.exp((-13 - vm) / 50)
    b = 0.0065 / (math.exp((-vm - 15) / 28) + 1)
    htau = 1 / tadj / (a + b)
    hinf = a / (a + b)
    return (minf, hinf, mtau, htau)


def settables_ar(v, G):
    minf = 1 / (1 + math.exp((v + 75) / 5.5))
    mtau = 1 / (math.exp(-14.6 - 0.086 * v) + math.exp(-1.87 + 0.07 * v))
    return (minf, mtau)


def settables_cat(v, G):
    minf = 1 / (1 + math.exp((-v - 56) / 6.2))
    mtau = 0.204 + 0.333 / (math.exp((v + 15.8) / 18.2) + math.exp((-v - 131) / 16.7))
    hinf = 1 / (1 + math.exp((v + 80) / 4))
    if v < -81:
        htau = 0.333 * math.exp((v + 466) / 66.6)
    else:
        htau = 9.32 + 0.333 * math.exp((-v - 21) / 10.5)
    return (minf, mtau, hinf, htau)


def make_table(fn, tmin, tmax, n, G):
    """nocmodl: dx = (tmax - tmin)/n; mfac = 1/dx; x = tmin, x += dx, n + 1 entries."""
    dx = (tmax - tmin) / float(n)
    rows, x = [], tmin
    for _ in range(n + 1):
        rows.append(fn(x, G))
        x += dx
    return np.array(rows, dtype=np.float64), tmin, 1. / dx


def tables(G):
    out = {}
    for name, fn, lo, hi, n in (
            ('na', rates_na, G['vmin_na'], G['vmax_na'], 199),                 # minf, hinf, mtau, htau
            ('kv', lambda v, G: rates_k(v, G, 'kv'), G['vmin_kv'], G['vmax_kv'], 199),   # ninf, ntau
            ('km', lambda v, G: rates_k(v, G, 'km'), G['vmin_km'], G['vmax_km'], 199),
            ('ca', rates_ca, G['vmin_ca'], G['vmax_ca'], 199),                 # minf, hinf, mtau, htau
            ('ar', settables_ar, -120.0, 40.0, 641),                            # minf, mtau
            ('cat', settables_cat, -120.0, 40.0, 641)):                         # minf, mtau, hinf, htau
        t, tmin, mfac = make_table(fn, lo, hi, n, G)
        out['tab_' + name], out['tmin_' + name], out['mfac_' + name] = t, tmin, mfac
    return out


# ---------------------------------------------------------------- spec
def spec(model):
    m = build(model)
    cells = m['cells']
    h.celsius = vc.CELSIUS
    h.dt = vc.DT
    h.finitialize(vc.V_INIT)
    h.fcurrent()
    nodes, key = node_table(cells)
    N = len(nodes)
    f = {k: np.zeros(N) for k in ('area', 'rinv', 'cm', 'pos_y', 'pos_x', 'v', 'g_pas', 'e_pas', 'gbar_na',
                                  'vshift_na', 'gbar_kv', 'gbar_km', 'gbar_kca', 'gbar_ca', 'gbar_ar', 'gbar_cat',
                                  'ena', 'ek', 'eca', 'cai', 'cao', 'xraxial', 'xg') + STATE_VARS}
    has_cad = np.zeros(N, np.int32)
    eca_nernst = np.zeros(N, np.int32)
    posmap = {}
    for c in cells:
        for sec in c.all:
            posmap[sec.name()] = (positions(sec, 'y'), positions(sec, 'x'))
    for i, n in enumerate(nodes):
        s = n['sec']
        if n['zero']:
            f['area'][i] = 100.0                                   # NEURON's value for zero-area nodes
            f['rinv'][i] = 1.0 / s(1).ri() if n['parent'] >= 0 else 0.0
            f['v'][i] = s(n['x']).v
            continue
        seg = s(n['x'])
        j = seg_index(seg)
        f['area'][i], f['rinv'][i], f['cm'][i], f['v'][i] = seg.area(), 1.0 / seg.ri(), seg.cm, seg.v
        f['pos_y'][i], f['pos_x'][i] = posmap[s.name()][0][j], posmap[s.name()][1][j]
        if abs(f['pos_y'][i] - seg.tifield.pos) != 0.0:
            raise RuntimeError('position differs from tifield.pos at %s' % seg)
        f['xraxial'][i], f['xg'][i] = seg.xraxial[0], seg.xg[0]
        mech = {mm.name(): mm for mm in seg}
        if 'pas' in mech:
            f['g_pas'][i], f['e_pas'][i] = mech['pas'].g, mech['pas'].e
        if 'na' in mech:
            f['gbar_na'][i], f['vshift_na'][i] = mech['na'].gbar, mech['na'].vshift
            f['na_m'][i], f['na_h'][i] = mech['na'].m, mech['na'].h
        for mn in ('kv', 'km', 'kca'):
            if mn in mech:
                f['gbar_' + mn][i], f[mn + '_n'][i] = mech[mn].gbar, mech[mn].n
        if 'ca' in mech:
            f['gbar_ca'][i], f['ca_m'][i], f['ca_h'][i] = mech['ca'].gbar, mech['ca'].m, mech['ca'].h
        if 'cad' in mech:
            has_cad[i], f['cad_ca'][i] = 1, mech['cad'].ca
        if 'ar' in mech:
            f['gbar_ar'][i], f['ar_m'][i] = mech['ar'].gbar, mech['ar'].m
        if 'cat' in mech:
            f['gbar_cat'][i], f['cat_m'][i], f['cat_h'][i] = mech['cat'].gbar, mech['cat'].m, mech['cat'].h
        if 'na_ion' in mech:
            f['ena'][i] = seg.ena
        if 'k_ion' in mech:
            f['ek'][i] = seg.ek
        if 'ca_ion' in mech:
            f['eca'][i], f['cai'][i], f['cao'][i] = seg.eca, seg.cai, seg.cao
            eca_nernst[i] = (int(h.ion_style('ca_ion', sec=s)) >> 5) & 1      # eadvance bit
    parent = np.array([n['parent'] for n in nodes], np.int32)
    zero = np.array([n['zero'] for n in nodes], np.int32)
    a = np.zeros(N)
    b = np.zeros(N)
    for i in range(N):
        if parent[i] >= 0:
            a[i] = -1.e2 * f['rinv'][i] / f['area'][parent[i]]
            b[i] = -1.e2 * f['rinv'][i] / f['area'][i]
    # vext of a zero-area node: xraxial-weighted mean of its neighbours (no xg at zero-area nodes)
    xw_ptr, xw_idx, xw_w = [0], [], []
    for i in range(N):
        if zero[i]:
            nb = ([parent[i]] if parent[i] >= 0 else []) + [k for k in range(N) if parent[k] == i]
            w = []
            for k in nb:
                s = nodes[k]['sec']
                w.append(1.0 / (f['xraxial'][k] * s.L / (2 * s.nseg)))
            xw_idx += nb
            xw_w += list(np.array(w) / np.sum(w))
        xw_ptr.append(len(xw_idx))
    cell_of = np.array([n['cell'] for n in nodes], np.int32)
    C = len(cells)
    cell_start = np.array([min(i for i in range(N) if cell_of[i] == c) for c in range(C)], np.int32)
    cell_end = np.array([max(i for i in range(N) if cell_of[i] == c) + 1 for c in range(C)], np.int32)
    det_node = np.array([key[(c.soma.name(), 'x1')] for c in cells], np.int32)
    soma_node = np.array([key[(c.soma.name(), 0)] for c in cells], np.int32)
    # synapses (NET)
    syn_ids, syns, ncs = {}, [], []
    cell_of_sec = {sec.name(): ci for ci, c in enumerate(cells) for sec in c.all}
    for nc in m['netcons']:
        syn = nc.syn()
        if syn.hname() not in syn_ids:
            sg = syn.get_segment()
            kind = {'Exp2Syn': 0, 'FDSExp2Syn': 1}[syn.hname().split('[')[0]]
            tau1, factor = exp2_factor(syn.tau1, syn.tau2)
            row = [key[(sg.sec.name(), seg_index(sg))], kind, tau1, syn.tau2, syn.e, factor]
            row += [syn.f, syn.tau_F, syn.d1, syn.tau_D1, syn.d2, syn.tau_D2] if kind == 1 else [0.0] * 6
            syn_ids[syn.hname()] = len(syns)
            syns.append(row)
        pre = nc.preseg()
        if not (pre.sec.name().endswith('.soma') and pre.x == 1.0 and nc.threshold == 0.0):
            raise RuntimeError('unexpected NetCon source %s(%g), threshold %g' % (pre.sec.name(), pre.x, nc.threshold))
        ncs.append((cell_of_sec[pre.sec.name()], syn_ids[syn.hname()], nc.weight[0], nc.delay))
    gfs = []
    for g in m['noise']:
        sg = g.get_segment()
        if g.std_e != 0 or g.std_i != 0:
            raise RuntimeError('Gfluct2 fluctuations are on')
        gfs.append((key[(sg.sec.name(), seg_index(sg))], g.g_e0, g.g_i0, g.E_e, g.E_i))
    G = {k: float(getattr(h, k)) for k in GLOBALS}
    G['celsius'] = float(h.celsius)
    for k in ('usetable_na', 'usetable_kv', 'usetable_km', 'usetable_ca', 'usetable_ar', 'usetable_cat'):
        if G[k] != 1:
            raise RuntimeError(k + ' is off')
    G['FARADAY'], G['R'] = float(h.FARADAY), float(h.R)
    G['ktf'] = 1000. * G['R'] * (G['celsius'] + 273.15) / G['FARADAY']        # NEURON's nernst factor
    T = tables(G)
    syns = np.array(syns, np.float64).reshape(-1, 12)
    ncs_a = np.array(ncs, np.float64).reshape(-1, 4)
    gfs = np.array(gfs, np.float64).reshape(-1, 5)
    out = dict(model=model, celsius=G['celsius'], v_init=vc.V_INIT, globals_json=json.dumps(G),
               parent=parent, zero=zero, a=a, b=b, has_cad=has_cad, eca_nernst=eca_nernst, cell_of=cell_of,
               cell_start=cell_start, cell_end=cell_end, cell_type=np.array([CELL_TYPE[p] for p in m['pop']], np.int32),
               det_node=det_node, soma_node=soma_node,
               xw_ptr=np.array(xw_ptr, np.int32), xw_idx=np.array(xw_idx, np.int32), xw_w=np.array(xw_w),
               syn_node=syns[:, 0].astype(np.int32), syn_kind=syns[:, 1].astype(np.int32), syn_par=syns[:, 2:],
               nc_pre=ncs_a[:, 0].astype(np.int32), nc_syn=ncs_a[:, 1].astype(np.int32), nc_w=ncs_a[:, 2],
               nc_delay=ncs_a[:, 3], gf_node=gfs[:, 0].astype(np.int32), gf_par=gfs[:, 1:],
               node_names=np.array(['%s(%s)' % (n['sec'].name(), n['x']) for n in nodes]), **f, **T)
    return out


# ---------------------------------------------------------------- reference runs
def ref(model, jobs_file, out):
    job = json.load(open(jobs_file))
    m = build(model)
    cells = m['cells']
    nodes, key = node_table(cells)
    ic = h.IClamp(cells[0].soma(0.5))
    ic.amp, ic.delay, ic.dur = 0.0, 0.0, 0.0
    recv, recx = [], []
    rec_nodes = job.get('rec_nodes', [])
    for i in rec_nodes:
        s, x = nodes[i]['sec'], nodes[i]['x']
        recv.append(h.Vector().record(s(x)._ref_v))
        recx.append(h.Vector().record(s(x)._ref_vext[0]))
    tvec = h.Vector().record(h._ref_t)
    spk_t, spk_c, ncs = h.Vector(), h.Vector(), []
    for ci, c in enumerate(cells):
        nc = h.NetCon(c.soma(1)._ref_v, None, sec=c.soma)
        nc.threshold = 0
        nc.record(spk_t, spk_c, ci)
        ncs.append(nc)
    res = {}
    for k, jb in enumerate(job['jobs']):
        set_axis(cells, jb['axis'])
        if jb.get('iclamp'):
            ic.amp, ic.delay, ic.dur = jb['iclamp']
        else:
            ic.amp, ic.delay, ic.dur = 0.0, 0.0, 0.0
        h.amp1_tifield = h.amp2_tifield = 0.0
        h.ton_tifield, h.toff_tifield, h.tramp_tifield = 0.0, 1e9, 0.0
        h.dt, h.celsius = job['dt'], vc.CELSIUS
        h.finitialize(vc.V_INIT)
        h.fcurrent()
        for _ in range(job['n_settle']):
            h.fadvance()
        t_on = h.t
        h.freq1_tifield, h.freq2_tifield = jb['f1'], jb['f1'] + jb['beat']
        h.ton_tifield = t_on - jb['shift_ms']
        h.amp1_tifield = h.amp2_tifield = jb['E'] / 2.0
        for _ in range(job['n_run']):
            h.fadvance()
        ev = job.get('rec_every', 1)
        res['spk_t_%d' % k] = spk_t.as_numpy().copy()
        res['spk_c_%d' % k] = spk_c.as_numpy().astype(np.int32)
        res['t_on_%d' % k] = t_on
        res['t_%d' % k] = tvec.as_numpy()[::ev].copy()
        if rec_nodes:
            res['v_%d' % k] = np.array([r.as_numpy()[::ev] for r in recv])
            res['vext_%d' % k] = np.array([r.as_numpy()[::ev] for r in recx])
        st = {}
        for i, n in enumerate(nodes):          # final state of every segment-centre node
            if n['zero']:
                continue
            seg = n['sec'](n['x'])
            mech = {mm.name(): mm for mm in seg}
            row = [seg.v]
            row += [mech['na'].m, mech['na'].h] if 'na' in mech else [0, 0]
            row += [mech[mn].n if mn in mech else 0 for mn in ('kv', 'km', 'kca')]
            row += [mech['ca'].m, mech['ca'].h] if 'ca' in mech else [0, 0]
            row += [mech['cad'].ca if 'cad' in mech else 0, seg.cai if 'ca_ion' in mech else 0,
                    seg.eca if 'ca_ion' in mech else 0]
            row += [mech['ar'].m if 'ar' in mech else 0]
            row += [mech['cat'].m, mech['cat'].h] if 'cat' in mech else [0, 0]
            st[i] = row
        if m['netcons']:                        # NET_RECEIVE state of every NetCon (F, D1, D2, tsyn)
            res['ncw_%d' % k] = np.array([[nc.weight[j] for j in range(1, 5)] if int(nc.wcnt()) >= 5
                                         else [1.0, 1.0, 1.0, 0.0] for nc in m['netcons']])
        res['final_idx_%d' % k] = np.array(sorted(st), np.int32)
        res['final_%d' % k] = np.array([st[i] for i in sorted(st)])
        spk_t.resize(0)
        spk_c.resize(0)
    res['final_cols'] = np.array(['v', 'na_m', 'na_h', 'kv_n', 'km_n', 'kca_n', 'ca_m', 'ca_h', 'cad_ca', 'cai',
                                  'eca', 'ar_m', 'cat_m', 'cat_h'])
    with open(out, 'xb') as fh:
        np.savez(fh, jobs=json.dumps(job), **res)


if __name__ == '__main__':
    if sys.argv[1] == 'spec':
        d = spec(sys.argv[2])
        with open(sys.argv[3], 'xb') as fh:
            np.savez(fh, **d)
        print('%s: %d nodes, %d cells, %d synapses, %d NetCons, %d Gfluct2' % (
            sys.argv[2], len(d['parent']), len(d['cell_start']), len(d['syn_node']), len(d['nc_pre']),
            len(d['gf_node'])))
    elif sys.argv[1] == 'ref':
        ref(sys.argv[2], sys.argv[3], sys.argv[4])
    else:
        raise SystemExit(__doc__)
