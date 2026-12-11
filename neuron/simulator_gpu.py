"""
GPU (CUDA) version of simulator.run_simulation that runs many independent simulations at once
(2026-10-07; user requests "Rewrite the code set to use GPUs ... create new versions" and "maximize usage of the
GPU in the code set as much as possible"). The original files are unchanged.

Model, protocols and detector as simulator (Rush-Larsen gates, backward-Euler voltage with the same tree
solve in the same order, forward-Euler calcium, the TI field, DETECT_COMP/V_THRESH/REFRACTORY/SPIKE_BUFFER), in one
of two precisions:
  'fp64'   the CPU model's float64 arithmetic step for step; the channel rate functions and the current functions
           are the original ones, compiled for the GPU from their own code (np.exp/np.log/np.abs -> math.exp/
           math.log/abs). Results agree with the CPU code to rounding (the GPU's exp/sin/log can differ from the
           CPU's in the last bit), not bit for bit.
  'mixed'  the rate functions (inf, tau, the Rush-Larsen factor and the Ca reversal potential) in float32, made
           from the original source by turning its float constants into float32; everything else (gates, V, Ca,
           currents, voltage solve, field, noise) in float64. Two forms differ from the CPU code, both
           mathematically identical to it and chosen for float32 accuracy: the Rush-Larsen update as
           gate + (inf - gate) * (-expm1(-dt/tau)) (exp(-dt/tau) in float32 would lose the decay of slow gates),
           and _efun(x) as x/expm1(x). Faster on this GPU (float64 runs at 1/32 of the float32 rate), but not the
           CPU arithmetic: checks_gpu.precision_check compares it with 'fp64' before it is used.
OU noise: numpy's legacy MT19937 + polar Gaussian generator (RandomState.randn), re-implemented on the GPU and
started from np.random.RandomState(seed).get_state(), so each seed gives the CPU code's noise; it is generated
inside the simulation kernel (each generator's state in GPU memory); the OU recursion is the CPU one.

Layout: one thread per (simulation, compartment) for the gates, currents and calcium; one thread per simulation
for the field, the tree solve, the spike detector and the noise; SPB simulations per block. Long runs are split
into kernel launches of about TARGET_LAUNCH_S seconds (the GPU has a display watchdog).
Use the GPU environment (numba-cuda + CUDA 12 wheels; environment/README.md) with NUMBA_CACHE_DIR set to a
temporary folder, e.g.  NUMBA_CACHE_DIR=$(mktemp -d) python -B ...
"""
import ast
import inspect
import math
import textwrap
import time
import types

import numpy as np
from numba import cuda, float32, float64, int64, uint32

import channels as ch
import simulator as cpu

PRECISION = 'fp64'      # default precision of run_batch ('fp64' or 'mixed')
TARGET_LAUNCH_S = 0.25  # s of GPU time per kernel launch (adaptive number of steps per launch)
MAX_BATCH = 8192        # simulations per GPU batch (spike buffer: MAX_BATCH x SPIKE_BUFFER doubles)
SPB_MAX = 16            # largest number of simulations per block (16 x 16 threads; register limit, see MAX_REGISTERS)
MAX_REGISTERS = 128     # register cap per thread (fastest of the configurations timed on 2026-10-07)

# ---------------------------------------------------------------------------------------------------------------
# Original channel and current functions, compiled for the GPU from their own code (float64)
_shim = types.ModuleType('np_cuda_shim')
_shim.exp, _shim.log, _shim.abs, _shim.sqrt, _shim.pi = math.exp, math.log, abs, math.sqrt, math.pi


def _device(dispatcher, extra=None):
    f = dispatcher.py_func
    g = {'np': _shim, 'qt': ch.qt}
    g.update(extra or {})
    return cuda.jit(device=True)(types.FunctionType(f.__code__, g, f.__name__, f.__defaults__))


class _ToFloat32(ast.NodeTransformer):
    """Float constants -> np.float32(constant); integer powers x**n -> x**float32(n)."""

    def visit_Constant(self, node):
        if type(node.value) is float:
            return ast.copy_location(ast.Call(ast.Name('_f32', ast.Load()), [node], []), node)
        return node

    def visit_BinOp(self, node):
        self.generic_visit(node)
        if isinstance(node.op, ast.Pow) and isinstance(node.right, ast.Constant) and type(node.right.value) is int:
            node.right = ast.copy_location(
                ast.Call(ast.Name('_f32', ast.Load()), [ast.Constant(float(node.right.value))], []), node.right)
        return node


def _device32(dispatcher, extra=None):
    """The original function's source with float32 constants, compiled for the GPU (for 'mixed')."""
    f = dispatcher.py_func
    tree = ast.parse(textwrap.dedent(inspect.getsource(f)))
    fn = tree.body[0]
    fn.decorator_list = []
    fn.name = f.__name__ + '_f32'
    tree = ast.fix_missing_locations(_ToFloat32().visit(tree))
    g = {'np': _shim, 'qt': np.float32(ch.qt), '_f32': np.float32}
    g.update(extra or {})
    exec(compile(tree, f'<{fn.name}>', 'exec'), g)
    return cuda.jit(device=True)(g[fn.name])


_GATE_NAMES = ['NaTa_t_m', 'NaTa_t_h', 'Nap_Et2_m', 'Nap_Et2_h', 'SKv3_1_m', 'K_Pst_m', 'K_Pst_h', 'K_Tst_m',
               'K_Tst_h', 'Im_m', 'Ca_HVA_m', 'Ca_HVA_h', 'Ca_LVAst_m', 'Ca_LVAst_h', 'Ih_m', 'SK_E2_z']

_efun = _device(ch._efun)
F64 = {}
for _n in _GATE_NAMES:
    for _k in ('_inf', '_tau'):
        F64[_n + _k] = _device(getattr(ch, _n + _k), {'_efun': _efun})
nernst_ca = _device(ch.nernst_ca)
rush_larsen = _device(ch.rush_larsen)
_ionic = _device(cpu._ionic_conductance_and_current)
_ca_current = _device(cpu._ca_current_density)
CA_O, T_K = ch.nernst_ca.py_func.__defaults__   # nernst_ca's defaults, passed explicitly on the GPU


@cuda.jit(device=True)
def _efun32(x):
    """_efun in float32, as x/expm1(x) (exp(x) - 1 loses float32 precision near x = 0)."""
    if abs(x) < np.float32(1e-6):
        return np.float32(1.0) - x / np.float32(2.0)
    return x / math.expm1(x)


F32 = {}
for _n in _GATE_NAMES:
    for _k in ('_inf', '_tau'):
        F32[_n + _k] = _device32(getattr(ch, _n + _k), {'_efun': _efun32})
nernst_ca32 = _device32(ch.nernst_ca)
CA_O32, T_K32 = np.float32(CA_O), np.float32(T_K)


@cuda.jit(device=True)
def _rl_mixed(gate, inf, tau, dt32):
    """Rush-Larsen with float32 inf/tau and a float64 gate: gate + (inf - gate) * (1 - exp(-dt/tau))."""
    k = -math.expm1(-dt32 / tau)
    return gate + (float64(inf) - gate) * float64(k)


# names used inside the kernel
(NaTa_t_m_inf, NaTa_t_m_tau, NaTa_t_h_inf, NaTa_t_h_tau, Nap_Et2_m_inf, Nap_Et2_m_tau, Nap_Et2_h_inf, Nap_Et2_h_tau,
 SKv3_1_m_inf, SKv3_1_m_tau, K_Pst_m_inf, K_Pst_m_tau, K_Pst_h_inf, K_Pst_h_tau, K_Tst_m_inf, K_Tst_m_tau,
 K_Tst_h_inf, K_Tst_h_tau, Im_m_inf, Im_m_tau, Ca_HVA_m_inf, Ca_HVA_m_tau, Ca_HVA_h_inf, Ca_HVA_h_tau,
 Ca_LVAst_m_inf, Ca_LVAst_m_tau, Ca_LVAst_h_inf, Ca_LVAst_h_tau, Ih_m_inf, Ih_m_tau, SK_E2_z_inf,
 SK_E2_z_tau) = [F64[n + k] for n in _GATE_NAMES for k in ('_inf', '_tau')]
(NaTa_t_m_inf32, NaTa_t_m_tau32, NaTa_t_h_inf32, NaTa_t_h_tau32, Nap_Et2_m_inf32, Nap_Et2_m_tau32, Nap_Et2_h_inf32,
 Nap_Et2_h_tau32, SKv3_1_m_inf32, SKv3_1_m_tau32, K_Pst_m_inf32, K_Pst_m_tau32, K_Pst_h_inf32, K_Pst_h_tau32,
 K_Tst_m_inf32, K_Tst_m_tau32, K_Tst_h_inf32, K_Tst_h_tau32, Im_m_inf32, Im_m_tau32, Ca_HVA_m_inf32, Ca_HVA_m_tau32,
 Ca_HVA_h_inf32, Ca_HVA_h_tau32, Ca_LVAst_m_inf32, Ca_LVAst_m_tau32, Ca_LVAst_h_inf32, Ca_LVAst_h_tau32, Ih_m_inf32,
 Ih_m_tau32, SK_E2_z_inf32, SK_E2_z_tau32) = [F32[n + k] for n in _GATE_NAMES for k in ('_inf', '_tau')]

# ---------------------------------------------------------------------------------------------------------------
# numpy legacy MT19937 + polar Gaussian (RandomState.randn); the generator state of simulation r is key[r, 0:624]


@cuda.jit(device=True)
def _mt_next(key, r, pos):
    if pos >= 624:
        for i in range(227):
            y = (key[r, i] & 0x80000000) | (key[r, i + 1] & 0x7fffffff)
            key[r, i] = key[r, i + 397] ^ (y >> 1) ^ (0x9908b0df if (y & 1) else 0)
        for i in range(227, 623):
            y = (key[r, i] & 0x80000000) | (key[r, i + 1] & 0x7fffffff)
            key[r, i] = key[r, i - 227] ^ (y >> 1) ^ (0x9908b0df if (y & 1) else 0)
        y = (key[r, 623] & 0x80000000) | (key[r, 0] & 0x7fffffff)
        key[r, 623] = key[r, 396] ^ (y >> 1) ^ (0x9908b0df if (y & 1) else 0)
        pos = 0
    y = int64(key[r, pos])
    pos += 1
    y ^= (y >> 11)
    y ^= (y << 7) & 0x9d2c5680
    y ^= (y << 15) & 0xefc60000
    y ^= (y >> 18)
    return y, pos


@cuda.jit(device=True)
def _mt_double(key, r, pos):
    a, pos = _mt_next(key, r, pos)
    c, pos = _mt_next(key, r, pos)
    return ((a >> 5) * 67108864.0 + (c >> 6)) / 9007199254740992.0, pos


@cuda.jit(device=True)
def _gauss(key, r, pos, hg, gs):
    """legacy_gauss: returns (sample, pos, has_gauss, gauss)."""
    if hg != 0:
        return gs, pos, 0, 0.0
    while True:
        d1, pos = _mt_double(key, r, pos)
        d2, pos = _mt_double(key, r, pos)
        x1 = 2.0 * d1 - 1.0
        x2 = 2.0 * d2 - 1.0
        r2 = x1 * x1 + x2 * x2
        if not (r2 >= 1.0 or r2 == 0.0):
            break
    f = math.sqrt(-2.0 * math.log(r2) / r2)
    return f * x2, pos, 1, f * x1


@cuda.jit
def _white_kernel(key, mpos, hasg, gss, out, nk, B):
    """White Gaussian samples out[b, k] with the simulation kernel's generator (for checks against randn)."""
    b = cuda.grid(1)
    if b < B:
        pos, hg, gs = mpos[b], hasg[b], gss[b]
        for k in range(nk):
            w, pos, hg, gs = _gauss(key, b, pos, hg, gs)
            out[b, k] = w


# ---------------------------------------------------------------------------------------------------------------
# Simulation kernel, built per cell, block size, precision and noise (compile-time constants)
_KERNELS = {}


def _build_kernel(cell, spb, mixed, noise, maxreg):
    N = int(cell['n_comp'])
    if N > 32:
        raise ValueError('simulator_gpu: more than 32 compartments is not supported')
    LANES = 16 if N <= 16 else 32
    PARENT = np.asarray(cell['parent'], dtype=np.int64).copy()
    AXIAL = np.asarray(cell['axial_g'], dtype=np.float64).copy()
    POSX = np.asarray(cell['x_pos'], dtype=np.float64).copy()
    POSY = np.asarray(cell['y_pos'], dtype=np.float64).copy()
    SPB, SPK, MIXED, NOISE = int(spb), int(cpu.SPIKE_BUFFER), bool(mixed), bool(noise)

    @(cuda.jit(max_registers=maxreg) if maxreg else cuda.jit)
    def kernel(state, area, cm, gbar, ca_gamma, ca_tau,
               use_y, f1, f2, efield, i_inj, t0s,
               key, mpos, hasg, gss, ou, first, c_n, dec_n,
               k0, nk, dt, dt32, inject_comp, E_Na, E_K, E_h, E_pas,
               detect_comp, v_thresh, refractory,
               was_above, t_last, n_spk, spk, overflow, vmax, B):
        tid = cuda.threadIdx.x
        nthr = cuda.blockDim.x
        sl = tid // LANES
        i = tid - sl * LANES
        base = cuda.blockIdx.x * SPB
        b = base + sl
        active = b < B and i < N
        bS = base + tid                       # the simulation this thread solves (threads tid < SPB)
        solver = tid < SPB and bS < B
        diag = cuda.shared.array((SPB, LANES), float64)
        rhs = cuda.shared.array((SPB, LANES), float64)
        vn = cuda.shared.array((SPB, LANES), float64)
        nzs = cuda.shared.array(SPB, float64)
        s = cuda.local.array(18, float64)
        g = cuda.local.array(11, float64)
        A = 0.0
        cdt = 0.0
        cg = 0.0
        ct = 1.0
        ib = 0.0
        if active:
            for q in range(18):
                s[q] = state[b, i, q]
            for q in range(11):
                g[q] = gbar[i, q]
            A = area[i]
            C = cm[i] * A
            cdt = C / dt
            cg = ca_gamma[i]
            ct = ca_tau[i]
            ib = i_inj[b]
        fb1 = 0.0
        fb2 = 0.0
        eb = 0.0
        uy = False
        t0b = 0.0
        wa = False
        tl = 0.0
        ns = 0
        vm = 0.0
        mp_ = 0
        hg = 0
        gs = 0.0
        ov = 0.0
        fs = 0
        if solver:
            fb1 = f1[bS]
            fb2 = f2[bS]
            eb = efield[bS]
            uy = use_y[bS] != 0
            t0b = t0s[bS]
            wa = was_above[bS] != 0
            tl = t_last[bS]
            ns = n_spk[bS]
            vm = vmax[bS]
        if NOISE:
            if solver:
                mp_ = mpos[bS]
                hg = hasg[bS]
                gs = gss[bS]
                ov = ou[bS]
                fs = first[bS]
                w, mp_, hg, gs = _gauss(key, bS, mp_, hg, gs)
                if fs != 0:
                    v = c_n * w
                    fs = 0
                else:
                    v = dec_n * ov + c_n * w
                ov = v
                nzs[tid] = v
            cuda.syncthreads()
        for kk in range(nk):
            if active:
                V = s[0]
                ca = s[17]
                if MIXED:
                    V32 = float32(V)
                    c32 = float32(ca)
                    s[1] = _rl_mixed(s[1], NaTa_t_m_inf32(V32), NaTa_t_m_tau32(V32), dt32)
                    s[2] = _rl_mixed(s[2], NaTa_t_h_inf32(V32), NaTa_t_h_tau32(V32), dt32)
                    s[3] = _rl_mixed(s[3], Nap_Et2_m_inf32(V32), Nap_Et2_m_tau32(V32), dt32)
                    s[4] = _rl_mixed(s[4], Nap_Et2_h_inf32(V32), Nap_Et2_h_tau32(V32), dt32)
                    s[5] = _rl_mixed(s[5], SKv3_1_m_inf32(V32), SKv3_1_m_tau32(V32), dt32)
                    s[6] = _rl_mixed(s[6], K_Pst_m_inf32(V32), K_Pst_m_tau32(V32), dt32)
                    s[7] = _rl_mixed(s[7], K_Pst_h_inf32(V32), K_Pst_h_tau32(V32), dt32)
                    s[8] = _rl_mixed(s[8], K_Tst_m_inf32(V32), K_Tst_m_tau32(V32), dt32)
                    s[9] = _rl_mixed(s[9], K_Tst_h_inf32(V32), K_Tst_h_tau32(V32), dt32)
                    s[10] = _rl_mixed(s[10], Im_m_inf32(V32), Im_m_tau32(V32), dt32)
                    s[11] = _rl_mixed(s[11], Ca_HVA_m_inf32(V32), Ca_HVA_m_tau32(V32), dt32)
                    s[12] = _rl_mixed(s[12], Ca_HVA_h_inf32(V32), Ca_HVA_h_tau32(V32), dt32)
                    s[13] = _rl_mixed(s[13], Ca_LVAst_m_inf32(V32), Ca_LVAst_m_tau32(V32), dt32)
                    s[14] = _rl_mixed(s[14], Ca_LVAst_h_inf32(V32), Ca_LVAst_h_tau32(V32), dt32)
                    s[15] = _rl_mixed(s[15], Ih_m_inf32(V32), Ih_m_tau32(V32), dt32)
                    s[16] = _rl_mixed(s[16], SK_E2_z_inf32(c32), SK_E2_z_tau32(c32), dt32)
                    E_Ca = float64(nernst_ca32(c32, CA_O32, T_K32))
                else:
                    s[1] = rush_larsen(s[1], NaTa_t_m_inf(V), NaTa_t_m_tau(V), dt)
                    s[2] = rush_larsen(s[2], NaTa_t_h_inf(V), NaTa_t_h_tau(V), dt)
                    s[3] = rush_larsen(s[3], Nap_Et2_m_inf(V), Nap_Et2_m_tau(V), dt)
                    s[4] = rush_larsen(s[4], Nap_Et2_h_inf(V), Nap_Et2_h_tau(V), dt)
                    s[5] = rush_larsen(s[5], SKv3_1_m_inf(V), SKv3_1_m_tau(V), dt)
                    s[6] = rush_larsen(s[6], K_Pst_m_inf(V), K_Pst_m_tau(V), dt)
                    s[7] = rush_larsen(s[7], K_Pst_h_inf(V), K_Pst_h_tau(V), dt)
                    s[8] = rush_larsen(s[8], K_Tst_m_inf(V), K_Tst_m_tau(V), dt)
                    s[9] = rush_larsen(s[9], K_Tst_h_inf(V), K_Tst_h_tau(V), dt)
                    s[10] = rush_larsen(s[10], Im_m_inf(V), Im_m_tau(V), dt)
                    s[11] = rush_larsen(s[11], Ca_HVA_m_inf(V), Ca_HVA_m_tau(V), dt)
                    s[12] = rush_larsen(s[12], Ca_HVA_h_inf(V), Ca_HVA_h_tau(V), dt)
                    s[13] = rush_larsen(s[13], Ca_LVAst_m_inf(V), Ca_LVAst_m_tau(V), dt)
                    s[14] = rush_larsen(s[14], Ca_LVAst_h_inf(V), Ca_LVAst_h_tau(V), dt)
                    s[15] = rush_larsen(s[15], Ih_m_inf(V), Ih_m_tau(V), dt)
                    s[16] = rush_larsen(s[16], SK_E2_z_inf(ca), SK_E2_z_tau(ca), dt)
                    E_Ca = nernst_ca(ca, CA_O, T_K)
                g_ion, gE_ion = _ionic(V, s, g, E_Na, E_K, E_h, E_pas, E_Ca)
                d = cdt + g_ion * A
                rr = cdt * V + gE_ion * A
                if i == inject_comp:
                    i_total = ib
                    if NOISE:
                        i_total = ib + nzs[sl]
                    rr += i_total * 1e-3
                diag[sl, i] = d
                rhs[sl, i] = rr
            cuda.syncthreads()
            if solver:
                kg = k0 + kk
                t = t0b + kg * dt * 1e-3
                E = (eb / 2.0) * math.sin(2.0 * math.pi * fb1 * t) + \
                    (eb / 2.0) * math.sin(2.0 * math.pi * fb2 * t)
                for j in range(N):
                    p = PARENT[j]
                    if p >= 0:
                        diag[tid, j] += AXIAL[j]
                        diag[tid, p] += AXIAL[j]
                        if uy:
                            vp = -E * POSY[p] * 1e-3
                            vj = -E * POSY[j] * 1e-3
                        else:
                            vp = -E * POSX[p] * 1e-3
                            vj = -E * POSX[j] * 1e-3
                        I_field = AXIAL[j] * (vp - vj)
                        rhs[tid, j] += I_field
                        rhs[tid, p] -= I_field
                for j in range(N - 1, -1, -1):
                    p = PARENT[j]
                    if p >= 0:
                        f = AXIAL[j] / diag[tid, j]
                        diag[tid, p] -= f * AXIAL[j]
                        rhs[tid, p] += f * rhs[tid, j]
                for j in range(N):
                    p = PARENT[j]
                    if p >= 0:
                        vn[tid, j] = (rhs[tid, j] + AXIAL[j] * vn[tid, p]) / diag[tid, j]
                    else:
                        vn[tid, j] = rhs[tid, j] / diag[tid, j]
                v_det = vn[tid, detect_comp]
                is_above = v_det > v_thresh
                if is_above and not wa and (t - tl) * 1e3 >= refractory:
                    if ns < SPK:
                        spk[bS, ns] = t
                    else:
                        overflow[bS] = 1
                    ns += 1
                    tl = t
                wa = is_above
                if vn[tid, 0] > vm:
                    vm = vn[tid, 0]
                if NOISE:
                    if kk + 1 < nk:
                        w, mp_, hg, gs = _gauss(key, bS, mp_, hg, gs)
                        v = dec_n * ov + c_n * w
                        ov = v
                        nzs[tid] = v
            cuda.syncthreads()
            if active:
                V_n = vn[sl, i]
                ca = s[17]
                if MIXED:
                    E_Ca = float64(nernst_ca32(float32(ca), CA_O32, T_K32))
                else:
                    E_Ca = nernst_ca(ca, CA_O, T_K)
                I_Ca = _ca_current(V_n, s, g, E_Ca)
                dca = -cg * I_Ca - (ca - 1e-4) / ct
                ca_new = ca + dt * dca
                if ca_new < 1e-10:
                    ca_new = 1e-10
                s[17] = ca_new
                s[0] = V_n
        if active:
            for q in range(18):
                state[b, i, q] = s[q]
        if solver:
            was_above[bS] = 1 if wa else 0
            t_last[bS] = tl
            n_spk[bS] = ns
            vmax[bS] = vm
            if NOISE:
                mpos[bS] = mp_
                hasg[bS] = hg
                gss[bS] = gs
                ou[bS] = ov
                first[bS] = fs

    return kernel, LANES


def _kernel_for(cell, spb, mixed, noise, maxreg=None):
    k = (int(cell['n_comp']), tuple(np.asarray(cell['parent']).tolist()),
         tuple(np.asarray(cell['axial_g'], dtype=np.float64).tolist()),
         tuple(np.asarray(cell['x_pos'], dtype=np.float64).tolist()),
         tuple(np.asarray(cell['y_pos'], dtype=np.float64).tolist()), int(spb), bool(mixed), bool(noise), maxreg)
    if k not in _KERNELS:
        _KERNELS[k] = _build_kernel(cell, spb, mixed, noise, maxreg)
    return _KERNELS[k]


def _per_sim(x, B, dtype):
    a = np.asarray(x, dtype=dtype)
    return np.full(B, a, dtype=dtype) if a.ndim == 0 else a.astype(dtype, copy=True)


def _rng_states(seeds):
    """RandomState(seed).get_state() for each seed (None: an unseeded RandomState, as the CPU code)."""
    B = len(seeds)
    key = np.empty((B, 624), dtype=np.uint32)
    pos = np.empty(B, dtype=np.int64)
    hg = np.empty(B, dtype=np.int64)
    gs = np.empty(B, dtype=np.float64)
    for b, sd in enumerate(seeds):
        st = (np.random.RandomState(sd) if sd is not None else np.random.RandomState()).get_state()
        key[b], pos[b], hg[b], gs[b] = st[1], st[2], st[3], st[4]
    return key, pos, hg, gs


def gpu_randn(seeds, n):
    """np.random.RandomState(seed).randn(n) for each seed, from the simulation kernel's generator (rows = seeds)."""
    key, pos, hg, gs = _rng_states(seeds)
    B = len(seeds)
    out = cuda.device_array((B, n), dtype=np.float64)
    _white_kernel[(B + 63) // 64, 64](cuda.to_device(key), cuda.to_device(pos),
                                                          cuda.to_device(hg), cuda.to_device(gs), out, n, B)
    return out.copy_to_host()


def _spb_for(B, noise):
    n_sm = cuda.get_current_device().MULTIPROCESSOR_COUNT
    spb = SPB_MAX
    while spb > 1 and (B + spb - 1) // spb < 2 * n_sm:
        spb //= 2
    return spb


def run_batch(cell, states, f1=2000.0, f2=2010.0, E_field=1.0, orientation='parallel', duration=1.0, dt=None,
              i_inject=0.0, inject_comp=0, noise_amp=0.0, noise_tau=3.0, noise_seeds=None, t_start=0.0,
              precision=None, max_batch=MAX_BATCH, progress_s=0.0, label=''):
    """B simulations at once on the GPU; simulation b is simulator.run_simulation(cell, f1=f1[b],
    f2=f2[b], E_field=E_field[b], orientation=orientation[b], duration, dt, i_inject=i_inject[b], inject_comp,
    rec_every=0, state=states[b], noise_amp, noise_tau, noise_seed=noise_seeds[b]), started at time t_start[b] (s)
    as simulator.simulate's t_start.

    Args:
        states: (B, n_comp, 18) initial states (not modified)
        f1, f2, E_field, i_inject, t_start: scalars or (B,) arrays; orientation: str or list of B strings
        noise_amp, noise_tau: as run_simulation (shared by the batch); noise_seeds: list of B seeds (or None)
        dt: ms; None = simulator.DT at call time (main sets it)
        precision: 'fp64' or 'mixed' (None = PRECISION); see the module docstring
        progress_s: print progress every progress_s seconds (0 = off)
    Returns dict with spike_times (list of B arrays, s), final_state (B, n_comp, 18), vmax (B,): the largest
    somatic V over the steps (as max of run_simulation's soma_v with rec_every=1), gpu_s (s) and precision.
    """
    dt = cpu.DT if dt is None else dt
    precision = PRECISION if precision is None else precision
    if precision not in ('fp64', 'mixed'):
        raise ValueError("precision must be 'fp64' or 'mixed'")
    states = np.ascontiguousarray(np.asarray(states, dtype=np.float64))
    B = states.shape[0]
    n_comp = int(cell['n_comp'])
    if states.shape[1:] != (n_comp, 18):
        raise ValueError(f'states must be (B, {n_comp}, 18)')
    per = dict(f1=_per_sim(f1, B, np.float64), f2=_per_sim(f2, B, np.float64), ef=_per_sim(E_field, B, np.float64),
               ii=_per_sim(i_inject, B, np.float64), t0=_per_sim(t_start, B, np.float64))
    orient = [orientation] * B if isinstance(orientation, str) else list(orientation)
    per['uy'] = np.array([o != 'parallel' for o in orient], dtype=np.int8)
    with_noise = noise_amp > 0.0
    seeds = list(noise_seeds) if noise_seeds is not None else [None] * B
    n_steps = int(round(duration / (dt * 1e-3)))
    out_spk, out_state, out_vmax = [None] * B, np.empty_like(states), np.empty(B)
    gpu_s = 0.0
    for lo in range(0, B, max_batch):
        hi = min(B, lo + max_batch)
        r = _run_sub(cell, states[lo:hi], {k: v[lo:hi] for k, v in per.items()}, inject_comp, with_noise,
                     noise_amp, noise_tau, seeds[lo:hi], n_steps, dt, precision == 'mixed', progress_s,
                     f'{label} sims {lo}-{hi - 1} of {B}' if B > max_batch else label)
        out_spk[lo:hi], out_state[lo:hi], out_vmax[lo:hi] = r[0], r[1], r[2]
        gpu_s += r[3]
    return dict(spike_times=out_spk, final_state=out_state, vmax=out_vmax, gpu_s=gpu_s, precision=precision)


def _run_sub(cell, states, per, inject_comp, with_noise, noise_amp, noise_tau, seeds, n_steps, dt, mixed,
             progress_s, label):
    B = states.shape[0]
    spb = _spb_for(B, with_noise)
    kernel, lanes = _kernel_for(cell, spb, mixed, with_noise, MAX_REGISTERS)
    t0 = time.time()
    d_state = cuda.to_device(states)
    cst = [cuda.to_device(np.ascontiguousarray(np.asarray(cell[k], dtype=np.float64)))
           for k in ('area', 'cm', 'gbar', 'ca_gamma', 'ca_tau')]
    d = {k: cuda.to_device(v) for k, v in per.items()}
    was = cuda.to_device((states[:, cpu.DETECT_COMP, 0] > cpu.V_THRESH).astype(np.int8))
    tlast = cuda.to_device(np.full(B, -1e30))
    nspk = cuda.to_device(np.zeros(B, dtype=np.int64))
    spk = cuda.device_array((B, int(cpu.SPIKE_BUFFER)), dtype=np.float64)
    ovf = cuda.to_device(np.zeros(B, dtype=np.int8))
    vmax = cuda.to_device(np.full(B, -np.inf))
    if with_noise:
        key, pos, hg, gs = _rng_states(seeds)
        nd = [cuda.to_device(a) for a in (key, pos, hg, gs)]
        ou = cuda.to_device(np.zeros(B))
        first = cuda.to_device(np.ones(B, dtype=np.int64))
        c_n = float(np.sqrt(2.0 * dt / noise_tau) * noise_amp)   # as _generate_ou_noise
        dec_n = 1.0 - dt / noise_tau
    else:
        nd = [cuda.to_device(np.zeros((1, 624), dtype=np.uint32))] + \
             [cuda.to_device(np.zeros(1, dtype=t)) for t in (np.int64, np.int64, np.float64)]
        ou = cuda.to_device(np.zeros(1))
        first = cuda.to_device(np.zeros(1, dtype=np.int64))
        c_n = dec_n = 0.0
    blocks = (B + spb - 1) // spb
    k0, k_steps, t_print = 0, 100, time.time()
    while k0 < n_steps:
        nk = min(k_steps, n_steps - k0)
        ts = time.time()
        kernel[blocks, spb * lanes](d_state, cst[0], cst[1], cst[2], cst[3], cst[4],
                                    d['uy'], d['f1'], d['f2'], d['ef'], d['ii'], d['t0'],
                                    nd[0], nd[1], nd[2], nd[3], ou, first, c_n, dec_n,
                                    k0, nk, dt, np.float32(dt), inject_comp,
                                    float(cell['E_Na']), float(cell['E_K']), float(cell['E_h']), float(cell['E_pas']),
                                    cpu.DETECT_COMP, cpu.V_THRESH, cpu.REFRACTORY,
                                    was, tlast, nspk, spk, ovf, vmax, B)
        cuda.synchronize()
        el = time.time() - ts
        k0 += nk
        if el > 0:   # adapt the launch length to about TARGET_LAUNCH_S
            k_steps = int(min(max(nk * TARGET_LAUNCH_S / el, 20), 1000000))
        if progress_s and time.time() - t_print >= progress_s:
            t_print = time.time()
            done = k0 / n_steps
            eta = (time.time() - t0) * (1 - done) / done
            print(f'    GPU {label}: {100 * done:.1f}% of {n_steps} steps, {time.time() - t0:.0f} s, '
                  f'about {eta:.0f} s left', flush=True)
    if ovf.copy_to_host().any():
        raise RuntimeError('simulator_gpu: spike buffer full (more than SPIKE_BUFFER spikes in one '
                           'simulation); raise SPIKE_BUFFER in simulator.py')
    n = nspk.copy_to_host()
    spk_h = spk.copy_to_host()
    spikes = [spk_h[b, :n[b]].copy() for b in range(B)]
    return spikes, d_state.copy_to_host(), vmax.copy_to_host(), time.time() - t0


def kinetics_error():
    """Largest relative difference between the 'mixed' (float32) and the original (float64) rate functions, per
    function, over V = -120..60 mV (0.001 mV steps) or Ca = 1e-6..1 mM. For checks."""
    v = np.linspace(-120.0, 60.0, 180001)
    ca = np.logspace(-6, 0, 20001)

    out = {}
    for name in [n + k for n in _GATE_NAMES for k in ('_inf', '_tau')]:
        x = ca if name.startswith('SK_E2') else v
        ref = np.array([getattr(ch, name)(xx) for xx in x])
        o = cuda.device_array(x.size)
        _eval32(F32[name], x, o)
        out[name] = float(np.max(np.abs(o.copy_to_host() - ref) / np.maximum(np.abs(ref), 1e-30)))
    ref = np.array([ch.nernst_ca(xx) for xx in ca])
    o = cuda.device_array(ca.size)
    _eval_nernst32[(ca.size + 255) // 256, 256](cuda.to_device(ca), o)
    out['nernst_ca'] = float(np.max(np.abs(o.copy_to_host() - ref) / np.abs(ref).max()))
    return out


_EVAL = {}


def _eval32(f, x, o):
    if f not in _EVAL:
        @cuda.jit
        def k(xs, oo):
            j = cuda.grid(1)
            if j < xs.size:
                oo[j] = float64(f(float32(xs[j])))
        _EVAL[f] = k
    _EVAL[f][(x.size + 255) // 256, 256](cuda.to_device(x), o)


@cuda.jit
def _eval_nernst32(xs, o):
    j = cuda.grid(1)
    if j < xs.size:
        o[j] = float64(nernst_ca32(float32(xs[j]), CA_O32, T_K32))


def device_info():
    d = cuda.get_current_device()
    import numba_cuda
    return dict(gpu_name=d.name.decode() if isinstance(d.name, bytes) else str(d.name),
                gpu_cc=f'{d.compute_capability[0]}.{d.compute_capability[1]}',
                numba_cuda=getattr(numba_cuda, '__version__', '?'), engine='simulator_gpu')
