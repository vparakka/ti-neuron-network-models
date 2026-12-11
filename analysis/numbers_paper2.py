"""
Numbers quoted in paper2/paper2_2026_10_06.tex (2026-10-06).

Reruns the 20 paper-2 conditions of paper2_main from the burned-in state it saved (the runs are
deterministic; the rates are checked against its summary.npz) and prints every value the text uses. Writes
numbers_paper2.json next to this file (refuses to overwrite).
Run:  NUMBA_CACHE_DIR=<tmp> PYTHONDONTWRITEBYTECODE=1 python3 -u numbers_paper2.py
"""
import json
import multiprocessing as mp
import os
import sys

import numpy as np

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(os.path.dirname(HERE), 'experiments', 'a5_mechanism'),
                os.path.join(os.path.dirname(HERE), 'neuron')]

import paper2_main as P2  # noqa: E402  (module level only; its __main__ block does not run)
import channels as ch  # noqa: E402


def main():
    out_json = os.path.join(P2.OUTDIR, 'numbers_paper2.json')   # repo/runs/paper2/
    if os.path.exists(out_json):
        raise FileExistsError(out_json)
    st = np.load(os.path.join(P2.RESDIR, 'burnin_state.npz'))['state']
    tasks = [(E, bf, st) for E in P2.E_FIELDS for bf in P2.BEAT_FREQS]
    with mp.Pool(10) as pool:
        raw = pool.map(P2._run_one, tasks)
    res = {(r[0], r[1]): dict(spk=r[2], rec=r[3]) for r in raw}
    summ = np.load(os.path.join(P2.RESDIR, 'summary.npz'))
    N = {}
    for (E, bf), r in res.items():
        rate = P2.firing_rate(r['spk'])
        assert rate == float(summ[f'rate_E{E}_beat{bf}']), (E, bf)
        V = r['rec'][:, 2]
        quiet = V < -40.0
        t = r['rec'][:, 0]
        win = (t >= 100) & (t <= 500)
        ca, z = r['rec'][:, 19], r['rec'][:, 18]  # soma [Ca2+]i (mM) and SK z
        spk_ms = r['spk'] * 1e3
        d = dict(rate=rate, n_spk=len(spk_ms), n_first100=int(np.sum(spk_ms <= 100)),
                 spk_ms=np.round(spk_ms, 3).tolist(), isi_ms=np.round(np.diff(spk_ms[spk_ms > 100]), 2).tolist(),
                 V_quiet_mean=float(np.mean(V[quiet])),
                 ca_uM_100_500=[float(ca[win].min() * 1e3), float(ca[win].max() * 1e3)],
                 z_100_500=[float(z[win].min()), float(z[win].max())])
        if bf > 0 and E > 0:
            env = np.abs(np.cos(np.pi * bf * r['spk'][r['spk'] > 0.1]))
            d['env_at_spikes'] = np.round(env, 3).tolist()
        N[f'E{E}_bf{bf}'] = d
        print(f"E={E:5.1f} bf={bf:2d}: rate {rate:.2f} Hz, spikes {len(spk_ms)} ({d['n_first100']} in first 100 ms) "
              f"at {d['spk_ms']} ms; ISIs>100ms {d['isi_ms']}; quiet V {d['V_quiet_mean']:.2f} mV; "
              f"Ca 100-500 ms {d['ca_uM_100_500'][0]:.4f}-{d['ca_uM_100_500'][1]:.4f} uM; "
              f"SK z {d['z_100_500'][0]:.4f}-{d['z_100_500'][1]:.4f}"
              + (f"; envelope at spikes {d['env_at_spikes']}" if 'env_at_spikes' in d else ''))
    cell = P2.build_cell()
    g = cell['gbar']
    K = dict(qt=float(ch.qt),
             SKv3_tau_ms={v: float(ch.SKv3_1_m_tau(v)) for v in (-70.0, -65.0, -60.0, -50.0, 0.0)},
             NaTa_m_tau_ms={v: float(ch.NaTa_t_m_tau(v)) for v in (-70.0, -65.0, -60.0, -50.0)},
             SKv3_m_inf={v: float(ch.SKv3_1_m_inf(v)) for v in (-65.0, -60.0)},
             Nap_m_inf={v: float(ch.Nap_Et2_m_inf(v)) for v in (-65.0, -60.0)},
             NaTa_m_inf={v: float(ch.NaTa_t_m_inf(v)) for v in (-65.0, -60.0)},
             gbar_soma_mScm2=dict(zip(P2.CHAN_NAMES, map(float, g[0]))),
             gbar_ais_mScm2=dict(zip(P2.CHAN_NAMES, map(float, g[2]))),
             NaTa_over_Nap_soma=float(g[0, 0] / g[0, 1]), NaTa_over_Nap_ais=float(g[2, 0] / g[2, 1]),
             ca_tau_ms_soma=float(cell['ca_tau'][0]), ca_gamma_soma=float(cell['ca_gamma'][0]),
             z_inf_at_uM={c: float(1.0 / (1.0 + (0.00043 / (c * 1e-3)) ** 4.8)) for c in (0.1, 0.15, 0.18, 0.43)})
    print(json.dumps(K, indent=1))
    S = {k: float(summ[k]) for k in summ.files}
    print({k: round(v, 4) for k, v in S.items() if k.startswith(('V_amp', 'dI_NaTa', 'dI_Nap', 'dI_SKv3', 'dI_SK_',
                                                                 'dI_CaHVA', 'dI_Im', 'dI_pas'))})
    json.dump(dict(conditions=N, kinetics=K, summary=S, i_inject=P2.I_INJECT, dt=P2.DT), open(out_json, 'x'),
              indent=1, default=str)


if __name__ == '__main__':
    main()
