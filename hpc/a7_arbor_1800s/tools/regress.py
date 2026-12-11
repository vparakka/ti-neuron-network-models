"""Regression test (2026-11-23): the current gpu_arbor must reproduce, bit for bit, a saved result of the
package's 53 simulations (results/arbor1800.npz of a flow-test run, 0.1 s of TI), and its ms/step is printed.
Usage: NUMBA_CACHE_DIR=<tmp> PYTHONDONTWRITEBYTECODE=1 venv_gpu/bin/python -I -B tools/regress.py RESULT_NPZ"""
import os
import sys
import time

sys.dont_write_bytecode = True
PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [PKG, os.path.join(PKG, "model")]
import numpy as np                                        # noqa: E402
import ti_arbor1800 as drv                                # noqa: E402
import gpu_arbor as ga                         # noqa: E402

old = np.load(sys.argv[1], allow_pickle=True)
ta, cell, st0, mon, names = drv.build()
conds = list(zip(old["f2"].tolist(), old["E"].tolist()))
n = int(round(float(old["ti_s"]) / (drv.DT * 1e-3)))
g = drv.new_gpu(ga, ta, cell, st0, mon, conds)
g.advance(200)                                            # compile
g = drv.new_gpu(ga, ta, cell, st0, mon, conds)
t0 = time.time()
g.advance(n)
el = time.time() - t0
s = g.get_state()
sp = ga.ArborGPU.spike_lists(s)
same = (np.array_equal(s["n_spk"], old["n_spikes"]) and np.array_equal(s["mon_n"], old["mon_counts"])
        and np.array_equal(s["state"], old["final_state"])
        and all(np.array_equal(x, y) for x, y in zip(sp, old["spike_times"])))
print("%d simulations x %d steps: %.3f ms/step; bit-identical to %s: %s" % (len(conds), n, 1e3 * el / n,
                                                                           sys.argv[1], same))
