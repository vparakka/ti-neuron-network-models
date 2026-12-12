"""Save the 3-D points of the three VC2010 model cells and the grid constants used by figure 1(d).

Same cells and steps as vc2010_analysis.morphology_figure (h.Layer2_pyr, h.Layer2_basket, h.Layer2_som, then
h.define_shape()); coordinates relative to the soma centre, as there. Writes OUTDIR/vc2010_cells_geometry.npz only (OUTDIR must exist).
Run with the NEURON environment (environment/README.md) after network/setup_network.sh:
python -I -B figures/extract_vc2010_cells.py OUTDIR
"""
import os
import sys

sys.dont_write_bytecode = True
OUT = os.path.join(os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else
                   sys.exit('usage: python -I -B extract_vc2010_cells.py OUTDIR'), 'vc2010_cells_geometry.npz')
VC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'network')   # after setup_network.sh
sys.path.insert(0, VC)
os.chdir(VC)  # the package loads its hoc and mechanism files relative to its folder
import numpy as np  # noqa: E402
import vc2010_net as vc  # noqa: E402
from neuron import h  # noqa: E402

cells = {'RS': h.Layer2_pyr(), 'FS': h.Layer2_basket(), 'LTS': h.Layer2_som()}
h.define_shape()
arr = {}
for name, c in cells.items():
    x0, y0 = (c.soma.x3d(0) + c.soma.x3d(1)) / 2, (c.soma.y3d(0) + c.soma.y3d(1)) / 2
    pts, ptr, diam, secnames = [], [0], [], []
    for sec in c.all:
        p = [(sec.x3d(i) - x0, sec.y3d(i) - y0) for i in range(sec.n3d())]
        pts += p
        ptr.append(len(pts))
        diam.append(sec.diam)
        secnames.append(sec.name())
    arr[name + '_xy'] = np.array(pts)
    arr[name + '_ptr'] = np.array(ptr)
    arr[name + '_diam'] = np.array(diam)
    arr[name + '_hname'] = np.array(c.hname().split('[')[0])
arr['FS_POS'] = np.array(vc.FS_POS, float)
arr['LTS_POS'] = np.array(vc.LTS_POS, float)
arr['FS_XY'] = np.array([vc.FS_X, vc.FS_Y], float)
with open(OUT, 'xb') as f:
    np.savez(f, **arr)
print({k: v.shape for k, v in arr.items()})
