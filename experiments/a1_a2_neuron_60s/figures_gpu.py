"""
Paper-1 figures with 60 s of TI, from the GPU pipeline (user request of 2026-10-07).
Runs main_gpu.main() unchanged (its PRECISION, main's DT and I_INJECT): validation, burn-in,
Na-removed control, dt check, precision check, the four 60 s grids and figures 1-11 (figures 4-8, 10 and 11 are the
ones the 60 s change affects). As in figures/paper1_figures.py, the one substitution is the
figure saver (hires_save.save_pdf_png). Outputs go to main_gpu's new folders
repo/runs/results_gpu_<stamp>/ and repo/runs/figures_gpu_<stamp>/.
Run with run_figures_gpu.sh.
"""
import os
import sys
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
TI = os.path.join(os.path.dirname(os.path.dirname(HERE)), 'neuron')   # repo/neuron (hires_save.py is there too)
sys.path.insert(0, TI)
import matplotlib.pyplot as plt  # noqa: E402
import main_gpu as MG  # noqa: E402
import plotting as P  # noqa: E402
from hires_save import save_pdf_png  # noqa: E402


def _savefig(fig, name):
    dpi, w, h = save_pdf_png(fig, P.FIGDIR, name)
    plt.close(fig)
    print(f"  Saved {name} (PNG {w} x {h} px at {dpi} dpi)")


P._savefig = _savefig

if __name__ == '__main__':
    MG.main()
