"""Shared style for the journal-size figures (IOP: 8.5 cm or 15 cm wide, 8-12 pt text, Helvetica-family font).

FreeSans is the GNU TrueType clone of Helvetica (URW Nimbus Sans L); it is embedded as a Type 42 font in the PDF
and EPS files. Every text is 8 pt, panel letters 10 pt bold. No artist uses transparency, so the EPS (which has
none) shows exactly what the PDF shows; save() refuses a figure with a partly transparent artist.
"""
import os
import sys

sys.dont_write_bytecode = True
import matplotlib  # noqa: E402

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402

TOP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))         # repository root
RES = os.path.join(TOP, 'results')                                         # the paper's processed outputs
DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')   # small inputs not in results/
FIGDIR = os.environ.get('FIG_OUT') or sys.exit('set FIG_OUT: the output folder (figures/README.md)')
CM = 1 / 2.54
W1, W2 = 8.5 * CM, 15.0 * CM          # IOP single- and double-column widths (inches)
FS = 8                                 # every text, pt
VM = 'V m$^{-1}$'                      # unit of field strength, as in the manuscript
UM = 'µm'

# DSIG-free copies of FreeSans (make_fonts.py): the system files' DSIG table breaks Type 42 embedding in
# matplotlib 3.9.4 (EPS rejected by Ghostscript). The system FreeFont entries are removed so only the copies match.
FONTDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'fonts')
font_manager.fontManager.ttflist = [e for e in font_manager.fontManager.ttflist if 'freefont' not in e.fname]
for f in ('FreeSans.ttf', 'FreeSansBold.ttf', 'FreeSansOblique.ttf', 'FreeSansBoldOblique.ttf'):
    font_manager.fontManager.addfont(os.path.join(FONTDIR, f))
for _w, _st, _f in (('normal', 'normal', 'FreeSans.ttf'), ('bold', 'normal', 'FreeSansBold.ttf'),
                    ('normal', 'italic', 'FreeSansOblique.ttf')):
    assert font_manager.findfont(font_manager.FontProperties(family='FreeSans', weight=_w, style=_st),
                                 fallback_to_default=False) == os.path.join(FONTDIR, _f)

plt.rcParams.update({
    'font.family': 'FreeSans', 'font.size': FS, 'axes.labelsize': FS, 'axes.titlesize': FS,
    'xtick.labelsize': FS, 'ytick.labelsize': FS, 'legend.fontsize': FS, 'legend.title_fontsize': FS,
    'figure.titlesize': FS, 'figure.labelsize': FS,
    'mathtext.fontset': 'custom', 'mathtext.rm': 'FreeSans', 'mathtext.it': 'FreeSans:italic',
    'mathtext.bf': 'FreeSans:bold', 'mathtext.sf': 'FreeSans', 'mathtext.default': 'regular',
    'pdf.fonttype': 42, 'ps.fonttype': 42, 'axes.unicode_minus': True,
    'axes.linewidth': 0.6, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'xtick.minor.width': 0.4,
    'ytick.minor.width': 0.4, 'xtick.major.size': 2.5, 'ytick.major.size': 2.5, 'xtick.minor.size': 1.5,
    'ytick.minor.size': 1.5, 'xtick.major.pad': 2, 'ytick.major.pad': 2,
    'lines.linewidth': 1.0, 'lines.markersize': 3.5, 'patch.linewidth': 0.5, 'errorbar.capsize': 1.5,
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.titlepad': 3, 'axes.labelpad': 2,
    'legend.frameon': False, 'legend.framealpha': 1.0, 'legend.handlelength': 1.6, 'legend.handletextpad': 0.4, 'legend.labelspacing': 0.25,
    'legend.borderaxespad': 0.3, 'legend.borderpad': 0.2, 'legend.columnspacing': 1.0,
    'grid.color': '#e3e3e3', 'grid.linewidth': 0.4, 'axes.axisbelow': True,
    'figure.dpi': 150, 'savefig.dpi': 600, 'figure.constrained_layout.use': False,
    'figure.constrained_layout.h_pad': 0.02, 'figure.constrained_layout.w_pad': 0.02,
    'figure.constrained_layout.hspace': 0.02, 'figure.constrained_layout.wspace': 0.02,
})


def run_dir(name, what):
    """Folder of one of the reader's own runs, from the environment variable `name` (larger inputs that are
    not in the repository: figures/README.md)."""
    value = os.environ.get(name, '').rstrip('/')
    if not value:
        sys.exit('set %s: %s (figures/README.md)' % (name, what))
    return value


def num(fmt, *v):
    """Format numbers with a true minus sign (U+2212)."""
    return (fmt % v).replace('-', '\u2212')


def blend(color, alpha):
    """Opaque colour that alpha-blending `color` over white would give."""
    r, g, b = matplotlib.colors.to_rgb(color)
    return (1 - alpha + alpha * r, 1 - alpha + alpha * g, 1 - alpha + alpha * b)


def letter(sf, s):
    """Panel letter '(a)' at the top left of a subfigure (part of the constrained layout)."""
    sf.suptitle('(%s)' % s, x=0.0, ha='left', fontsize=10, fontweight='bold')


def new(width, height_cm):
    return plt.figure(figsize=(width, height_cm * CM), layout='constrained')


def _check_opaque(fig):
    bad = []
    for a in fig.findobj():
        if hasattr(a, 'get_visible') and not a.get_visible():
            continue
        al = a.get_alpha() if hasattr(a, 'get_alpha') else None
        if al is not None and al < 1:
            bad.append(type(a).__name__)
        for getter in ('get_facecolor', 'get_edgecolor', 'get_color'):
            if hasattr(a, getter):
                try:
                    c = np.atleast_2d(matplotlib.colors.to_rgba_array(getattr(a, getter)()))
                except (ValueError, TypeError):
                    continue
                if c.size and np.any((c[:, 3] > 0) & (c[:, 3] < 1)):
                    bad.append('%s.%s' % (type(a).__name__, getter))
    return bad


def save(fig, name, allow_alpha=()):
    bad = [b for b in _check_opaque(fig) if b not in allow_alpha]
    if bad:
        raise RuntimeError('partly transparent artists in %s: %s' % (name, sorted(set(bad))))
    os.makedirs(FIGDIR, exist_ok=True)
    w, h = fig.get_size_inches()
    # The PDF save runs constrained layout; the layout is then frozen so that the EPS and the PNG preview get
    # exactly the same positions (otherwise each backend re-runs the layout and the EPS can differ).
    fig.savefig(os.path.join(FIGDIR, '%s.pdf' % name), facecolor='white')
    pos = [a.get_position().bounds for a in fig.get_axes()]
    fig.set_layout_engine('none')
    fig.savefig(os.path.join(FIGDIR, '%s.eps' % name), facecolor='white')
    fig.savefig(os.path.join(FIGDIR, '%s_preview.png' % name), dpi=300, facecolor='white')
    assert pos == [a.get_position().bounds for a in fig.get_axes()], 'layout moved after the PDF'
    plt.close(fig)
    print('%s: %.2f x %.2f cm' % (name, w / CM, h / CM), flush=True)
