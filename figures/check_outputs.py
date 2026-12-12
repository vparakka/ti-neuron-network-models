"""Checks of figures/: page size, embedded fonts (PDF and EPS), and EPS vs PDF raster agreement (150 dpi)."""
import glob
import os
import re
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image

FIG = os.environ.get('FIG_OUT') or sys.exit('set FIG_OUT: the folder of figures to check (figures/README.md)')
tmp = tempfile.mkdtemp(dir=os.environ.get('CHECK_TMP'))
print('name\twidth_cm\theight_cm\tpdf_fonts\teps_fonts\teps_vs_pdf_mean_absdiff\tmax_ink_offset_px')
bad = 0
for pdf in sorted(glob.glob(os.path.join(FIG, '*.pdf'))):
    name = os.path.basename(pdf)[:-4]
    eps = pdf[:-4] + '.eps'
    info = subprocess.run(['pdfinfo', pdf], capture_output=True, text=True).stdout
    w, h = map(float, re.search(r'Page size:\s+([\d.]+) x ([\d.]+)', info).groups())
    fonts = subprocess.run(['pdffonts', pdf], capture_output=True, text=True).stdout.splitlines()[2:]
    pf = sorted({ln.split()[0].split('+')[-1] + ('(emb)' if ' yes ' in ln else '(NOT emb)') for ln in fonts})
    es = open(eps, 'rb').read().decode('latin-1')
    ef = sorted(set(re.findall(r'/FontName /([^\s]+)', es)))
    a = os.path.join(tmp, name + '_pdf.png')
    b = os.path.join(tmp, name + '_eps.png')
    subprocess.run(['pdftoppm', '-r', '150', '-png', '-singlefile', pdf, a[:-4]], check=True,
                   stderr=subprocess.DEVNULL)   # poppler parses the PDF (warnings, if any, are counted below)
    warn = subprocess.run(['pdftoppm', '-r', '20', '-png', '-singlefile', pdf, os.path.join(tmp, 'w')],
                          capture_output=True, text=True).stderr.strip()
    # same rasterizer for both files: Ghostscript renders the PDF too
    subprocess.run(['gs', '-q', '-dSAFER', '-dBATCH', '-dNOPAUSE', '-sDEVICE=png16m', '-r150',
                    '-dTextAlphaBits=4', '-dGraphicsAlphaBits=4', '-sOutputFile=' + a, pdf], check=True)
    subprocess.run(['gs', '-q', '-dSAFER', '-dBATCH', '-dNOPAUSE', '-dEPSCrop', '-sDEVICE=png16m', '-r150',
                    '-dTextAlphaBits=4', '-dGraphicsAlphaBits=4', '-sOutputFile=' + b, eps], check=True)
    A = np.asarray(Image.open(a).convert('L'), float)
    B = np.asarray(Image.open(b).convert('L'), float)
    hh, ww = min(A.shape[0], B.shape[0]), min(A.shape[1], B.shape[1])
    d = float(np.abs(A[:hh, :ww] - B[:hh, :ww]).mean())
    ia, ib = np.argwhere(A < 200), np.argwhere(B < 200)
    off = int(max(np.abs(ia.min(0) - ib.min(0)).max(), np.abs(ia.max(0) - ib.max(0)).max()))
    ok = (all('(emb)' in f and 'FreeSans' in f for f in pf) and all('FreeSans' in f for f in ef) and d < 1.5 and off <= 2
          and not warn)
    bad += not ok
    print('%s\t%.2f\t%.2f\t%s\t%s\t%.3f\t%d%s' % (name, w / 72 * 2.54, h / 72 * 2.54, ','.join(pf), ','.join(ef), d, off,
                                               '' if ok else '\tCHECK'))
print('figures needing a look:', bad)
