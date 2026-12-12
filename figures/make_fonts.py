"""Copies of GNU FreeFont FreeSans (/usr/share/fonts/truetype/freefont/) with only the DSIG (digital signature)
table removed. With the DSIG table, matplotlib 3.9.4 Type 42 embedding of FreeSans gives an EPS that Ghostscript
rejects (/invalidfont) and a PDF that poppler flags (font type mismatch); without it both are clean. Glyphs, metrics
and names are unchanged. FreeFont is GPL-3 with the font exception, so embedding in figures is permitted."""
import os
import sys
from fontTools.ttLib import TTFont

SRC = '/usr/share/fonts/truetype/freefont'
OUT = sys.argv[1] if len(sys.argv) > 1 else sys.exit('usage: make_fonts.py OUTDIR   (fonts/ holds the files this '
                                                      'script made; OUTDIR must not exist)')
os.makedirs(OUT, exist_ok=False)
for f in ('FreeSans.ttf', 'FreeSansBold.ttf', 'FreeSansOblique.ttf', 'FreeSansBoldOblique.ttf'):
    t = TTFont(os.path.join(SRC, f))
    assert 'DSIG' in t
    del t['DSIG']
    t.save(os.path.join(OUT, f))
    print(f, sorted(TTFont(os.path.join(OUT, f)).keys()) == sorted(k for k in TTFont(os.path.join(SRC, f)).keys() if k != 'DSIG'))
