"""
PDF + PNG saving for the 2026-10-06 paper figures. The user asked on 2026-10-06 for images "at maximum resolution
while still being able to be included in a Microsoft PowerPoint presentation".

PNG: saved at the largest whole dpi at which the bitmap (bbox_inches='tight') has at most MAX_PIXELS pixels.
MAX_PIXELS = 100,000,000 is the bitmap size Microsoft documents for PowerPoint 2013, 2016, 2019 and 365: "PowerPoint
can support bitmaps up to 100,000,000 pixels (width x height)" (Microsoft Learn, "How to export high-resolution
(high-dpi) slides from PowerPoint"). That page states the limit for slide export. Agg's limit of under 2**16 pixels
per side is also kept. The dpi is written into the PNG, so PowerPoint inserts the picture at the figure's size in
inches.
PDF: as in the plotting modules (bbox_inches='tight', dpi=300).
Each PNG is logged in <figdir>/png_sizes_2026_10_06.tsv (name, dpi, width, height, pixels, bytes). Files are
never overwritten.
"""
import math
import os

MAX_PIXELS = 100_000_000
MAX_SIDE = 2 ** 16 - 1
PDF_DPI = 300


def _png_size(path):
    with open(path, 'rb') as f:
        b = f.read(24)
    return int.from_bytes(b[16:20], 'big'), int.from_bytes(b[20:24], 'big')


def save_pdf_png(fig, figdir, name, pdf_kw=None):
    os.makedirs(figdir, exist_ok=True)
    pdf = os.path.join(figdir, f'{name}.pdf')
    png = os.path.join(figdir, f'{name}.png')
    for p in (pdf, png):
        if os.path.exists(p):
            raise FileExistsError(p)
    fig.savefig(pdf, **(pdf_kw or dict(bbox_inches='tight', dpi=PDF_DPI)))
    pad = fig.get_tightbbox(fig.canvas.get_renderer()).padded(0.1)  # inches; savefig's default pad_inches
    dpi = int(min(math.sqrt(MAX_PIXELS / (pad.width * pad.height)), MAX_SIDE / max(pad.width, pad.height)))
    tmp = png[:-4] + '.tmp.png'
    while True:
        fig.savefig(tmp, bbox_inches='tight', dpi=dpi)
        w, h = _png_size(tmp)
        if w * h <= MAX_PIXELS and max(w, h) <= MAX_SIDE:
            break
        dpi -= 1
    os.rename(tmp, png)
    log = os.path.join(figdir, 'png_sizes_2026_10_06.tsv')
    new = not os.path.exists(log)
    with open(log, 'a') as f:
        if new:
            f.write('name\tdpi\twidth_px\theight_px\tpixels\tbytes\n')
        f.write(f'{name}\t{dpi}\t{w}\t{h}\t{w * h}\t{os.path.getsize(png)}\n')
    return dpi, w, h
