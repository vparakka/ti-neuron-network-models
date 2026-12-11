#!/usr/bin/env python3
"""Compare node-level specs (vc2010_axon_export.py spec) of the same name in two folders (2026-11-21).
Usage: compare_specs.py OLD_DIR NEW_DIR OUTFILE   (OUTFILE is new)
Per file: keys only in OLD, keys only in NEW, keys whose arrays differ (shape/dtype or values; floats compared
exactly, NaN == NaN) with the number of differing entries and the largest absolute difference, and the number of
identical keys.  Report only; nothing is asserted."""
import os
import sys

import numpy as np


def same(a, b):
    if a.shape != b.shape or a.dtype != b.dtype:
        return False, "shape/dtype %s %s -> %s %s" % (a.shape, a.dtype, b.shape, b.dtype)
    if a.dtype.kind == "f":
        eq = (a == b) | (np.isnan(a) & np.isnan(b))
        if eq.all():
            return True, ""
        d = np.abs(np.where(eq, 0.0, a - b))
        return False, "%d of %d differ, max |diff| %.6g" % (int((~eq).sum()), a.size, float(np.nanmax(d)))
    eq = a == b
    if np.all(eq):
        return True, ""
    return False, "%d of %d differ" % (int(np.size(eq) - np.sum(eq)), a.size)


def main(old, new, outfile):
    lines = []
    for fn in sorted(os.listdir(new)):
        if not fn.endswith(".npz"):
            continue
        if not os.path.isfile(os.path.join(old, fn)):
            lines.append("%s: not in OLD" % fn)
            continue
        A, B = np.load(os.path.join(old, fn), allow_pickle=True), np.load(os.path.join(new, fn), allow_pickle=True)
        ka, kb = set(A.files), set(B.files)
        diff, nsame = [], 0
        for k in sorted(ka & kb):
            ok, msg = same(A[k], B[k])
            if ok:
                nsame += 1
            else:
                diff.append("    %s: %s" % (k, msg))
        lines.append("%s: identical keys %d; only OLD %s; only NEW %s; differing %d" % (
            fn, nsame, sorted(ka - kb), sorted(kb - ka), len(diff)))
        lines.extend(diff)
    with open(outfile, "x") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit(__doc__)
    main(*sys.argv[1:])
