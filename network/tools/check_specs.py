#!/usr/bin/env python3
"""Check rebuilt GPU specs (data/spec_{RS,FS,LTS,NET}.npz, written by vc2010_export.py spec) against the
arrays of the specs used for the paper's simulations (data/spec_checksums.json: dtype, shape and sha1 of
every array).

    python3 check_specs.py <network/data>
    python3 check_specs.py <folder> <checksums.json>     (arbor/setup_arbor.sh: arbor/data/specs)
"""
import hashlib
import json
import os
import sys

import numpy as np


def main(folder, checksums=None):
    ref = json.load(open(checksums or os.path.join(folder, 'spec_checksums.json')))
    bad = 0
    for model, arrays in sorted(ref.items()):
        d = np.load(os.path.join(folder, f'spec_{model}.npz'), allow_pickle=False)
        if sorted(d.files) != sorted(arrays):
            print(f'{model}: array names differ: {sorted(set(d.files) ^ set(arrays))}')
            bad += 1
            continue
        diff = [k for k, (dtype, shape, sha) in arrays.items()
                if (str(d[k].dtype), list(d[k].shape), hashlib.sha1(np.ascontiguousarray(d[k]).tobytes()).hexdigest())
                != (dtype, shape, sha)]
        print(f'spec_{model}.npz: {len(arrays) - len(diff)}/{len(arrays)} arrays identical' + (f'; differ: {diff}' if diff else ''))
        bad += bool(diff)
    print('RESULT:', 'all specs identical to the paper\'s' if not bad else 'DIFFERENCES FOUND')
    return bad


if __name__ == '__main__':
    sys.exit(main(*sys.argv[1:3]))
