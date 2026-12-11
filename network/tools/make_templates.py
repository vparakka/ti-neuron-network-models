#!/usr/bin/env python3
"""Write network/vc2010_templates.hoc from ModelDB 141273's lightgamma_network_DB.hoc.

    python3 make_templates.py <lightgamma_network_DB.hoc> <out.hoc>

The templates file is a verbatim copy of lines 1-940 (section acell_home_, synapse and cell templates) and
lines 1125-1157 (blank line + FeedX template) of lightgamma_network_DB.hoc, with LF line endings and a
4-line header. The network itself is built by vc2010_net.py. The result is checked against the sha1 of the
file used for the paper's simulations.
"""
import hashlib
import os
import sys

SHA1 = 'c692864feb96acbd00b255d30ffb556fc6ac6f71'
HEADER = [
    b'// vc2010_templates.hoc: verbatim copy of lightgamma_network_DB.hoc (ModelDB 141273)',
    b'// lines 1-940 (section acell_home_, synapse and cell templates) and lines 1126-1157 (FeedX template).',
    b'// Line endings converted to LF; no other change. Network construction is done in vc2010_net.py.',
    b'',
]


def main(src, out):
    lines = open(src, 'rb').read().replace(b'\r\n', b'\n').split(b'\n')
    text = b'\n'.join(HEADER + lines[0:940] + lines[1124:1157]) + b'\n'
    sha = hashlib.sha1(text).hexdigest()
    if sha != SHA1:
        raise SystemExit(f'make_templates.py: sha1 {sha} differs from {SHA1}: is {src} the ModelDB 141273 file?')
    if os.path.exists(out):
        raise SystemExit(f'make_templates.py: {out} exists')
    with open(out, 'xb') as fh:
        fh.write(text)
    print(f'wrote {out} (sha1 {sha})')


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
