#!/usr/bin/env python3
"""Assemble a self-contained cluster package from this repository.

    python3 hpc/make_package.py PACKAGE DEST

PACKAGE is a folder of hpc/ (for example b1_network_60s); DEST is a new folder (it must not exist). DEST receives the
package's own files (its driver, config.sh, job.sh, submit.sh, setup_env.sh, requirements.txt, README.md and tools/),
and model/ is filled with the repository files listed in hpc/PACKAGE/model_files.tsv. MANIFEST.tsv records the sha1 of
every model/ file; the driver checks it at every start, as it did in the paper's runs. Copy DEST to the cluster, fill
in config.sh and follow the package's README.md.

Some model files are made by the setup scripts (network/setup_network.sh: spec_NET.npz; arbor/setup_arbor.sh:
spec_TIAX_corrected.npz) or are results of an earlier protocol (results/...). A missing file is reported and nothing
is written.
"""
import hashlib
import os
import shutil
import sys

HPC = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HPC)


def sha1(path):
    h = hashlib.sha1()
    with open(path, 'rb') as fh:
        for block in iter(lambda: fh.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def main(name, dest):
    src = os.path.join(HPC, name)
    table = os.path.join(src, 'model_files.tsv')
    if not os.path.isfile(table):
        names = sorted(d for d in os.listdir(HPC) if os.path.isfile(os.path.join(HPC, d, 'model_files.tsv')))
        sys.exit(f'no package {name!r} in hpc/; packages: {", ".join(names)}')
    if os.path.exists(dest):
        sys.exit(f'{dest} exists; give a new folder')
    rows = [line.rstrip('\n').split('\t')[:2] for line in open(table)
            if line.strip() and not line.startswith('#')]
    missing = [repo_file for _, repo_file in rows if not os.path.isfile(os.path.join(REPO, repo_file))]
    if missing:
        sys.exit('missing repository files (run the setup scripts or the earlier protocols first):\n  '
                 + '\n  '.join(missing))
    shutil.copytree(src, dest, ignore=shutil.ignore_patterns('model_files.tsv', '__pycache__', '*.pyc'))
    manifest = ['#file\tsha1\trepository file (hpc/make_package.py)']
    for target, repo_file in rows:
        path = os.path.join(dest, target)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        shutil.copyfile(os.path.join(REPO, repo_file), path)
        if target.startswith('model/'):
            manifest.append(f'{target[len("model/"):]}\t{sha1(path)}\t{repo_file}')
    with open(os.path.join(dest, 'MANIFEST.tsv'), 'x') as fh:
        fh.write('\n'.join(manifest) + '\n')
    for f in os.listdir(dest):
        if f.endswith('.sh'):
            os.chmod(os.path.join(dest, f), 0o755)
    print(f'{dest}: {len(rows)} repository files, {len(manifest) - 1} in MANIFEST.tsv')


if __name__ == '__main__':
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], os.path.abspath(sys.argv[2]))
