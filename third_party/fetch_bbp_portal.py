#!/usr/bin/env python3
"""Fetch the four single-cell models used here from the Blue Brain NMC portal 2015 archive
(hoc_combos_syn.1_0_10.allzips.tar, 785,551,360 bytes) with HTTP Range requests, check their sha1 and unzip them.

    python3 -I fetch_bbp_portal.py                 # download into third_party/bbp_portal_2015/ (must not exist)
    python3 -I fetch_bbp_portal.py --from-dir DIR  # use <member>.zip files downloaded before

Reads only the tar headers (512-byte ranges) to locate the members, then downloads only their bytes. Writes
bbp_portal_2015/zips/<member>.zip, bbp_portal_2015/extracted/<member>/ and MANIFEST.tsv. Stops if the server does
not answer a Range request with 206 or a member's sha1 differs from the one used for the paper.
Members: the interneurons L23_LBC_cNAC187_1 and L23_MC_cACint209_1 (the network's FS and LTS cells with axons) and
two cells whose mechanisms KdShu2007.mod and StochKv.mod are compiled with the others (arbor/setup_arbor.sh).
License: the portal's non-commercial terms (THIRD_PARTY.md); the files are not part of this repository.
"""
import hashlib
import http.client
import os
import re
import shutil
import sys
import zipfile

HOST = "bbp.epfl.ch"
PATH = "/nmc-portal/assets/documents/static/Download/hoc_combos_syn.1_0_10.allzips.tar"
TOTAL = 785551360  # bytes, from the HEAD request of 2026-11-20
WANT = {  # member: sha1 of its zip (2026-11-20)
    "L23_LBC_cNAC187_1": "1046db642b93959b57b95c323a81e77789bc15d2",
    "L23_MC_cACint209_1": "c9bab6f9cd26b9285ea0d3461fce9ad8f0785b4a",
    "L23_NBC_dNAC222_5": "92f9e8f01a1d8d153a32f92ca036c7b900f45b59",
    "L23_NBC_cIR216_1": "eea8c190ea84757ff69fa51e9fd8d9e798319b2d",
}
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bbp_portal_2015")


def download():
    conn = http.client.HTTPSConnection(HOST, timeout=120)

    def rng(a, b):
        conn.request("GET", PATH, headers={"Range": "bytes=%d-%d" % (a, b)})
        r = conn.getresponse()
        if r.status != 206:
            r.close()
            raise SystemExit("Range request answered with HTTP %d; stopped" % r.status)
        return r.read()

    found, off, longname = {}, 0, None
    while off + 512 <= TOTAL and len(found) < len(WANT):
        h = rng(off, off + 511)
        if len(h) < 512 or h.count(0) == 512:
            break
        typ = h[156:157]
        size = int((h[124:136].rstrip(b"\0 ") or b"0"), 8)
        nb = ((size + 511) // 512) * 512
        if typ in (b"L", b"x", b"g"):
            data = rng(off + 512, off + 512 + size - 1) if size else b""
            if typ == b"L":
                longname = data.rstrip(b"\0").decode("ascii", "replace")
            elif typ == b"x":
                m = re.search(rb"\d+ path=([^\n]*)\n", data)
                longname = m.group(1).decode("ascii", "replace") if m else None
            off += 512 + nb
            continue
        name = longname or h[0:100].rstrip(b"\0").decode("ascii", "replace")
        longname = None
        base = name.split("/")[-1]
        if base.endswith(".zip") and base[:-4] in WANT:
            found[base[:-4]] = (off + 512, size)
        off += 512 + nb
    missing = sorted(set(WANT) - set(found))
    if missing:
        raise SystemExit("members not found in the archive: %s" % missing)
    return {w: rng(s, s + n - 1) for w, (s, n) in found.items()}


def main(argv):
    if os.path.exists(OUT):
        raise SystemExit("%s exists: remove it first" % OUT)
    if "--from-dir" in argv:
        d = argv[argv.index("--from-dir") + 1]
        data = {w: open(os.path.join(d, w + ".zip"), "rb").read() for w in WANT}
    else:
        data = download()
    bad = [w for w in WANT if hashlib.sha1(data[w]).hexdigest() != WANT[w]]
    if bad:
        raise SystemExit("sha1 differs from the paper's download for: %s" % bad)
    os.makedirs(os.path.join(OUT, "zips"))
    rows = []
    for w in sorted(WANT):
        z = os.path.join(OUT, "zips", w + ".zip")
        with open(z, "xb") as fh:
            fh.write(data[w])
        with zipfile.ZipFile(z) as zf:
            if zf.testzip() is not None:
                raise SystemExit("%s: zip test failed" % w)
            zf.extractall(os.path.join(OUT, "extracted", w))
        shutil.rmtree(os.path.join(OUT, "extracted", w, "__MACOSX"), ignore_errors=True)
        rows.append("%s\t%d\t%s\n" % (w, len(data[w]), WANT[w]))
    with open(os.path.join(OUT, "MANIFEST.tsv"), "x") as fh:
        fh.write("member\tsize\tsha1\n" + "".join(rows))
    print("Blue Brain portal: %d members checked and extracted in %s" % (len(rows), OUT))


if __name__ == "__main__":
    main(sys.argv[1:])
