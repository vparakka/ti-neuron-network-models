#!/bin/bash
# Download ModelDB 241165 (Aberra, Peterchev and Grill 2018, J Neural Eng 15:066023) into
# third_party/modeldb_241165/AberraEtAl2018/.
#   bash fetch_modeldb_241165.sh              # download from ModelDB
#   bash fetch_modeldb_241165.sh <file.zip>   # use a zip downloaded before
# Only its mechanisms/*.mod files are used (arbor/setup_arbor.sh checks each against arbor/data/nrn_mod_sources.tsv).
# The files are not part of this repository; see THIRD_PARTY.md for their source and license (CC BY-NC-SA 4.0).
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
DEST=$HERE/modeldb_241165
URL=${MODELDB_241165_URL:-https://modeldb.science/download/241165}
SHA1_2026_11_20=fd4bba8e79bf518f444e5a43d6c99608df3418b0   # the zip used for the paper (11,853,759 bytes)
if [ -e "$DEST" ]; then echo "$DEST exists: remove it first"; exit 1; fi
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
if [ $# -ge 1 ]; then cp "$1" "$TMP/241165.zip"; else curl -fsSL "$URL" -o "$TMP/241165.zip"; fi
SHA=$(sha1sum "$TMP/241165.zip" | cut -c1-40)
[ "$SHA" == "$SHA1_2026_11_20" ] || echo "note: zip sha1 $SHA differs from the 2026-11-20 download; the .mod files are checked later"
mkdir -p "$DEST"
unzip -q "$TMP/241165.zip" -d "$TMP/x"
mv "$TMP/x/AberraEtAl2018" "$DEST/AberraEtAl2018"
echo "ModelDB 241165 in $DEST/AberraEtAl2018"
