#!/bin/bash
# Download ModelDB 141273 (Vierling-Claassen et al. 2010, Front Hum Neurosci 4:198) into
# third_party/modeldb_141273/ and check every file against modeldb_141273.sha1.
#   bash fetch_modeldb_141273.sh              # download from ModelDB
#   bash fetch_modeldb_141273.sh <file.zip>   # use a zip downloaded before
# The files are not part of this repository; see THIRD_PARTY.md for their source and terms.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
DEST=$HERE/modeldb_141273
URL=${MODELDB_141273_URL:-https://modeldb.science/download/141273}
if [ -e "$DEST" ]; then echo "$DEST exists: remove it first"; exit 1; fi
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
if [ $# -ge 1 ]; then
    cp "$1" "$TMP/141273.zip"
else
    curl -fsSL "$URL" -o "$TMP/141273.zip"
fi
unzip -q "$TMP/141273.zip" -d "$TMP/x"
mv "$TMP/x/Vierling-ClaassenEtAl2010" "$DEST"
find "$DEST" -name .DS_Store -delete
(cd "$DEST" && sha1sum -c --quiet "$HERE/modeldb_141273.sha1")
echo "ModelDB 141273: $(wc -l < "$HERE/modeldb_141273.sha1") files checked in $DEST"
