#!/bin/bash
# Assemble the NEURON model of the network and build the specs of the GPU code.
# Run once, after bash ../third_party/fetch_modeldb_141273.sh, in the NEURON environment (environment/README.md):
#   bash setup_network.sh
# 1. network/mod/: the 11 ModelDB mechanisms (unchanged) next to our tifield.mod, compiled with nrnivmodl
# 2. network/vc2010_templates.hoc: cell and synapse templates, copied verbatim from ModelDB (tools/make_templates.py)
# 3. network/data/spec_{RS,FS,LTS,NET}.npz: the models exported from NEURON for the GPU code (vc2010_export.py),
#    checked array by array against the specs of the paper's runs (tools/check_specs.py)
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
MDB=$HERE/../third_party/modeldb_141273
PY=${PYTHON:-python3}
[ -d "$MDB" ] || { echo "run third_party/fetch_modeldb_141273.sh first"; exit 1; }
for m in ar cad ca cat fdsexp2syn Gfluct gnetstim kca km kv na_2; do
    [ -e "$HERE/mod/$m.mod" ] || cp "$MDB/$m.mod" "$HERE/mod/$m.mod"
done
[ -e "$HERE/vc2010_templates.hoc" ] || "$PY" -B "$HERE/tools/make_templates.py" "$MDB/lightgamma_network_DB.hoc" "$HERE/vc2010_templates.hoc"
(cd "$HERE/mod" && nrnivmodl > nrnivmodl.log 2>&1) || { echo "nrnivmodl failed: see mod/nrnivmodl.log"; exit 1; }
for m in RS FS LTS NET; do
    [ -e "$HERE/data/spec_$m.npz" ] || "$PY" -B "$HERE/vc2010_export.py" spec "$m" "$HERE/data/spec_$m.npz"
done
"$PY" -B "$HERE/tools/check_specs.py" "$HERE/data"
