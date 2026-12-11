#!/bin/bash
# Build the axon-arbor models from their third-party sources. Run once, in the NEURON environment
# (environment/README.md), after
#   bash ../third_party/fetch_modeldb_141273.sh; bash ../third_party/fetch_modeldb_241165.sh
#   python3 -I ../third_party/fetch_bbp_portal.py; Wang et al. 2022's nrn.zip in ../third_party/wang2022/ (README there)
#   bash ../network/setup_network.sh
# 1. arbor/nrn_mod/: the 30 mechanisms of data/nrn_mod_sources.tsv (Aberra et al. 2018, Blue Brain portal, Wang et al.
#    2022, ModelDB 141273 and our tifield.mod), each checked by sha1, compiled with nrnivmodl
# 2. arbor/nrn_cells/: Wang et al.'s hoc files and cells; copies of their two pyramidal cells with Blue Brain's
#    replace_axon() restored (the yardstick's stub variants) and the portal interneurons with replace_axon() commented
#    out, as used by Wang et al.'s code (data/nrn_cells.sha1)
# 3. arbor/data/builds/<cell>/: the myelinated axons (build_axon.py: Wang et al.'s code, 36 degC; data/builds.sha1)
# 4. arbor/data/specs/: the cells exported for the CPU and GPU solvers (vc2010_axon_export.py), checked array by array
#    against the specs of the paper's runs (data/spec_checksums.json)
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
TP=$HERE/../third_party
PY=${PYTHON:-python3}
WANG=$TP/wang2022/nrn/nrn
if [ ! -d "$WANG" ]; then
    [ -f "$TP/wang2022/nrn.zip" ] || { echo "put Wang et al. 2022's nrn.zip in third_party/wang2022/ (see README.md there)"; exit 1; }
    (cd "$TP/wang2022" && echo "b1430beef6a2b8ea61d45161caa22e244842b9d4  nrn.zip" | sha1sum -c --quiet - && unzip -q nrn.zip -d nrn)
fi

# 1. mechanisms
mkdir -p "$HERE/nrn_mod"
grep -v '^#' "$HERE/data/nrn_mod_sources.tsv" | while IFS=$'\t' read -r mod src sha; do
    [ -e "$HERE/nrn_mod/$mod" ] || cp "$TP/$src" "$HERE/nrn_mod/$mod"
    echo "$sha  $mod"
done > "$HERE/nrn_mod/sources.sha1"
(cd "$HERE/nrn_mod" && sha1sum -c --quiet sources.sha1) || { echo "nrn_mod: a mechanism differs from the paper's"; exit 1; }
(cd "$HERE/nrn_mod" && nrnivmodl > nrnivmodl.log 2>&1) || { echo "nrnivmodl failed: see nrn_mod/nrnivmodl.log"; exit 1; }

# 2. cells for Wang et al.'s code
NC=$HERE/nrn_cells
BB=$NC/cells/blue_brain_cells
mkdir -p "$BB"
for f in cell_chooser defvars edit_morphology interp_coordinates myelin_biophysics; do
    ln -sfn "$WANG/$f.hoc" "$NC/$f.hoc"
done
for c in L5_TTPC2_cADpyr232_1 L23_PC_cADpyr229_1; do
    ln -sfn "$WANG/cells/blue_brain_cells/$c" "$BB/$c"
    if [ ! -d "$BB/${c}_stub" ]; then
        cp -r "$WANG/cells/blue_brain_cells/$c" "$BB/${c}_stub"
        sed -i 's#^    //replace_axon()$#    replace_axon()#' "$BB/${c}_stub/template.hoc"
    fi
done
for c in L23_LBC_cNAC187_1 L23_MC_cACint209_1; do
    if [ ! -d "$BB/$c" ]; then
        cp -r "$TP/bbp_portal_2015/extracted/$c/$c" "$BB/$c"
        sed -i 's#^    replace_axon()$#    //replace_axon()#' "$BB/$c/template.hoc"
    fi
done
(cd "$NC" && sha1sum -c --quiet "$HERE/data/nrn_cells.sha1") || { echo "nrn_cells: a template differs"; exit 1; }

# 3. axons
mkdir -p "$HERE/data/builds"
for c in L5_TTPC2_cADpyr232_1 L23_PC_cADpyr229_1 L23_LBC_cNAC187_1 L23_MC_cACint209_1; do
    [ -d "$HERE/data/builds/$c" ] || "$PY" -I -B "$HERE/build_axon.py" "$c" "$HERE/data/builds" > "$HERE/data/builds/$c.log" 2>&1
done
(cd "$HERE/data/builds" && sha1sum -c --quiet ../builds.sha1) || { echo "builds differ from the paper's"; exit 1; }

# 4. specs for the solvers
mkdir -p "$HERE/data/specs"
for m in TI TIAX:corrected TIAX:aberra RSAX:corrected RSAX:aberra FS1AX:corrected FS1AX:aberra LTSAX:corrected; do
    f="$HERE/data/specs/spec_${m/:/_}.npz"
    [ -e "$f" ] || "$PY" -I -B "$HERE/vc2010_axon_export.py" spec "$m" "$f" > "${f%.npz}.log" 2>&1
done
"$PY" -B "$HERE/../network/tools/check_specs.py" "$HERE/data/specs" "$HERE/data/spec_checksums.json"
