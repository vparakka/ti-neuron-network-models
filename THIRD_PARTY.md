# Third-party code and data

None of the files below are part of this repository. The scripts in `third_party/` download them and check them
against the sha1 sums of the files used for the paper; `network/setup_network.sh` and `arbor/setup_arbor.sh` then use
them unchanged. Their terms of use are set by their providers: read them on the source pages before you use or
redistribute the files.

| Source | Used for | How to get it |
|---|---|---|
| ModelDB 141273: the network of Vierling-Claassen et al. 2010 (NEURON) | `network/`: its 11 mechanisms, unchanged, and its cell and synapse templates, copied verbatim into `network/vc2010_templates.hoc` by `network/tools/make_templates.py`; `network/validate_port.py` compares the port with the original | `bash third_party/fetch_modeldb_141273.sh` (every file is checked against `third_party/modeldb_141273.sha1`) |
| ModelDB 241165: the models of Aberra et al. 2018 | `arbor/`: its `mechanisms/*.mod` files (checked against `arbor/data/nrn_mod_sources.tsv`) | `bash third_party/fetch_modeldb_241165.sh` |
| Wang et al. 2022, Duke Research Data Repository, doi:10.7924/r4n87d05r (`nrn.zip`) | `arbor/`: the hoc files `cell_chooser.hoc`, `defvars.hoc`, `edit_morphology.hoc`, `interp_coordinates.hoc` and `myelin_biophysics.hoc`, the mechanism `xtra.mod`, and the cells `L5_TTPC2_cADpyr232_1` (the axon arbor of the neuron model) and `L23_PC_cADpyr229_1` | download by hand: [third_party/wang2022/README.md](third_party/wang2022/README.md) |
| Blue Brain Neocortical Microcircuit Collaboration portal, 2015 archive `hoc_combos_syn.1_0_10.allzips.tar` | `arbor/`: the cells `L23_LBC_cNAC187_1` and `L23_MC_cACint209_1` (axons for the network's FS and LTS cells) and two cells whose mechanisms `KdShu2007.mod` and `StochKv.mod` are compiled with the others | `python3 -I third_party/fetch_bbp_portal.py` (downloads only the four members, by HTTP range requests) |

The neuron model in `neuron/` is a reduced, retuned version of the model of Hay et al. 2011, written in Python for
this work; it needs no third-party files.

**Included in this repository.** `figures/fonts/` holds four files of GNU FreeFont (FreeSans regular, bold, oblique
and bold oblique; font version 0412.4271, from the Debian package fonts-freefont-ttf 20211204+svn4273-2) with only
their DSIG table removed by `figures/make_fonts.py`. GNU FreeFont is free software under the GNU General Public
License, version 3 or later, with the font exception (the licence text is in each font's name table); the figures
embed it.

## References

- Vierling-Claassen D, Cardin J A, Moore C I and Jones S R 2010 Computational modeling of distinct neocortical
  oscillations driven by cell-type selective optogenetic drive: separable resonant circuits controlled by
  low-threshold spiking and fast-spiking interneurons *Front. Hum. Neurosci.* **4** 198
- Aberra A S, Peterchev A V and Grill W M 2018 Biophysically realistic neuron models for simulation of cortical
  stimulation *J. Neural Eng.* **15** 066023 (doi: 10.1088/1741-2552/aadbb1)
- Wang B, Aberra A S, Grill W M and Peterchev A V 2022 Responses of model cortical neurons to temporal interference
  stimulation and related transcranial alternating current stimulation modalities *J. Neural Eng.* **19** 066047
  (doi: 10.1088/1741-2552/acab30)
- Ramaswamy S et al 2015 The neocortical microcircuit collaboration portal: a resource for rat somatosensory cortex
  *Front. Neural Circuits* **9** 44 (doi: 10.3389/fncir.2015.00044)
- Hay E, Hill S, Schürmann F, Markram H and Segev I 2011 Models of neocortical layer 5b pyramidal cells capturing a
  wide range of dendritic and perisomatic active properties *PLoS Comput. Biol.* **7** e1002107
  (doi: 10.1371/journal.pcbi.1002107)
- Hines M L and Carnevale N T 1997 The NEURON simulation environment *Neural Comput.* **9** 1179–209
  (doi: 10.1162/neco.1997.9.6.1179)
- Lam S K, Pitrou A and Seibert S 2015 Numba: a LLVM-based Python JIT compiler *Proc. 2nd Workshop on the LLVM
  Compiler Infrastructure in HPC (LLVM '15)* pp 1–6 (doi: 10.1145/2833157.2833162)
