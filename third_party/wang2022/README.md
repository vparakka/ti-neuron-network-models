# Wang et al. 2022: code and cells (manual download)

The axon arbor is built with the NEURON code of Wang et al. (2022), which derives from that of Aberra et al. (2018).
The data set cannot be fetched by a script (its repository page needs a browser), so download it by hand:

1. Open doi:10.7924/r4n87d05r (Duke Research Data Repository) in a browser.
2. Download `nrn.zip` (15,099,169 bytes) into this folder, `third_party/wang2022/`.
3. Check it: `sha1sum nrn.zip` must print `b1430beef6a2b8ea61d45161caa22e244842b9d4`.

`arbor/setup_arbor.sh` unzips it into `third_party/wang2022/nrn/` and uses, unchanged, the hoc files
`cell_chooser.hoc`, `defvars.hoc`, `edit_morphology.hoc`, `interp_coordinates.hoc` and `myelin_biophysics.hoc`,
the mechanism `Mod_files/xtra.mod`, and the cells `L5_TTPC2_cADpyr232_1` and `L23_PC_cADpyr229_1`.
The other files of the data set (`Data.zip`, `mat.zip`) are not needed.

Cite: Wang B, Aberra AS, Grill WM, Peterchev AV (2022). The files are not part of this repository;
see `THIRD_PARTY.md` for their terms.
