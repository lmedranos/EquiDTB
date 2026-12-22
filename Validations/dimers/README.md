To compute the interaction energies and atomic forces of S66x8 molecular dimers with the EquiDTB models, use the following command line.

```bash
python3 efor_dimer.py /path/to/EquiDTB/EquiDTB26/4M/DTB_qcml.model --outdir s66x8_run
```
For each of the 528 S66x8 systems, the dimer and its two monomers are computed. The output, in
`--outdir` (default: the current directory), is:

- `output-s66x8-tot.dat`, `output-s66x8-mono1.dat`, `output-s66x8-mono2.dat`: name, DFTB
  energy, MACE $\Delta_{\rm TB}$ energy and total energy (eV) of the dimer and the two monomers.
- `output-s66x8-Eint.dat`: name and interaction energy, E(dimer) − E(monomer 1) − E(monomer 2) (eV).
- `<name>.xyz`, `<name>-mono1.xyz`, `<name>-mono2.xyz`: structures with their total energy and
  forces (extended xyz).

Use `--names` to compute only some systems, e.g. `--names Water-Water_1.00 Water-MeOH_1.00`.

The script uses the `EquiDTB` calculator from the `equidtb` package (see the main README). The
DFTB part uses the EquiDTB26 settings: DFTB3 with the 3ob hydrogen correction (damping exponent
4.05), without pairwise repulsion, plus MBD, with the DFTB+ default SCC tolerance (1E-5). For an
EquiDTB25 model (`EquiDTB3.model`), set `MODEL_TYPE = 'EquiDTB3'` at the top of `efor_dimer.py`.
The script imports the `s66x8.py` and `s66x8_data.py` helper modules that sit beside it, and can
be run from any directory.
