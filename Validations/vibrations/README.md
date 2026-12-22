To compute the vibrational modes of molecules with the EquiDTB models, use the following command line.

```bash
python3 vibs.py /path/to/EquiDTB/EquiDTB26/4M/DTB_qcml.model /path_to_xyz_files/ /output_dir/
```

`vibs.py` is a command-line wrapper around `dtb_vibs` from the `equidtb` package (see the main
README), run for every molecule `/path_to_xyz_files/<name>.xyz`. Each molecule is optimised
tightly (`fmax` 1e-4 eV/Å) and its harmonic modes are computed by finite differences
(displacement 0.01 Å, 4 points per coordinate). The results are written to `/output_dir/<name>/`:
`opt-<name>.xyz` (optimised geometry), `modes-<name>.dat` (name and total energy in eV, then one
line per mode with its energy in eV and frequency in cm⁻¹, real and imaginary parts) and `vib.xyz`
(normal modes for visualisation). Molecules that already have a `modes-<name>.dat` file are
skipped. Run `python3 vibs.py -h` for the options (`--no-optimize`, `--fmax`, `--delta`, `--nfree`).

The DFTB part uses the EquiDTB26 settings: DFTB3 with the 3ob hydrogen correction (damping
exponent 4.05), without pairwise repulsion, plus MBD. For an EquiDTB25 model (`EquiDTB3.model`),
set `MODEL_TYPE = 'EquiDTB3'` at the top of `vibs.py`.
