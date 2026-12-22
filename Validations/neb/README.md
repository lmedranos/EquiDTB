
To run an NEB simulations with the EquiDTB models, use the following command line.

```shell script
python3 neb.py /path/to/EquiDTB/EquiDTB26/4M/DTB_qcml.model /path_to_guess_traj/ --outdir neb_run
```

`/path_to_guess_traj/` holds the initial guess of the path, one structure per file, named so that
the three characters before a 7-character extension give their order, e.g. `name_000.extxyz`,
`name_030.extxyz`, ..., `name_180.extxyz`. The images are aligned, the two end points are
optimised, and the band is relaxed with ASE's `NEBOptimizer`. The structures along the converged
path are written to `pos-<i>.xyz` and their energies (eV) to `energy-neb.dat`, in `--outdir`
(default: the current directory). Run `python3 neb.py -h` for the options (`--fmax`, `--steps`).

The script uses the `EquiDTB` calculator from the `equidtb` package (see the main README), shared
by all images. The DFTB part uses the EquiDTB26 settings: DFTB3 with the 3ob hydrogen correction
(damping exponent 4.05), without pairwise repulsion, plus MBD. For an EquiDTB25 model
(`EquiDTB3.model`), set `MODEL_TYPE = 'EquiDTB3'` at the top of `neb.py`.
