We investigated the dynamics of four large and flexible molecules: alanine dipeptide, paracetamol, zaprinast, and the ligand 2Q5k. Molecular dynamics (MD) simulations were performed at 300 K for 100 ps, and the resulting trajectories are available in the ZENODO repository associated with this work. For a deeper analysis, 200 representative conformations were selected, and DFT calculations were carried out at the PBE0+MBD level. These results are provided in this directory.

To run MD simulations with the EquiDTB models, use the following command line.

```bash
python3 mdrun.py /path/to/EquiDTB/EquiDTB26/4M/DTB_qcml.model /path_to_xyz_files/ --ensemble nvt --steps 200000 --outdir md_runs
```
Each molecule `/path_to_xyz_files/<name>.xyz` is first optimised (skip this with `--no-optimize` to
start from the geometry in the `.xyz` file), given Maxwell-Boltzmann velocities
at `--temperature` (300 K by default), and then simulated with a 0.5 fs time step in one of two
ensembles, chosen with `--ensemble`:

- `nvt` (default): Langevin thermostat at `--temperature`, with friction `--friction`.
- `nve`: velocity Verlet (constant energy). The centre-of-mass motion and overall rotation are
  removed from the initial velocities.

`--steps` is the total number of MD steps per
molecule: 200000 steps = 100 ps, as in the paper; the default is 40000 steps (20 ps). The results
are written to `md_runs/<name>/` (`traj-md.traj`, `md.log`, `opt-mol.xyz`, and `traj-md.xyz` once
the run is complete). `mdrun.py` is a command-line wrapper around `dtb_md` from the `equidtb` package (see the main
README), run for every molecule in the folder. The DFTB part uses the EquiDTB26 settings: DFTB3
with the 3ob hydrogen correction (damping exponent 4.05), without pairwise repulsion, plus MBD.
For an EquiDTB25 model (`EquiDTB3.model`), set `MODEL_TYPE = 'EquiDTB3'` at the top of `mdrun.py`.
Run `python3 mdrun.py -h` for the other options (temperature, time step,
friction, output interval).

**Restarting.** Long runs usually do not fit in a single job. Simply run the same command again:
if `md_runs/<name>/traj-md.traj` exists, the simulation continues from its last frame (positions
and velocities), and the trajectory, log and simulation time continue where they stopped.
Molecules that have already reached `--steps` are skipped, and a finished run can be extended by
raising `--steps`. If a job is killed (e.g. when it reaches the wall-time limit), at most 3 steps
(the output interval minus one) are lost. The MD settings of the first run are stored in
`md_settings.json` (including the ensemble) and reused on restart.
