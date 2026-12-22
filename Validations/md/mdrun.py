"""MD with an EquiDTB model (NVT or NVE), restartable from the last trajectory frame.

    python3 mdrun.py MODEL XYZ_DIR [--ensemble nvt|nve] [--steps N] [--outdir DIR] [...]

A command-line wrapper around equidtb.dtb_md, run for every molecule in XYZ_DIR.

Ensembles:
    nvt (default)  Langevin thermostat at --temperature, with --friction
    nve            velocity Verlet; --temperature only sets the initial velocities

The DFTB settings are those of EquiDTB26 (EquiDTB26/*/DTB_qcml.model), including
the 3ob hydrogen correction. For an EquiDTB25 model (EquiDTB25/EquiDTB/EquiDTB3.model),
change MODEL_TYPE below to 'EquiDTB3'.

Each molecule XYZ_DIR/<name>.xyz gets its own folder DIR/<name>/ with
    opt-mol.traj, opt-mol.xyz   geometry optimisation (fresh start, unless --no-optimize)
    traj-md.traj                MD trajectory (positions, momenta, energies, forces)
    md.log                      MD log (time, energies, temperature)
    md_settings.json            MD settings, reused on restart
    traj-md.xyz                 written once the requested number of steps is reached
    dftb.*, dftb_in.hsd, ...    DFTB+ files of the last calculation

Restart: run the same command again. If DIR/<name>/traj-md.traj exists, the
simulation continues from its last frame (positions and velocities), with the
step counter, simulation time, trajectory and log continuing where they stopped.
Molecules that already reached --steps are skipped. Raise --steps to extend a
finished run. If a job is killed (e.g. by the wall-time limit), at most
loginterval-1 steps are lost.

The Langevin thermostat is stochastic, so a restarted NVT run is statistically
equivalent to, but not bit-identical with, an uninterrupted one. NVE runs are
deterministic and continue exactly.
"""
import argparse
import os

from ase.io import read

from equidtb import EquiDTB, dtb_md

# Model the DFTB settings belong to: 'EquiDTB26', or 'EquiDTB3' / 'EquiDTB1' (EquiDTB25)
MODEL_TYPE = 'EquiDTB26'
# DFTB+ keywords added to, or overriding, the defaults of MODEL_TYPE
DFTB_KWARGS = dict(Hamiltonian_SCCTolerance='1E-5',
                   Hamiltonian_MaxSCCIterations=2000)

p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
p.add_argument("model", help="EquiDTB model file, e.g. EquiDTB26/4M/DTB_qcml.model")
p.add_argument("xyz_dir", help="directory with one .xyz file per molecule")
p.add_argument("--steps", type=int, default=40000,
               help="total number of MD steps per molecule (default 40000 = 20 ps at 0.5 fs)")
p.add_argument("--outdir", default=".", help="where the per-molecule folders are created")
# The settings below are used for a fresh start; on restart the stored ones are used
# (None = not given on the command line: default for a fresh start, no warning on restart).
p.add_argument("--optimize", action=argparse.BooleanOptionalAction, default=None,
               help="optimise the initial geometry before the MD (default); --no-optimize "
                    "starts the MD from the geometry in the .xyz file (fresh start only)")
p.add_argument("--ensemble", choices=("nvt", "nve"),
               help="nvt: Langevin thermostat (default); nve: velocity Verlet (fresh start only)")
p.add_argument("--temperature", type=float,
               help="K, default 300; thermostat temperature (NVT) or initial velocities (NVE) "
                    "(fresh start only)")
p.add_argument("--timestep", type=float, help="fs, default 0.5 (fresh start only)")
p.add_argument("--friction", type=float,
               help="Langevin friction, ASE units, default 2e-3; NVT only (fresh start only)")
p.add_argument("--loginterval", type=int,
               help="write trajectory/log every N steps, default 4 (fresh start only)")
args = p.parse_args()

calc = EquiDTB(MODEL_TYPE, model_path=args.model, **DFTB_KWARGS)

for fname in sorted(f for f in os.listdir(args.xyz_dir) if f.endswith(".xyz")):
    workdir = os.path.join(args.outdir, fname[:-4])
    calc.directory = workdir          # DFTB+ files go to the molecule's folder
    atoms = read(os.path.join(args.xyz_dir, fname))
    atoms.calc = calc
    dtb_md(atoms, steps=args.steps, directory=workdir,
           optimize=args.optimize, ensemble=args.ensemble,
           temperature=args.temperature, timestep=args.timestep,
           friction=args.friction, loginterval=args.loginterval,
           verbose=True)
