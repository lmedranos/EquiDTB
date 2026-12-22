"""Vibrational modes with an EquiDTB model, for every molecule in a folder.

    python3 vibs.py MODEL XYZ_DIR OUTDIR [--no-optimize] [--fmax F] [--delta D] [--nfree N]

A command-line wrapper around equidtb.dtb_vibs. Each molecule XYZ_DIR/<name>.xyz
is optimised tightly (fmax 1e-4 eV/A by default) and its harmonic modes are
computed by finite differences (displacement 0.01 A, 4 points per coordinate).

The DFTB settings are those of EquiDTB26 (EquiDTB26/*/DTB_qcml.model), including
the 3ob hydrogen correction. For an EquiDTB25 model (EquiDTB25/EquiDTB/EquiDTB3.model),
change MODEL_TYPE below to 'EquiDTB3'.

Output in OUTDIR/<name>/:
    opt-mol.traj, opt-mol.log   geometry optimisation (unless --no-optimize)
    opt-<name>.xyz              optimised geometry
    modes-<name>.dat            name and total energy (eV), then one line per mode:
                                energy (eV) and frequency (cm^-1), real and imaginary parts
    vib.xyz                     normal modes for visualisation (Jmol format)
    vib/                        forces of the displaced geometries (cache)
    dftb.*, dftb_in.hsd, ...    DFTB+ files of the last calculation

Molecules that already have modes-<name>.dat are skipped. An interrupted molecule
restarts from its input geometry and reuses the cached displacements.
"""
import argparse
import os
import traceback

from ase.io import read

from equidtb import EquiDTB, dtb_vibs

# Model the DFTB settings belong to: 'EquiDTB26', or 'EquiDTB3' / 'EquiDTB1' (EquiDTB25)
MODEL_TYPE = 'EquiDTB26'
# DFTB+ keywords added to, or overriding, the defaults of MODEL_TYPE
DFTB_KWARGS = dict()

p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
p.add_argument("model", help="EquiDTB model file, e.g. EquiDTB26/4M/DTB_qcml.model")
p.add_argument("xyz_dir", help="directory with one .xyz file per molecule")
p.add_argument("outdir", help="where the per-molecule folders are created")
p.add_argument("--optimize", action=argparse.BooleanOptionalAction, default=True,
               help="optimise the geometry before computing the modes")
p.add_argument("--fmax", type=float, default=1e-4,
               help="force criterion of the optimisation, eV/A (default 1e-4)")
p.add_argument("--delta", type=float, default=0.01,
               help="finite-difference displacement, A (default 0.01)")
p.add_argument("--nfree", type=int, default=4, choices=(2, 4),
               help="points per coordinate in the finite differences (default 4)")
args = p.parse_args()

calc = EquiDTB(MODEL_TYPE, model_path=args.model, **DFTB_KWARGS)

for xyzfile in sorted(f for f in os.listdir(args.xyz_dir) if f.endswith(".xyz")):
    name = xyzfile[:-4]
    workdir = os.path.join(args.outdir, name)
    modes_file = os.path.join(workdir, f"modes-{name}.dat")
    if os.path.exists(modes_file):
        print(f"{name}: {modes_file} exists, skipping")
        continue
    calc.directory = workdir          # DFTB+ files go to the molecule's folder
    atoms = read(os.path.join(args.xyz_dir, xyzfile))
    atoms.calc = calc
    print(f"{name}: {'optimising, then ' if args.optimize else ''}computing vibrational modes")
    try:
        vib = dtb_vibs(atoms, optimize=args.optimize, fmax=args.fmax, delta=args.delta,
                       nfree=args.nfree, directory=workdir, modes_file=modes_file, title=name)
    except Exception:
        # e.g. DFTB+ fails to converge: report and go on with the next molecule
        print(f"|| ERROR for {name}, skipping:\n{traceback.format_exc()}")
        continue
    if args.optimize:
        os.replace(os.path.join(workdir, "opt-mol.xyz"), os.path.join(workdir, f"opt-{name}.xyz"))
    vib.summary()
    vib.write_jmol()
