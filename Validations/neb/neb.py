"""Nudged elastic band (NEB) with an EquiDTB model.

    python3 neb.py MODEL GUESS_DIR [--outdir DIR] [--fmax F] [--steps N]

GUESS_DIR holds the initial guess of the path, one structure per file. The files
are ordered by the number formed by the last three characters before a
7-character extension, e.g. name_000.extxyz, name_030.extxyz, ..., name_180.extxyz
(a torsion angle). The first and last structures are the end points.

Steps:
  1. all images are centred and rotated onto the first one,
  2. the two end points are optimised (fmax 1e-3 eV/A),
  3. the band is relaxed with ASE's NEBOptimizer (fmax --fmax, default 0.01 eV/A).

Output in DIR (default: current directory):
    pos-<i>.xyz       structure of image i along the converged path
    energy-neb.dat    total energy (eV) of each image, one per line
    dftb.*, ...       DFTB+ files of the last calculation

The DFTB settings are those of EquiDTB26 (EquiDTB26/*/DTB_qcml.model), including
the 3ob hydrogen correction. For an EquiDTB25 model (EquiDTB25/EquiDTB/EquiDTB3.model),
change MODEL_TYPE below to 'EquiDTB3'.
"""
import argparse
import os

import numpy as np
import rmsd
from ase.io import read, write
from ase.mep.neb import NEB, NEBOptimizer
from ase.optimize import BFGS

from equidtb import EquiDTB

# Model the DFTB settings belong to: 'EquiDTB26', or 'EquiDTB3' / 'EquiDTB1' (EquiDTB25)
MODEL_TYPE = 'EquiDTB26'
# DFTB+ keywords added to, or overriding, the defaults of MODEL_TYPE
DFTB_KWARGS = dict(Hamiltonian_MaxSCCIterations=2000)


def get_ordered_molecules(path_to_folder):
    names = os.listdir(path_to_folder)
    angles = np.array([float(name[:-7][-3:]) for name in names])
    order = np.argsort(angles)
    images = [read(os.path.join(path_to_folder, names[i])) for i in order]
    return images, angles[order]


p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
p.add_argument("model", help="EquiDTB model file, e.g. EquiDTB26/4M/DTB_qcml.model")
p.add_argument("guess_dir", help="directory with the initial guess of the path, one file per image")
p.add_argument("--outdir", default=".", help="where the output is written (default: .)")
p.add_argument("--fmax", type=float, default=0.01,
               help="NEB convergence criterion, eV/A (default 0.01)")
p.add_argument("--steps", type=int, default=4000, help="maximum NEB steps (default 4000)")
args = p.parse_args()

# one calculator for all images: the images are evaluated one after the other, and
# the MACE model is loaded only once
calc = EquiDTB(MODEL_TYPE, model_path=args.model, directory=args.outdir, **DFTB_KWARGS)

images, angles = get_ordered_molecules(args.guess_dir)

# centre all images and rotate them onto the first one
pos_ref = images[0].get_positions()
for image in images:
    pos = image.get_positions()
    pos = pos - rmsd.centroid(pos)
    image.set_positions(pos @ rmsd.quaternion_rotate(pos, pos_ref))

# optimise the end points before the NEB
for i in (0, -1):
    images[i].calc = calc
    BFGS(images[i]).run(fmax=0.001, steps=2000)
    images[i].calc = None          # the end points are fixed during the NEB

for image in images[1:-1]:
    image.calc = calc

neb = NEB(images, remove_rotation_and_translation=True, allow_shared_calculator=True)
NEBOptimizer(neb).run(fmax=args.fmax, steps=args.steps)

# energies along the converged path
os.makedirs(args.outdir, exist_ok=True)
with open(os.path.join(args.outdir, "energy-neb.dat"), "w") as f:
    for i, image in enumerate(images):
        image.calc = calc
        f.write(f"{image.get_potential_energy():>24}\n")
        write(os.path.join(args.outdir, f"pos-{i}.xyz"), image, format="xyz")
