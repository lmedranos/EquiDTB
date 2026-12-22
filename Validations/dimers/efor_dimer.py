"""Energies, forces and interaction energies of the S66x8 dimers with an EquiDTB model.

    python3 efor_dimer.py MODEL [--outdir DIR] [--names NAME [NAME ...]]

For every S66x8 system (528 dimers: 66 complexes at 8 separations) the dimer and
its two monomers are computed with the EquiDTB calculator.

Output in DIR (default: current directory):
    output-s66x8-tot.dat     name, DFTB energy, MACE Delta_TB energy, total energy (eV), dimer
    output-s66x8-mono1.dat   the same for monomer 1
    output-s66x8-mono2.dat   the same for monomer 2
    output-s66x8-Eint.dat    name, interaction energy E(dimer) - E(mono1) - E(mono2) (eV)
    <name>.xyz, <name>-mono1.xyz, <name>-mono2.xyz
                             structures with total energy and forces (extended xyz)
    dftb.*, ...              DFTB+ files of the last calculation

The DFTB settings are those of EquiDTB26 (EquiDTB26/*/DTB_qcml.model), including
the 3ob hydrogen correction. For an EquiDTB25 model (EquiDTB25/EquiDTB/EquiDTB3.model),
change MODEL_TYPE below to 'EquiDTB3'.
"""
import argparse
import os
import sys

from ase import Atoms
from ase.io.extxyz import write_extxyz

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from s66x8 import s66x8  # noqa: E402  (local module, next to this script)

from equidtb import EquiDTB  # noqa: E402

# Model the DFTB settings belong to: 'EquiDTB26', or 'EquiDTB3' / 'EquiDTB1' (EquiDTB25)
MODEL_TYPE = 'EquiDTB26'
# DFTB+ keywords added to, or overriding, the defaults of MODEL_TYPE.
# 1E-5 is the DFTB+ default, used by the earlier version of this script.
DFTB_KWARGS = dict(Hamiltonian_SCCTolerance='1E-5')

p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
p.add_argument("model", help="EquiDTB model file, e.g. EquiDTB26/4M/DTB_qcml.model")
p.add_argument("--outdir", default=".", help="where the output is written (default: .)")
p.add_argument("--names", nargs="+", metavar="NAME",
               help="compute only these S66x8 systems (default: all 528)")
args = p.parse_args()

os.makedirs(args.outdir, exist_ok=True)
calc = EquiDTB(MODEL_TYPE, model_path=args.model, directory=args.outdir, **DFTB_KWARGS)


def compute(atoms, xyz_file):
    """EquiDTB energy and forces; writes an extended xyz file. Returns (E_dftb, E_ml, E_total)."""
    atoms.calc = calc
    energy, forces = atoms.get_potential_energy(), atoms.get_forces()
    out = Atoms(atoms.get_atomic_numbers(), atoms.get_positions())
    out.info['energy'] = energy
    out.arrays['forces'] = forces
    write_extxyz(os.path.join(args.outdir, xyz_file), out)
    return calc.results['energy_dftb'], calc.results['energy_ml'], energy


names = args.names or s66x8.get_names()
files = {k: open(os.path.join(args.outdir, f"output-s66x8-{k}.dat"), "w")
         for k in ("tot", "mono1", "mono2", "Eint")}
for name in names:
    e_dim = compute(s66x8.create_s66x8_system(name), f"{name}.xyz")
    e_mon1 = compute(s66x8.create_s66x8_monomer1(name), f"{name}-mono1.xyz")
    e_mon2 = compute(s66x8.create_s66x8_monomer2(name), f"{name}-mono2.xyz")
    for key, (e_dftb, e_ml, e_tot) in zip(("tot", "mono1", "mono2"), (e_dim, e_mon1, e_mon2)):
        files[key].write(f"{name:>30}{e_dftb:>24}{e_ml:>24}{e_tot:>24}\n")
    files["Eint"].write(f"{name:>30}{e_dim[2] - e_mon1[2] - e_mon2[2]:>24}\n")
    for f in files.values():
        f.flush()
for f in files.values():
    f.close()
