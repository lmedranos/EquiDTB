"""EquiDTB example: adenine-thymine Watson-Crick base pair.

Interaction energy of the hydrogen-bonded A-T pair (S22 geometry, CCSD(T) reference
from Jurecka et al., PCCP 8, 1985 (2006)), computed with

  * plain DFTB3/3ob,
  * DFTB3/3ob + MBD dispersion (the same dispersion EquiDTB26 uses),
  * EquiDTB25: EquiDTB1 (non-SCC DFTB baseline) and EquiDTB3 (DFTB3 baseline),
  * EquiDTB26 (DFTB3 without pairwise repulsion + MBD + MACE Delta_TB model, EquiDTB26/4M).

Standard DFTB3 recovers only about half of the binding energy, and adding dispersion
alone does not close the gap: the many-body Delta_TB potential does.

Usage (with the `equidtb` environment active):

    export DFTB_COMMAND="$CONDA_PREFIX/bin/dftb+"
    export DFTB_PREFIX=/path/to/EquiDTB/slako/3ob-3-1/   # 3ob set shipped with the repo
    export OMP_NUM_THREADS=1
    python examples/adenine_thymine.py

DFTB+ writes its input and output files to the current working directory (plain
DFTB3) and to the equidtb1/, equidtb3/ and equidtb26/ folders (EquiDTB models).
"""
import os, sys, warnings

for var in ("DFTB_COMMAND", "DFTB_PREFIX"):
    if not os.environ.get(var):
        sys.exit(f"Please set {var} (see the usage notes at the top of this file).")

warnings.filterwarnings("ignore")
from ase.data import s22
from ase.units import kcal, mol
from equidtb import Dftb, EquiDTB

# Plain DFTB3/3ob reference calculations, set up by hand
DFTB3 = dict(Hamiltonian_SCC='Yes', Hamiltonian_SCCTolerance='1E-6',
             Hamiltonian_ThirdOrderFull='Yes',
             Hamiltonian_HCorrection_='Damping', Hamiltonian_HCorrection_Exponent=4.05,
             ParserOptions_ParserVersion='13')
MBD = dict(Hamiltonian_Dispersion_='MBD', Hamiltonian_Dispersion_KGrid='1 1 1',
           Hamiltonian_Dispersion_Beta=0.83, Hamiltonian_Dispersion_NOmegaGrid=25,
           Hamiltonian_Dispersion_ReferenceSet='ts')

# EquiDTB models: the EquiDTB calculator loads each model with the DFTB settings it
# was trained with (no pairwise repulsion, MBD, and the model's DFTB baseline)
equidtb1 = EquiDTB("EquiDTB1", directory="equidtb1")      # EquiDTB25, non-SCC DFTB baseline
equidtb3 = EquiDTB("EquiDTB3", directory="equidtb3")      # EquiDTB25, DFTB3 baseline
equidtb26 = EquiDTB("EquiDTB26", directory="equidtb26")   # EquiDTB26 (4M), DFTB3 + H-correction

METHODS = {
    "DFTB3/3ob":            lambda a: Dftb(label="dftb3", atoms=a, **DFTB3),
    "DFTB3/3ob + MBD":      lambda a: Dftb(label="dftb3_mbd", atoms=a, **DFTB3, **MBD),
    "EquiDTB25 (EquiDTB1)": lambda a: equidtb1,
    "EquiDTB25 (EquiDTB3)": lambda a: equidtb3,
    "EquiDTB26":            lambda a: equidtb26,
}


def energy(atoms, method):
    atoms = atoms.copy()
    atoms.calc = METHODS[method](atoms)
    return atoms.get_potential_energy()


name = "Adenine-thymine_Watson-Crick_complex"
dimer = s22.create_s22_system(name)
n = s22.get_number_of_dimer_atoms(name)[0]
adenine, thymine = dimer[:n], dimer[n:]
to_kcal = mol / kcal
ref = s22.get_interaction_energy_s22(name) * to_kcal

print(f"== adenine-thymine Watson-Crick pair ({len(dimer)} atoms, S22 geometry) ==")
print("interaction energy E(A-T) - E(A) - E(T), kcal/mol\n")
for method in METHODS:
    e_int = (energy(dimer, method) - energy(adenine, method) - energy(thymine, method)) * to_kcal
    print(f"{method:21s}: {e_int:7.2f}   (error {e_int - ref:+6.2f})")
print(f"{'CCSD(T) reference':21s}: {ref:7.2f}")
