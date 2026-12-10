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

DFTB+ writes its input and output files to the current working directory.
"""
import os, sys, warnings
from pathlib import Path

for var in ("DFTB_COMMAND", "DFTB_PREFIX"):
    if not os.environ.get(var):
        sys.exit(f"Please set {var} (see the usage notes at the top of this file).")

warnings.filterwarnings("ignore")
from ase.data import s22
from ase.units import kcal, mol
from ase.calculators.mixing import SumCalculator
from mace.calculators import MACECalculator
from equidtb import Dftb

REPO = Path(__file__).resolve().parent.parent
MODEL_25_1 = REPO / "EquiDTB25" / "EquiDTB" / "EquiDTB1.model"
MODEL_25_3 = REPO / "EquiDTB25" / "EquiDTB" / "EquiDTB3.model"
MODEL_26 = REPO / "EquiDTB26" / "4M" / "DTB_qcml.model"

# DFTB3/3ob with the 3ob hydrogen correction
DFTB3 = dict(Hamiltonian_SCC='Yes', Hamiltonian_SCCTolerance='1E-6',
             Hamiltonian_ThirdOrderFull='Yes',
             Hamiltonian_HCorrection_='Damping', Hamiltonian_HCorrection_Exponent=4.05,
             ParserOptions_ParserVersion='13')
MBD = dict(Hamiltonian_Dispersion_='MBD', Hamiltonian_Dispersion_KGrid='1 1 1',
           Hamiltonian_Dispersion_Beta=0.83, Hamiltonian_Dispersion_NOmegaGrid=25,
           Hamiltonian_Dispersion_ReferenceSet='ts')
# EquiDTB baselines: DFTB without pairwise repulsion (the 3ob polynomial
# repulsive potentials are zero), plus MBD dispersion
NOREP = dict(Hamiltonian_PolynomialRepulsive_='',
             Hamiltonian_PolynomialRepulsive_setForAll='{Yes}')
EQUIDTB26 = dict(DFTB3, **MBD, **NOREP)                        # DFTB3 + 3ob H-correction
EQUIDTB3 = {k: v for k, v in EQUIDTB26.items()                 # DFTB3, no H-correction
            if not k.startswith('Hamiltonian_HCorrection')}
EQUIDTB1 = dict(Hamiltonian_SCC='No', **MBD, **NOREP,          # non-SCC DFTB
                ParserOptions_ParserVersion='13')


def mace(model):
    return MACECalculator(model_paths=str(model), device="cpu", default_dtype="float32")


ml_25_1, ml_25_3, ml_26 = mace(MODEL_25_1), mace(MODEL_25_3), mace(MODEL_26)
METHODS = {
    "DFTB3/3ob":            lambda a: Dftb(label="dftb3", atoms=a, **DFTB3),
    "DFTB3/3ob + MBD":      lambda a: Dftb(label="dftb3_mbd", atoms=a, **DFTB3, **MBD),
    "EquiDTB25 (EquiDTB1)": lambda a: SumCalculator([Dftb(label="equidtb1", atoms=a, **EQUIDTB1), ml_25_1]),
    "EquiDTB25 (EquiDTB3)": lambda a: SumCalculator([Dftb(label="equidtb3", atoms=a, **EQUIDTB3), ml_25_3]),
    "EquiDTB26":            lambda a: SumCalculator([Dftb(label="equidtb26", atoms=a, **EQUIDTB26), ml_26]),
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
