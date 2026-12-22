[![paper-link](https://img.shields.io/badge/paper-PCCP-blue.svg?style=flat-square)](https://pubs.rsc.org/cp/article/28/6/3949/920072/Advancing-density-functional-tight-binding-method)
# EquiDTB: Equivariant many-body $\Delta_{\rm TB}$ potentials for molecular simulations

## About
We introduce the EquiDTB framework, which leverages physics-inspired equivariant neural networks to parameterize scalable and transferable many-body $\Delta_{\rm TB}$ potentials, replacing the standard pairwise repulsive potential in the DFTB method. This advancement extends the applicability of our previous ML-corrected DFTB approach [NNrep](https://pubs.acs.org/doi/full/10.1021/acs.jpclett.0c01307) to compute energetic, structural, vibrational, and dynamics properties of larger molecules and non-covalent systems at DFT-PBE0 accuracy supplemented with a many-body dispersion treatment for van der Waals interactions.

<p align="center">
  <img src="images/toc2.png" alt="plot" width="80%"/>
</p>

## EquiDTB models

All models are built with [MACE](https://github.com/ACEsuit/mace) and trained on the difference
between PBE0+MBD and DFTB energies and atomic forces. At run time the model is added to a DFTB+
calculation (3ob parameters, MBD dispersion) through an ASE `SumCalculator`.

| | **EquiDTB25** | **EquiDTB26** (recommended) |
|---|---|---|
| **Reference** | Medrano Sandonas *et al.*, [Phys. Chem. Chem. Phys. **28**, 3949-3962 (2026)](https://pubs.rsc.org/cp/article/28/6/3949/920072/Advancing-density-functional-tight-binding-method) | Hanna *et al.*, [arXiv:2609.16527](https://arxiv.org/abs/2609.16527) (2026) |
| **Training data** | Small organic molecules from [QM7-X](https://www.nature.com/articles/s41597-021-00812-2) neutral, closed-shell molecules with up to 7 non-H atoms (4 to 23 atoms), about 4.1 million conformations | [QCML](https://www.nature.com/articles/s41597-025-04720-7) neutral, closed-shell molecules with up to 8 non-H atoms (2 to 37 atoms), about 5.7 million conformations |
| **Data download** | [Zenodo record 17433999](https://zenodo.org/records/17433999) | [Zenodo record 24957468](https://zenodo.org/records/24957468) |
| **Elements** | H, C, N, O | H, C, N, O, Na, P, S, Cl |
| **Reference level** | PBE0+MBD | PBE0+MBD |
| **Architecture** | MACE | MACE |
| **DFTB baseline** | `EquiDTB3`: DFTB3<br>`EquiDTB1`: non-self-consistent DFTB | DFTB3 |
| **Model files** | `EquiDTB25/EquiDTB/EquiDTB3.model`<br>`EquiDTB25/EquiDTB/EquiDTB1.model` | `EquiDTB26/4M/DTB_qcml.model`<br>(smaller training sets in `EquiDTB26/{500k,1M,2M,3M}/`) |
| **Force MAE, S66x8 dimers** | 0.52 kcal/mol/Å | 0.37 kcal/mol/Å |
| **Force MAE, large flexible molecules (average)** | 0.62 kcal/mol/Å | 0.48 kcal/mol/Å |

## Computing with EquiDTB framework

### Installation

The `environment.yml` file in this repository defines a complete, tested environment
containing MACE, DFTB+ and ASE at the versions used to produce the published results.
Create it with [conda](https://docs.conda.io) or [mamba](https://mamba.readthedocs.io):

```bash
git clone https://github.com/lmedranos/EquiDTB.git
cd EquiDTB

# mamba is considerably faster; `conda env create` works identically
mamba env create -f environment.yml
conda activate equidtb
```

This installs `mace-torch`, `pytorch` (CPU), `ase`, `dftbplus` together with
`dftbplus-tools` (dptools) and `dftbplus-python` (the DFTB+ Python API), the
packages needed by the scripts in `./Validations/`, and this repository itself as the
`equidtb` Python package (in editable mode, so keep the cloned repository in place). For more information regarding
DFTB+ installation, you can visit
[DFTB+ Recipes](https://dftbplus-recipes.readthedocs.io/en/latest/introduction.html).

> **Note1**: Use the DFTB+ calculator from the `equidtb` package, `from equidtb import Dftb`,
> rather than `ase.calculators.dftb.Dftb`. It is ASE's calculator, unmodified, except that
> for DFTB3 (`Hamiltonian_ThirdOrderFull = 'Yes'`) it fills in the reference Hubbard
> derivatives of the 3ob set for every element, so they need not be given by hand.
> No files have to be copied into the `ASE` package.

> **Note2**: The scripts in `./Validations/` import helper modules that sit beside them
> (e.g. `s66x8.py` and `s66x8_data.py` in `dimers/`), so run each one from its own
> directory rather than from the repository root.

The environment ships a serial (`nompi`) DFTB+ build, so `DFTB_COMMAND` is simply
`$CONDA_PREFIX/bin/dftb+`; see [Setting up DFTB+ ASE calculator](#setting-up-dftb-ase-calculator)
below. To use the MPI-parallel build instead, replace the `dftbplus` line in
`environment.yml` with `dftbplus=24.1=mpi_openmpi_*`.

<details>
<summary>Installing manually, without the environment file</summary>

If you prefer to add EquiDTB to an existing environment, install MACE following the
instructions in [MACE GitHub](https://github.com/ACEsuit/mace?tab=readme-ov-file#installation),
then add DFTB+ and ASE:

```bash
pip install --upgrade pip
pip install mace-torch

mamba install 'dftbplus=*=nompi_*' dftbplus-tools dftbplus-python
mamba install conda-forge::ase

# from the repository root: installs the `equidtb` package
pip install -e .
```

ASE 3.23 or newer is required. If you encounter any conflicts after installing these
packages, you can check the exact package versions in the `environment.yml` file.

</details>

### Setting up DFTB+ ASE calculator
EquiDTB25 models cover H, C, N and O; EquiDTB26 models also cover Na, P, S and Cl. The models are used with the 3ob Slater-Koster parameter set. For convenience, a copy of the
3ob-3-1 release (v3.1.0, from [dftbparams/3ob](https://github.com/dftbparams/3ob)) is included in
[slako/3ob-3-1/](slako/3ob-3-1/). It is distributed under the CC BY-SA 4.0 license (see its
`LICENSE` and `README` files), and publications using it must cite the 3ob references listed in
[slako/3ob-3-1/README](slako/3ob-3-1/README). You must also add the following environment variables to your shell (e.g., in .bashrc, .zshrc, or your job script), replacing the placeholder paths with your own installation paths:
```bash
# Path to your DFTB+ executable.
# Serial (nompi) build, as installed by environment.yml:
export DFTB_COMMAND="$CONDA_PREFIX/bin/dftb+"
# ... or, for an MPI-enabled build:
# export DFTB_COMMAND='mpiexec -n 1 /path/to/dftb+/bin/dftb+'
# Path to the Slater-Koster parameter set (the copy shipped in this repository; keep the trailing slash)
export DFTB_PREFIX='/path/to/EquiDTB/slako/3ob-3-1/'
# Set number of OpenMP threads (must be 1 if running under MPI)
export OMP_NUM_THREADS=1
```

### EquiDTB calculator
The `equidtb` package provides an ASE calculator, `EquiDTB`, that combines DFTB+ with an EquiDTB
model. It loads the model file shipped with this repository together with the DFTB settings that
model was trained with, so the two always match. It uses the Slater-Koster files in `$DFTB_PREFIX`,
or the copy in `slako/3ob-3-1/` if that variable is not set. The package also has helper functions
for geometry optimisation, molecular dynamics and vibrational modes.
```python
from ase.io import read
from equidtb import EquiDTB, dtb_opt, dtb_md, dtb_vibs

atoms = read("xyz_file.xyz")
atoms.calc = EquiDTB()                      # EquiDTB26 (4M); DFTB+ files go to the current directory
# atoms.calc = EquiDTB("EquiDTB26", size="1M", directory="dftb_run")
# atoms.calc = EquiDTB("EquiDTB3")          # EquiDTB25 models: "EquiDTB3" or "EquiDTB1"

energy = atoms.get_potential_energy()       # eV, DFTB + MACE
forces = atoms.get_forces()                 # eV/A
charges = atoms.get_charges()               # Mulliken charges from DFTB+
parts = atoms.calc.results["energy_dftb"], atoms.calc.results["energy_ml"]

# geometry optimisation (BFGS, in place)
dtb_opt(atoms, fmax=1e-3)

# molecular dynamics: same options and restart behaviour as Validations/md/mdrun.py
dtb_md(atoms, steps=40000, directory="md_run", ensemble="nvt",   # or "nve"
       temperature=300, timestep=0.5, friction=2e-3, loginterval=4, optimize=True)

# vibrational modes (tight optimisation, then finite differences as in Validations/vibrations/vibs.py)
vib = dtb_vibs(atoms, directory="vib_run", modes_file="vib_run/modes.dat")
vib.summary()
```
Calling `dtb_md` again with the same `directory` continues the simulation from the last frame
of `md_run/traj-md.traj`; raise `steps` to extend a finished run. Extra DFTB+ keywords can be
passed to `EquiDTB` in ASE style, e.g. `EquiDTB(Hamiltonian_MaxSCCIterations=2000)`. The section
below shows the same single point calculation set up by hand.

### Single point calculation 
This is a simple python script that combines the `EquiDTB26` model with the DFTB3 electronic
components. The pairwise repulsion is switched off (the 3ob polynomial repulsive potentials are
zero), since the model replaces it. We have also included the flags for many-body dispersion
interactions; however, you can remove them if they are not required for your calculations.
```python
from ase.io import read
from equidtb import Dftb
import ase.calculators.mixing

# Load MACE calculator
from mace.calculators import MACECalculator
MLcalc = MACECalculator(model_paths="/path/to/EquiDTB/EquiDTB26/4M/DTB_qcml.model", device='cpu', default_dtype="float32")

# Read structure file
atoms = read("xyz_file.xyz")

# Load DFTB3 calculator with MBD
DFTBcalc = Dftb(label='current_dftb',
                atoms=atoms,
                Hamiltonian_SCC = 'Yes',
                Hamiltonian_SCCTolerance = '1E-6',
                Hamiltonian_ThirdOrderFull = 'Yes',
                Hamiltonian_HCorrection_ = 'Damping',
                Hamiltonian_HCorrection_Exponent = 4.05,
                Hamiltonian_PolynomialRepulsive_ = '',
                Hamiltonian_PolynomialRepulsive_setForAll = '{Yes}',
                Hamiltonian_Dispersion_ = 'MBD',
                Hamiltonian_Dispersion_KGrid = '1 1 1',
                Hamiltonian_Dispersion_Beta = 0.83, 
                Hamiltonian_Dispersion_NOmegaGrid = 25,
                Hamiltonian_Dispersion_ReferenceSet = 'ts',
                ParserOptions_ParserVersion = '13')

# Mixing calculators
QMMLcalc =  ase.calculators.mixing.SumCalculator([DFTBcalc,MLcalc])

atoms.calc = QMMLcalc

energy = atoms.get_total_energy()
forces = atoms.get_forces()

print('Energy and forces in ASE')
print('Energy = ', energy)
print('Forces = ', forces)
```
To use the EquiDTB25 models instead, change the model path and the DFTB settings:

- **`EquiDTB3`** (`EquiDTB25/EquiDTB/EquiDTB3.model`): use the same calculator as above without the
  two `Hamiltonian_HCorrection` lines.
- **`EquiDTB1`** (`EquiDTB25/EquiDTB/EquiDTB1.model`): use non-self-consistent DFTB,
```python
DFTBcalc = Dftb(label='current_dftb',
                atoms=atoms,
                Hamiltonian_SCC = 'No',
                Hamiltonian_PolynomialRepulsive_ = '',
                Hamiltonian_PolynomialRepulsive_setForAll = '{Yes}',
                Hamiltonian_Dispersion_ = 'MBD',
                Hamiltonian_Dispersion_KGrid = '1 1 1',
                Hamiltonian_Dispersion_Beta = 0.83,
                Hamiltonian_Dispersion_NOmegaGrid = 25,
                Hamiltonian_Dispersion_ReferenceSet = 'ts',
                ParserOptions_ParserVersion = '13')
```

### Example: adenine-thymine base pair
`examples/adenine_thymine.py` is a complete, runnable version of the above, applied to a case where
standard DFTB fails: the hydrogen-bonded adenine-thymine Watson-Crick pair from the
[S22 benchmark](https://doi.org/10.1039/B600027D). It computes the interaction energy with plain
DFTB3/3ob, DFTB3/3ob + MBD (the same dispersion used by the EquiDTB models), the two EquiDTB25
models (`EquiDTB1` and `EquiDTB3`) and `EquiDTB26`, and compares them with the CCSD(T) reference.
Plain DFTB3 recovers only about half of the binding energy, and adding dispersion alone does not
close the gap. The EquiDTB25 models reduce the error to about 1.6 kcal/mol, and EquiDTB26 agrees
with CCSD(T) to within 0.1 kcal/mol. It takes a few seconds and is also a quick way to check your
installation. With the environment variables from
[Setting up DFTB+ ASE calculator](#setting-up-dftb-ase-calculator) exported, run
```bash
python examples/adenine_thymine.py
```
DFTB+ writes its input and output files to the current working directory. The output should be
```
== adenine-thymine Watson-Crick pair (30 atoms, S22 geometry) ==
interaction energy E(A-T) - E(A) - E(T), kcal/mol

DFTB3/3ob            :   -8.89   (error  +7.85)
DFTB3/3ob + MBD      :  -11.55   (error  +5.19)
EquiDTB25 (EquiDTB1) :  -15.14   (error  +1.60)
EquiDTB25 (EquiDTB3) :  -15.06   (error  +1.68)
EquiDTB26            :  -16.70   (error  +0.04)
CCSD(T) reference    :  -16.74
```
MACE may first print a line saying that cuequivariance is not available; this is harmless
on CPU. Small differences in the last digits are expected across machines.

### Validation benchmarks
We have considered several challenging calculations to validate the performance of the EquiDTB models. Among them,

- `S66x8 molecular dimers`: Calculation of interaction energy and atomic forces.
- `Nudged elastic band (NEB) calculations`: Determination of the minimum energy path between conformers of large molecules.
- `Molecular dynamics simulations`: Conformational sampling at constant temperature of flexible molecules.
- `Vibrational properties`: Computation of vibrational frequencies of amino acids.
- `Energetic ranking`: Predicting energetic ranking and atomic forces of [Aquamarine](https://www.nature.com/articles/s41597-024-03521-8) molecules.

Reference data were computed using PBE0+MBD level, as implemented in the [FHI-aims code](https://fhi-aims.org). Python scripts and reference data to perform these validations can be found in the `./Validations/` folder.

## Citation
If you use parts of the code please cite the EquiDTB25 paper, and the QALPA paper if you use the
EquiDTB26 models:
```
@Article{equidtb,
author ="Medrano Sandonas, Leonardo and Puleva, Mirela and Erarslan, Zekiye and Parra Payano, Ricardo and Stöhr, Martin and Cuniberti, Gianaurelio and Tkatchenko, Alexandre",
title  ="Advancing density functional tight-binding method for large organic molecules through equivariant neural networks",
journal  ="Phys. Chem. Chem. Phys.",
year  ="2026",
volume  ="28",
pages  ="3949-3962",
publisher  ="The Royal Society of Chemistry",
doi  ="10.1039/D6CP00038J",
url  ="http://dx.doi.org/10.1039/D6CP00038J",
}

@misc{qalpa,
author = {Hanna, Michael and Cremer, Julian and Erarslan, Zekiye and Medrano Sandonas, Leonardo},
title = {{QALPA}: Property-guided diffusion modeling for efficient exploration of chemical spaces of flexible molecules},
year = {2026},
eprint = {2609.16527},
archivePrefix = {arXiv},
primaryClass = {physics.chem-ph},
url = {https://arxiv.org/abs/2609.16527},
}

@article{stoehr20,
author = {Stöhr, Martin and Medrano Sandonas, Leonardo and Tkatchenko, Alexandre},
title = {Accurate Many-Body Repulsive Potentials for Density-Functional Tight Binding from Deep Tensor Neural Networks},
journal = {The Journal of Physical Chemistry Letters},
volume = {11},
number = {16},
pages = {6835-6843},
year = {2020},
doi = {10.1021/acs.jpclett.0c01307},
}
```
