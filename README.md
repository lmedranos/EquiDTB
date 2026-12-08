[![paper-link](https://img.shields.io/badge/preprint-ChemRxiv-red.svg?style=flat-squar)](https://chemrxiv.org/engage/chemrxiv/article-details/68095e1d927d1c2e667c750a)
# EquiDTB: Equivariant many-body $\Delta_{\rm TB}$ potentials for molecular simulations

## About
We introduce the EquiDTB framework, which leverages physics-inspired equivariant neural networks to parameterize scalable and transferable many-body $\Delta_{\rm TB}$ potentials, replacing the standard pairwise repulsive potential in the DFTB method. This advancement extends the applicability of our previous ML-corrected DFTB approach [NNrep](https://pubs.acs.org/doi/full/10.1021/acs.jpclett.0c01307) to compute energetic, structural, vibrational, and dynamics properties of larger molecules and non-covalent systems at DFT-PBE0 accuracy supplemented with a many-body dispersion treatment for van der Waals interactions.

<p align="center">
  <img src="images/toc2.png" alt="plot" width="80%"/>
</p>

## QM datasets

The quantum-mechanical property data used to train the EquiDTB models can be downloaded from the ZENODO repository https://zenodo.org/records/17433999.

## EquiDTB models

- EquiDTB25: trained on small molecules from QM7-X dataset.
- EquiDTB26: trained on small molecules from QCML dataset.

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
`dftbplus-tools` (dptools) and `dftbplus-python` (the DFTB+ Python API), and the
packages needed by the scripts in `./Validations/`. For more information regarding
DFTB+ installation, you can visit
[DFTB+ Recipes](https://dftbplus-recipes.readthedocs.io/en/latest/introduction.html).

Two files then have to be copied into the activated environment:

> **Note1**: It is necessary to replace the `dftb.py` file from the **calculators** directory in the `ASE` package with the one provided in this repository (see `ase_calc_dftb.py`). This modified ASE-DFTB calculator includes the  reference values for Hubbard Derivatives.
```bash
cp ase_calc_dftb.py "$CONDA_PREFIX"/lib/python3.10/site-packages/ase/calculators/dftb.py
```
> **Note2**: To run the S66x8 benchmark in `./Validations/dimers/`, copy the S66x8 wrapper **and** its data module into the **data** directory of the `ASE` package.
```bash
cp Validations/dimers/s66x8.py Validations/dimers/s66x8_data.py \
   "$CONDA_PREFIX"/lib/python3.10/site-packages/ase/data/
```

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
```

The two `cp` steps above are still required. Note that the validation scripts rely on
`ase.neb` and `Atoms.set_calculator()`, which were removed in ASE 3.27, so pin
`ase<=3.26`. If you encounter any conflicts after installing these packages, you can
check the exact package versions in the `environment.yml` file.

</details>

### Setting up DFTB+ ASE calculator
The current version of EquiDTB models consider only C, N, O, and H elements. To run calculations using these models and ASE calculator, you should first download the Slater-Koster parameters corresponding to the 3ob set (visit [dft.org](https://dftb.org/parameters/download.html#)). Moreover, you must add the following environment variables to your shell (e.g., in .bashrc, .zshrc, or your job script), replacing the placeholder paths with your own installation paths:
```bash
# Path to your DFTB+ executable.
# Serial (nompi) build, as installed by environment.yml:
export DFTB_COMMAND="$CONDA_PREFIX/bin/dftb+"
# ... or, for an MPI-enabled build:
# export DFTB_COMMAND='mpiexec -n 1 /path/to/dftb+/bin/dftb+'
# Path to the DFTB+ parameter set (e.g., 3ob-3-1 directory)
export DFTB_PREFIX='/path/to/slater-koster-files/3ob-3-1/'
# Set number of OpenMP threads (must be 1 if running under MPI)
export OMP_NUM_THREADS=1
```

### Single point calculation 
This is a simple python script file that combines the developed `EquiDTB3 model` with the DFTB3 electronic components. We have also considered the flags related to many-body dispersion interactions; however, you can remove them if it is not required for your calculations.
```python
from ase.io import read, write
from ase.calculators.dftb import Dftb
import ase.calculators.mixing

# Load MACE calculator
from mace.calculators import MACECalculator
MLcalc = MACECalculator(model_path="/path/to/model/EquiDTB3.model", device='cpu', default_dtype="float32")

# Read structure file
atoms = read("xyz_file.xyz")

# Load DFTB calculator with MBD
DFTBcalc = Dftb(label='current_dftb',
                atoms=atoms,
                Hamiltonian_SCC = 'Yes',
                Hamiltonian_ThirdOrderFull = 'Yes',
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

atoms.set_calculator(QMMLcalc)

energy = atoms.get_total_energy()
forces = atoms.get_forces()

print('Energy and forces in ASE')
print('Energy = ', energy)
print('Forces = ', forces)
```
To run calculations using the `EquiDTB1 model`, you should change the settings only in the ASE-DFTB calculator,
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

### Validation benchmarks
We have considered several challenging calculations to validate the performance of the EquiDTB models. Among them,

- `S66x8 molecular dimers`: Calculation of interaction energy and atomic forces.
- `Nudged elastic band (NEB) calculations`: Determination of the minimum energy path between conformers of large molecules.
- `Molecular dynamics simulations`: Conformational sampling at constant temperature of flexible molecules.
- `Vibrational properties`: Computation of vibrational frequencies of amino acids.
- `Energetic ranking`: Predicting energetic ranking and atomic forces of [Aquamarine](https://www.nature.com/articles/s41597-024-03521-8) molecules.

Reference data were computed using PBE0+MBD level, as implemented in the [FHI-aims code](https://fhi-aims.org). Python scripts and reference data to perform these validations can be found in the `./Validations/` folder.

## Citation
If you use parts of the code please cite
```
@Article{equidtb,
author ="Medrano Sandonas, Leonardo and Puleva, Mirela and Erarslan, Zekiye and Parra Payano, Ricardo and Stöhr, Martin and Cuniberti, Gianaurelio and Tkatchenko, Alexandre",
title  ="Advancing density functional tight-binding method for large organic molecules through equivariant neural networks",
journal  ="Phys. Chem. Chem. Phys.",
year  ="2026",
pages  ="-",
publisher  ="The Royal Society of Chemistry",
doi  ="10.1039/D6CP00038J",
url  ="http://dx.doi.org/10.1039/D6CP00038J",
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
