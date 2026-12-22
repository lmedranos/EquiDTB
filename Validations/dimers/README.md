To compute the interaction energies and atomic forces of S66x8 molecular dimers with the EquiDTB models, use the following command line.

```bash
python3 efor_dimer.py /path/to/EquiDTB/EquiDTB26/4M/DTB_qcml.model
```
The DFTB part (`DFTBcalc` in the script) uses the EquiDTB26 settings: DFTB3 with the 3ob hydrogen
correction (damping exponent 4.05), without pairwise repulsion, plus MBD. For an EquiDTB25 model
(`EquiDTB3.model`), remove the `Hamiltonian_HCorrection` lines from all three `DFTBcalc` blocks
(dimer and both monomers).

> **Note**: Run the script from this directory: it imports the `s66x8.py` and `s66x8_data.py` helper modules that sit alongside it.
