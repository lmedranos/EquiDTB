
To run an NEB simulations with the EquiDTB models, use the following command line.

```shell script
python3 neb.py /path/to/EquiDTB/EquiDTB26/4M/DTB_qcml.model /path_to_guess_traj/
```

The DFTB part (`DFTBcalc` in the script) uses the EquiDTB26 settings: DFTB3 with the 3ob hydrogen
correction (damping exponent 4.05), without pairwise repulsion, plus MBD. For an EquiDTB25 model
(`EquiDTB3.model`), remove the `Hamiltonian_HCorrection` lines from both `DFTBcalc` blocks.
