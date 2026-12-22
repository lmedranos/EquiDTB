"""The EquiDTB ASE calculator: DFTB+ (no pairwise repulsion, MBD) + MACE Delta_TB model.

    from equidtb import EquiDTB
    atoms.calc = EquiDTB()                    # EquiDTB26, 4M training set
    atoms.calc = EquiDTB("EquiDTB3")          # EquiDTB25 model with a DFTB3 baseline
    atoms.calc = EquiDTB("EquiDTB26", size="1M", directory="run1")

The calculator picks the model file shipped with this repository and the DFTB
settings that model was trained with, so the two always match.
"""
import os
from pathlib import Path

from ase.calculators.calculator import Calculator, all_changes

from equidtb.dftb import Dftb

REPO = Path(__file__).resolve().parent.parent

# DFTB baselines the models were trained on. In all of them the pairwise
# repulsion is switched off (the 3ob polynomial repulsive potentials are zero),
# because the MACE Delta_TB model replaces it.
_NO_REPULSION = dict(Hamiltonian_PolynomialRepulsive_='',
                     Hamiltonian_PolynomialRepulsive_setForAll='{Yes}')
_DFTB3 = dict(Hamiltonian_SCC='Yes',
              Hamiltonian_SCCTolerance='1E-6',
              Hamiltonian_ThirdOrderFull='Yes')
_HCORRECTION = dict(Hamiltonian_HCorrection_='Damping',
                    Hamiltonian_HCorrection_Exponent=4.05)
_MBD = dict(Hamiltonian_Dispersion_='MBD',
            Hamiltonian_Dispersion_KGrid='1 1 1',
            Hamiltonian_Dispersion_Beta=0.83,
            Hamiltonian_Dispersion_NOmegaGrid=25,
            Hamiltonian_Dispersion_ReferenceSet='ts')

BASELINES = {
    'dftb3_hcorr': dict(_DFTB3, **_HCORRECTION),   # EquiDTB26
    'dftb3': dict(_DFTB3),                         # EquiDTB25 / EquiDTB3
    'dftb1': dict(Hamiltonian_SCC='No'),           # EquiDTB25 / EquiDTB1
}

MODELS = {
    'EquiDTB26': dict(path='EquiDTB26/{size}/DTB_qcml.model', baseline='dftb3_hcorr'),
    'EquiDTB3': dict(path='EquiDTB25/EquiDTB/EquiDTB3.model', baseline='dftb3'),
    'EquiDTB1': dict(path='EquiDTB25/EquiDTB/EquiDTB1.model', baseline='dftb1'),
}
MODELS['EquiDTB25'] = MODELS['EquiDTB3']
EQUIDTB26_SIZES = ('500k', '1M', '2M', '3M', '4M')


def dftb_parameters(model='EquiDTB26', dispersion=True):
    """DFTB+ keywords (ASE Dftb style) of the baseline used by `model`."""
    params = dict(BASELINES[MODELS[model]['baseline']], **_NO_REPULSION)
    if dispersion:
        params.update(_MBD)
    params['ParserOptions_ParserVersion'] = '13'
    return params


class EquiDTB(Calculator):
    """EquiDTB calculator: DFTB+ electronic part + MACE many-body Delta_TB potential.

    Parameters
    ----------
    model : str
        'EquiDTB26' (default), 'EquiDTB3' (alias 'EquiDTB25') or 'EquiDTB1'.
        Selects both the model file and the matching DFTB settings.
    size : str
        EquiDTB26 training-set size: '500k', '1M', '2M', '3M' or '4M' (default).
    model_path : str, optional
        Use this model file instead of the one shipped in the repository. The
        DFTB settings still follow `model`, so give the model it belongs to.
    directory : str
        Where DFTB+ writes its input and output files (default: current directory).
        Can be changed later (calc.directory = ...), e.g. one folder per molecule.
    dispersion : bool
        Include MBD dispersion in the DFTB part (default True). The models were
        trained with MBD; switch it off only if you know you need to.
    slako_dir : str, optional
        Slater-Koster files. Default: $DFTB_PREFIX if set, otherwise the 3ob-3-1
        copy shipped in this repository (slako/3ob-3-1/).
    device, default_dtype : str
        Passed to the MACE calculator (defaults 'cpu' and 'float32').
    **dftb_kwargs
        Extra or overriding DFTB+ keywords in ASE Dftb style, for example
        Hamiltonian_SCCTolerance='1E-5' or Hamiltonian_MaxSCCIterations=2000.

    Results
    -------
    energy, free_energy, forces: total EquiDTB values (DFTB + MACE).
    charges: Mulliken charges from DFTB+ (not for EquiDTB1, which is non-SCC).
    energy_dftb, energy_ml, forces_dftb, forces_ml: the two contributions.
    """

    implemented_properties = ['energy', 'free_energy', 'forces', 'charges']
    default_parameters = {}

    def __init__(self, model='EquiDTB26', size='4M', model_path=None, directory='.',
                 dispersion=True, slako_dir=None, device='cpu', default_dtype='float32',
                 label='equidtb', **dftb_kwargs):
        if model not in MODELS:
            raise ValueError(f"unknown model {model!r}; choose from {sorted(MODELS)}")
        if size not in EQUIDTB26_SIZES:
            raise ValueError(f"unknown EquiDTB26 size {size!r}; choose from {EQUIDTB26_SIZES}")
        if model_path is None:
            model_path = REPO / MODELS[model]['path'].format(size=size)
            if not model_path.exists():
                raise FileNotFoundError(
                    f"{model_path} not found. Pass model_path= with the location of the "
                    f"{model} model file.")
        if slako_dir is None:
            slako_dir = os.environ.get('DFTB_PREFIX') or str(REPO / 'slako' / '3ob-3-1')
        if not slako_dir.endswith('/'):
            slako_dir += '/'

        super().__init__(label=label, directory=directory)
        self.model = model
        self.model_path = str(model_path)
        self.slako_dir = slako_dir
        self.dftb_parameters = dict(dftb_parameters(model, dispersion), **dftb_kwargs)
        self.parameters.update(model=model, size=size, model_path=self.model_path,
                               dispersion=dispersion, **dftb_kwargs)

        from mace.calculators import MACECalculator
        self.ml = MACECalculator(model_paths=self.model_path, device=device,
                                 default_dtype=default_dtype)
        self.dftb = None
        self._dftb_key = None

    def _get_dftb(self, atoms):
        # equidtb.Dftb fills in the 3ob Hubbard derivatives for the species it is
        # built with, so build a new one whenever the set of elements changes, or
        # when `directory` has been changed (e.g. one folder per molecule).
        key = (frozenset(atoms.get_chemical_symbols()), self.directory)
        if self.dftb is None or key != self._dftb_key:
            os.makedirs(self.directory, exist_ok=True)
            self.dftb = Dftb(label=os.path.join(self.directory, 'dftb'), atoms=atoms,
                             slako_dir=self.slako_dir, **self.dftb_parameters)
            self._dftb_key = key
        return self.dftb

    def calculate(self, atoms=None, properties=('energy',), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        atoms = self.atoms
        dftb = self._get_dftb(atoms)
        e_dftb, f_dftb = dftb.get_potential_energy(atoms), dftb.get_forces(atoms)
        e_ml, f_ml = self.ml.get_potential_energy(atoms), self.ml.get_forces(atoms)
        self.results = dict(energy=e_dftb + e_ml, free_energy=e_dftb + e_ml,
                            forces=f_dftb + f_ml,
                            energy_dftb=e_dftb, energy_ml=e_ml,
                            forces_dftb=f_dftb, forces_ml=f_ml)
        charges = dftb.results.get('charges')
        if charges is not None:
            self.results['charges'] = charges
