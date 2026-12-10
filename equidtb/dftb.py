"""DFTB+ calculator for EquiDTB.

A thin subclass of ASE's own :class:`ase.calculators.dftb.Dftb`. The only
difference is that, for DFTB3 runs (``Hamiltonian_ThirdOrderFull='Yes'``), the
Hubbard derivatives of the 3ob-3-1 parameter set are filled in automatically
for every species in ``atoms``, so they do not have to be passed by hand.

Values given explicitly, e.g. ``Hamiltonian_HubbardDerivs_C=-0.15``, take
precedence over these defaults.
"""

from ase.calculators.dftb import Dftb as _AseDftb

# Hubbard derivatives (Hartree) of the 3ob-3-1 set, from
# http://www.dftb.org/parameters/download/3ob/3ob-3-1-cc/
HUBBARD_DERIVS_3OB = {
    'H': -0.1857,
    'C': -0.1492, 'N': -0.1535, 'O': -0.1575, 'F': -0.1623,
    'Na': -0.0454, 'Mg': -0.02, 'P': -0.14, 'S': -0.11, 'Cl': -0.0697,
    'K': -0.0339, 'Ca': -0.0340, 'Zn': -0.03, 'Br': -0.0573,
    'I': -0.0433,
}


class Dftb(_AseDftb):
    """ASE DFTB+ calculator with default 3ob Hubbard derivatives for DFTB3.

    Accepts exactly the same arguments as :class:`ase.calculators.dftb.Dftb`.
    """

    def __init__(self, restart=None,
                 ignore_bad_restart_file=_AseDftb._deprecated,
                 label='dftb', atoms=None, **kwargs):
        # Must exist before the parent constructor, which calls
        # get_default_parameters().
        self._hubbard_defaults = {}
        if kwargs.get('Hamiltonian_ThirdOrderFull') == 'Yes':
            if atoms is None:
                raise ValueError(
                    "EquiDTB Dftb needs `atoms` at construction when "
                    "Hamiltonian_ThirdOrderFull='Yes', to set the Hubbard "
                    "derivatives for its species.")
            self._hubbard_defaults['Hamiltonian_HubbardDerivs_'] = ''
            for species in set(atoms.get_chemical_symbols()):
                try:
                    du = HUBBARD_DERIVS_3OB[species]
                except KeyError:
                    raise NotImplementedError(
                        f"Hubbard derivative for '{species}' not found. "
                        f"Pass Hamiltonian_HubbardDerivs_{species}=<value>.")
                self._hubbard_defaults[
                    'Hamiltonian_HubbardDerivs_' + species] = du

        super().__init__(restart, ignore_bad_restart_file, label, atoms,
                         **kwargs)

    def get_default_parameters(self):
        params = super().get_default_parameters()
        params.update(self._hubbard_defaults)
        return params
