"""Single points, geometry optimisation, molecular dynamics and vibrational modes with EquiDTB.

All functions work on an ase.Atoms object whose calculator is set, normally
``atoms.calc = EquiDTB(...)``, but any ASE calculator works.

    from equidtb import EquiDTB, dtb_sp, dtb_opt, dtb_md, dtb_vibs
    atoms.calc = EquiDTB()
    res = dtb_sp(atoms)
    dtb_opt(atoms)
    dtb_md(atoms, steps=40000, directory="md_run", ensemble="nvt")
    vib = dtb_vibs(atoms); vib.summary()
"""
import json
import os
import warnings

import numpy as np

from ase.io import write
from ase.io.trajectory import Trajectory
from ase.md.langevin import Langevin
from ase.md.logger import MDLogger
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary, ZeroRotation
from ase.md.verlet import VelocityVerlet
from ase.optimize import BFGS
from ase.units import fs
from ase.vibrations import Vibrations


def dtb_sp(atoms, verbose=True, output=None):
    """Single point calculation: energy, forces and (if available) Mulliken charges.

    Returns a dict with
        energy       total energy (eV)
        forces       (N, 3) array (eV/A)
        fmax         largest force on an atom (eV/A)
        charges      Mulliken charges from DFTB+ (if the calculator provides them)
        energy_dftb, energy_ml   DFTB and MACE Delta_TB contributions (EquiDTB only)
    If `verbose`, prints a short summary. If `output` is given, writes the structure
    with its energy and forces (and charges) to that file, e.g. 'sp.extxyz'.
    """
    res = dict(energy=atoms.get_potential_energy(), forces=atoms.get_forces())
    res['fmax'] = float(np.sqrt((res['forces'] ** 2).sum(axis=1)).max())
    results = atoms.calc.results
    if 'charges' in results:
        res['charges'] = results['charges']
    for key in ('energy_dftb', 'energy_ml'):
        if key in results:
            res[key] = results[key]
    if verbose:
        print(f"{atoms.get_chemical_formula()}: E = {res['energy']:.6f} eV", end='')
        if 'energy_dftb' in res:
            print(f"  (DFTB {res['energy_dftb']:.6f}, MACE Delta_TB {res['energy_ml']:.6f})",
                  end='')
        print(f", max force = {res['fmax']:.4f} eV/A")
        if 'charges' in res:
            print("Mulliken charges: " + ", ".join(
                f"{s}{i} {q:+.4f}" for i, (s, q) in
                enumerate(zip(atoms.get_chemical_symbols(), res['charges']))))
    if output is not None:
        write(output, atoms)
    return res


def dtb_opt(atoms, fmax=1e-3, steps=4000, optimizer=BFGS, trajectory=None, logfile='-'):
    """Relax `atoms` in place. Returns True if converged to `fmax` (eV/A)."""
    with optimizer(atoms, trajectory=trajectory, logfile=logfile) as opt:
        return opt.run(fmax=fmax, steps=steps)


def _last_frame(path):
    if not os.path.exists(path):
        return 0, None
    with Trajectory(path) as traj:
        n = len(traj)
        return n, (traj[-1] if n else None)


MD_DEFAULTS = dict(optimize=True, ensemble='nvt', temperature=300.0, timestep=0.5,
                   friction=2e-3, loginterval=4)


def dtb_md(atoms, steps=40000, directory='.', ensemble=None, temperature=None,
           timestep=None, friction=None, loginterval=None, optimize=None,
           fmax=1e-3, write_xyz=True, verbose=False):
    """Molecular dynamics, restartable from the last frame of the trajectory.

    Same options and behaviour as Validations/md/mdrun.py, for one molecule.

    Parameters
    ----------
    atoms : ase.Atoms with a calculator. Updated in place; on return it holds the
        last MD configuration (positions and momenta).
    steps : total number of MD steps (not the number still to run).
    directory : where the output is written:
        opt-mol.traj/.log/.xyz  geometry optimisation (fresh start, if optimize)
        traj-md.traj            trajectory (positions, momenta, energies, forces)
        md.log                  time, energies, temperature
        md_settings.json        the MD settings, reused on restart
        traj-md.xyz             written once `steps` is reached (if write_xyz)
    ensemble : 'nvt' (Langevin thermostat, default) or 'nve' (velocity Verlet).
    temperature : K (default 300). Thermostat temperature (NVT) and initial velocities.
    timestep : fs (default 0.5).
    friction : Langevin friction in ASE units (default 2e-3; NVT only).
    loginterval : write the trajectory and log every `loginterval` steps (default 4).
    optimize : optimise the geometry before the MD (default True; fresh start only).
    fmax : force criterion (eV/A) of that optimisation.
    verbose : print what is being done (start, restart or skip).

    Restart: if `directory`/traj-md.traj exists, the run continues from its last
    frame with the settings stored in md_settings.json, and the step counter, time,
    trajectory and log continue where they stopped. Settings given explicitly that
    differ from the stored ones are ignored with a warning. If `steps` is already
    reached, nothing is run.
    The Langevin thermostat is stochastic, so a restarted NVT run is statistically
    equivalent to, but not identical with, an uninterrupted one; NVE continues exactly.

    Returns the number of MD steps done in total.
    """
    if ensemble not in (None, 'nvt', 'nve'):
        raise ValueError("ensemble must be 'nvt' or 'nve'")
    say = print if verbose else (lambda *a, **k: None)
    name = os.path.basename(os.path.abspath(directory))
    os.makedirs(directory, exist_ok=True)
    traj_file = os.path.join(directory, 'traj-md.traj')
    log_file = os.path.join(directory, 'md.log')
    settings_file = os.path.join(directory, 'md_settings.json')
    given = dict(optimize=optimize, ensemble=ensemble, temperature=temperature,
                 timestep=timestep, friction=friction, loginterval=loginterval)
    given = {k: v for k, v in given.items() if v is not None}

    nframes, last = _last_frame(traj_file)
    restart = last is not None
    if restart:
        with open(settings_file) as f:
            settings = json.load(f)
        settings.setdefault('ensemble', 'nvt')   # runs started before these options existed
        settings.setdefault('optimize', True)
        changed = {k: v for k, v in given.items() if settings[k] != v}
        if changed:
            warnings.warn(f"restarting from {traj_file}: using the stored settings "
                          f"{ {k: settings[k] for k in changed} }, not {changed}")
        if len(last) != len(atoms) or last.get_chemical_symbols() != atoms.get_chemical_symbols():
            raise ValueError(f"{traj_file} holds a different molecule than `atoms`")
        atoms.set_positions(last.get_positions())
        atoms.set_momenta(last.get_momenta())
        # frame 0 is the starting structure, then one frame every loginterval steps
        done = (nframes - 1) * settings['loginterval']
        if done >= steps:
            say(f"{name}: {done} steps already done (>= {steps}), skipping")
        else:
            say(f"{name}: restarting from step {done} (frame {nframes - 1} of {traj_file})")
    else:
        settings = dict(MD_DEFAULTS, **given)
        with open(settings_file, 'w') as f:
            json.dump(settings, f, indent=1)
        done = 0
        ens = settings['ensemble'].upper()
        if settings['optimize']:
            say(f"{name}: optimising geometry, then starting {ens} MD")
            dtb_opt(atoms, fmax=fmax, trajectory=os.path.join(directory, 'opt-mol.traj'),
                    logfile=os.path.join(directory, 'opt-mol.log'))
            write(os.path.join(directory, 'opt-mol.xyz'), atoms, format='xyz')
        else:
            say(f"{name}: starting {ens} MD from the input geometry")
        MaxwellBoltzmannDistribution(atoms, temperature_K=settings['temperature'],
                                     force_temp=True)
        if settings['ensemble'] == 'nve':
            # no thermostat to remove them: start without centre-of-mass drift or rotation
            Stationary(atoms)
            ZeroRotation(atoms)

    if done < steps:
        common = dict(atoms=atoms, timestep=settings['timestep'] * fs,
                      trajectory=traj_file, append_trajectory=restart,
                      loginterval=settings['loginterval'])
        if settings['ensemble'] == 'nvt':
            dyn = Langevin(temperature_K=settings['temperature'],
                           friction=settings['friction'], fixcm=True, **common)
        else:
            dyn = VelocityVerlet(**common)
        # continue the step counter: keeps the output intervals and the time column
        # aligned, and stops ASE from writing the restart frame a second time
        dyn.nsteps = done
        logger = MDLogger(dyn=dyn, atoms=atoms, logfile=log_file,
                          header=not restart, mode='a' if restart else 'w')
        dyn.attach(logger, interval=settings['loginterval'])
        try:
            dyn.run(steps - done)
        finally:
            logger.close()
            dyn.close()
        done = dyn.nsteps

    if write_xyz and done >= steps:
        with Trajectory(traj_file) as traj:
            write(os.path.join(directory, 'traj-md.xyz'), list(traj), format='xyz')
    return done


def dtb_vibs(atoms, optimize=True, fmax=1e-4, steps=4000, delta=0.01, nfree=4,
             directory='.', name='vib', modes_file=None, title=None):
    """Harmonic vibrational modes by finite differences (ase.vibrations.Vibrations).

    Same settings as Validations/vibrations/vibs.py: the geometry is first optimised
    tightly (`fmax` 1e-4 eV/A), then displaced by `delta` A with `nfree`=4 points
    per coordinate.

    The displaced-geometry forces are cached in `directory`/`name`/, so an
    interrupted calculation resumes where it stopped. Delete that folder if the
    geometry or the calculator changes.

    Returns the ase Vibrations object: use .summary(), .get_frequencies(),
    .get_energies(), .write_jmol(), .get_vibrations() etc. If `modes_file` is
    given, also writes the table of vibs.py: a first line with `title` (default: the
    chemical formula) and the total energy (eV), then one line per mode with the
    energy (eV) and frequency (cm^-1), real and imaginary parts.
    """
    os.makedirs(directory, exist_ok=True)
    if optimize:
        dtb_opt(atoms, fmax=fmax, steps=steps,
                trajectory=os.path.join(directory, 'opt-mol.traj'),
                logfile=os.path.join(directory, 'opt-mol.log'))
        write(os.path.join(directory, 'opt-mol.xyz'), atoms, format='xyz')
    vib = Vibrations(atoms, delta=delta, nfree=nfree, name=os.path.join(directory, name))
    vib.run()
    if modes_file is not None:
        energies, freqs = vib.get_energies(), vib.get_frequencies()
        with open(modes_file, 'w') as f:
            title = atoms.get_chemical_formula() if title is None else title
            f.write(f"{title:>24}{atoms.get_potential_energy():>24}\n")
            for e, w in zip(energies, freqs):
                f.write(f"{e.real:>24}{e.imag:>24}{w.real:>24}{w.imag:>24}\n")
    return vib
