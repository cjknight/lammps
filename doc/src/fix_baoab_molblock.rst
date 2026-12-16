.. index:: fix baoab/molblock

fix baoab/molblock command
==========================

Syntax
""""""

.. code-block:: LAMMPS

   fix ID group-ID baoab/molblock Tstart Tstop damp seed keyword values ...

* ID, group-ID are documented in :doc:`fix <fix>` command
* baoab/molblock = style name of this fix command
* Tstart, Tstop = desired temperature at start/end of run (temperature units)
* damp = damping parameter (time units)
* seed = random number seed (positive integer)
* the *theta* and *refresh* keywords must be given
* keyword = *theta* or *refresh* or *heff_samples* or *gamma_soft* or *eps* or *inner* or *bonds* or *student* or *anharmonic* or *mollify* or
  *inner_pair_style* or *inner_pair_coeff* or *inner_pair_project* or *verbose*

  .. parsed-literal::

       *theta* value = dimensionless stiffness threshold, must be > 0: a
         molecule is treated as stiff if a vibration has frequency times
         timestep above *theta*
       *refresh* value = steps between force-constant refreshes, must be > 0
       *heff_samples* value = N, must be >= 0 (0 = measure the force
         constants by finite differences at every refresh; N > 0 = estimate
         them from the trajectory, averaged with weight 1/N per refresh)
       *gamma_soft* value = thermostat friction (1/time units), must be >= 0
       *eps* value = finite-difference displacement (distance units), must be > 0
       *inner* value = number of inner substeps per timestep, must be >= 0
         (0 selects the number automatically)
       *bonds* value = *data* or *detect*
         *data* = use the bonds and angles of the data file
         *detect* = find the bonds and angles from the measured second derivatives
       *student* values = *fit* or D a r0 K theta0
         *fit* = fit the parameters below during the run
         D = Morse well depth of every bond (energy units)
         a = Morse range parameter of every bond (1/distance units)
         r0 = Morse equilibrium distance of every bond (distance units)
         K = angle force constant (energy units)
         theta0 = equilibrium angle (degrees)
       *anharmonic* values = c3 c4
         c3 = cubic coefficient of every bond term (energy/distance^3 units)
         c4 = quartic coefficient of every bond term, must be >= 0
           (energy/distance^4 units)
       *mollify* value = *yes* or *no*
       *inner_pair_style* values = N style args
         N = number of words that follow
         style = pair style added to the fast model
         args = arguments of that pair style
       *inner_pair_coeff* values = N args
         N = number of words that follow
         args = arguments of the :doc:`pair_coeff <pair_coeff>` command for
           that pair style
       *inner_pair_project* value = *yes* or *no*
       *verbose* value = *yes* or *no*

Examples
""""""""

.. code-block:: LAMMPS

   fix 1 all baoab/molblock 300.0 300.0 1000.0 12345 theta 0.2 refresh 10 &
         heff_samples 12 gamma_soft 0.001
   fix 1 all baoab/molblock 300.0 300.0 1000.0 12345 theta 0.2 refresh 10 &
         heff_samples 12 mollify yes anharmonic -59.0 75.0 &
         inner_pair_style 3 coul/dsf 0.2 9.0 inner_pair_coeff 2 * *

Description
"""""""""""

.. versionadded:: TBD

This fix performs Langevin dynamics with a multiple-time-step integrator for
small, stiff, bonded molecules, such as flexible water. A molecule here is
an atom together with its bond and angle partners, at most 5 atoms in total. A
larger molecule (more than 5 atoms, for example a peptide) is treated
differently and automatically: each of its bonds and each of its angles
becomes one harmonic term of the fast model. The force constant of an angle
is taken from the measured second derivatives between its two end atoms, and
that of a bond from the second derivatives between its two atoms after the
angle terms are subtracted. A term is used if its own vibration is faster
than the *theta* threshold allows. The reference value of each term is set
once, at the first refresh, from the forces on the atoms. For these
molecules the force constants are measured once at the first refresh when
*heff_samples* is larger than 0, and at every refresh otherwise. The inner
substeps of large molecules exchange atom displacements between processors
once per substep. A term whose bond length or angle moves more than 10
thermal amplitudes from its reference value is dropped from the fast model
until a later refresh measures it again.

The *bonds* keyword selects where the bonds and angles come from. With
*data* they are those of the data file. With *detect* they are found at
each refresh from the same force probes, which is needed for potentials
that do not define bonds, such as machine-learned potentials. The default
is *data* if the system has bonds and *detect* otherwise. In *detect* mode
the stretch stiffness of every pair of nearby atoms is measured, and a pair
is taken as a bond if (1) its own vibration is faster than the *theta*
threshold allows, (2) it is at least 0.4 times as stiff as the stiffest pair
of the less stiffly bound of its two atoms, and (3) its two atoms are not
connected by a chain of one, two, or three other pairs that are each more
than twice as stiff. Angles are all pairs of bonds that share an atom. If
the system also has a bond list, the detected bonds are compared with it in
the log when *verbose* is *yes*. A close contact between two molecules can
occasionally pass these tests; such a term is removed by the rule of the
previous paragraph once the two atoms move apart. With *heff_samples*
larger than 0 the bonds are detected once, at the first refresh.
At every refresh the fix assembles the full second-derivative matrix of each
molecule from central finite-difference force probes of each atom
(displacement *eps*, by default :math:`10^{-4}` times the neighbor skin). If
any internal vibration of a molecule is faster than the *theta* threshold
allows, every bond length and bond angle of that molecule is included in a
"fast" harmonic model, :math:`V_{\rm fast} = \frac{1}{2}(s - s_0)^T F (s -
s_0)`, where *s* holds the bond lengths and angles. The force constants *F*
are extracted from the measured second derivatives and forces (the Wilson GF
method), so they follow whatever force field or machine-learned potential is
in use, including the influence of neighboring molecules; no fast/slow split
of the force field itself has to be specified. The reference values
:math:`s_0` are set once, at the molecule's equilibrium position in its
environment at the first step, and are kept for the rest of the run.

A bond angle larger than 150 degrees at a probe refresh is treated as the
bend of a linear group (for example carbon dioxide).  A single angle cannot
describe such a bend, which can happen in two perpendicular directions and
has no well-defined direction of change at 180 degrees, so it is replaced
by the two components of the displacement of the middle atom from the line
through the two outer atoms.  These two coordinates share one force
constant and are not coupled to the bond lengths, and their reference
value is zero (all exact by symmetry for a linear equilibrium structure),
so the fast energy does not depend on how the two perpendicular directions
are chosen.

Each timestep then applies half a kick from the remaining ("slow") force,
the full force minus the fast model force, followed by several short
velocity-Verlet substeps that use only the fast model force, which needs no
force evaluations, and ends with another slow half kick. The Langevin
thermostat, with rate *gamma_soft* (default 1/*damp*), is applied once per
timestep in the middle of the substeps. Atoms that are not part of a stiff
molecule simply drift during the substeps. When the force constants are
refreshed, the timestep in progress completes with the old constants and the
new constants take effect at the start of the next timestep, so that every
timestep is a consistent splitting of the same total force. Only one force
evaluation is needed per timestep, as in plain velocity Verlet, plus the
curvature probes at each refresh.

How the force constants are updated after the first step depends on
*heff_samples*. With *heff_samples 0* (the default), they are measured again
from finite-difference probes every *refresh* steps, which gives the
instantaneous curvature at that moment but costs roughly as much as 15 to 20
ordinary timesteps per refresh. With *heff_samples* N > 0, the probes are
used only at the first step. Afterwards the force constants are estimated
from the trajectory itself, at no extra cost: from one timestep to the next,
the change in the force on the bond lengths and angles is very nearly the
force constants times the change in those coordinates, because the vibration
dominates both changes while the slow drift of the molecule's surroundings
largely cancels. These step-to-step changes are accumulated over each block
of *refresh* steps, blended into a running average in which each new block
has weight 1/N (with the probed values as the starting point), and the
resulting force constants are used from the next timestep on. This is a
thermally averaged effective curvature, in the same spirit as *heff_samples*
for the per-atom treatment of :doc:`fix baoab/tether <fix_baoab_tether>`. An
estimate that is not physically sensible (not positive definite) is
discarded and the previous force constants are kept. For flexible SPC/Fw
water, *refresh 10* with *heff_samples 12* gave force constants matching the
probed values to within their thermal fluctuation (about 1.5 percent), the
same accuracy in all checks listed below as probing every 10 steps, and
about twice the speed; a shorter memory (*heff_samples 4*) was stable but
conserved energy slightly less well.

At every refresh the fast model takes, for each bond and angle, the force
constants averaged over all bonds (and angles) of the same pair (and
triple) of atom types; couplings to other coordinates keep each molecule's
own values.  A molecule's own estimate follows its recent motion, and
switching the split between fast and slow force on it at every refresh
does net work on the system: without the average, SPC/Fw water at a 1 fs
timestep lost about 0.5 kT per atom per nanosecond with the thermostat
off, while with the average (or with force constants held fixed) the
energy was conserved.

The *inner* keyword sets the number of substeps.  With the
default of 0 the fix chooses, at every refresh, the smallest even number
(at least 2) that keeps the fastest fast-model frequency times the substep
length at or below 0.3.  For flexible SPC/Fw water in real units this gives
6 substeps at a 2 fs timestep.  In tests on flexible SPC/Fw water at 300 K,
a 2 fs timestep reproduced the temperature, the stretch and bend peaks of
the velocity spectrum, the radial distribution functions, and the diffusion
coefficient of a 0.5 fs velocity-Verlet reference within statistical
uncertainty; the librational band of the spectrum is about 10 percent
weaker relative to the stretch peak.  At 4 fs the peaks and the structure
are still reproduced, but the temperature reads about 5 K low and the
diffusion coefficient is about 12 percent low.  With the thermostat off, the
total energy drift at 1 and 2 fs is comparable to that of :doc:`run_style
respa <run_style>` with the bonded terms on the inner level, and somewhat
larger at 4 fs.  For flexible carbon dioxide (liquid, 250 K) and nitrogen
(liquid, 77 K), timesteps of 2, 3 and 4 fs reproduced the temperature, all
vibrational peaks (for carbon dioxide including the bend), the radial
distribution functions and the diffusion coefficient of a 0.5 fs
velocity-Verlet reference within the statistical uncertainty of 20 ps runs
with three random seeds.

.. versionadded:: TBD

The *student* keyword replaces the harmonic fast model of molecules of up
to 5 atoms by an anharmonic one: a Morse potential
:math:`D [1 - e^{-a (r - r_0)}]^2` for every bond and
:math:`K (\theta - \theta_0)^2` for every angle.  Linear bends and the
terms of larger molecules keep the harmonic model, and the number of
substeps is still chosen from the harmonic force constants.  With *fit*,
the parameters are determined during the run, one set per bond type
(pair of atom types) and per angle type (atom types of the vertex and of
the two ends): every timestep, the force on each bond length and bond
angle, obtained from the full force on the atoms of the molecule, is
collected in bins of the coordinate, and the Morse and angle parameters
are fitted to the bin averages at each of the first 10 steps and then
every *refresh* steps.  A fit that does not succeed keeps the previous
parameters.  The fitted values are printed to the screen and log file
after the first and the tenth fit (and at every fit with *verbose yes*).
Because the fitted force is the total force on each coordinate, the
fitted potential includes the average effect of the surrounding
molecules.  This matters for machine-learned potentials, whose bond
potential can be strongly anharmonic at thermal amplitudes.  For water,
carbon dioxide and nitrogen described by the MACE-MP-0b3 potential, the
harmonic model gave no stable timestep above 2 fs for water and failed at
6 fs for carbon dioxide; with *student fit* and the thermostat switched
off, the total energy was conserved at 2 fs for water, 6 fs for carbon
dioxide and 10 fs for nitrogen.  For water at larger timesteps the
hydrogen-bond forces of neighboring molecules, which the fast model does
not contain, act at the frequencies of the molecular vibrations: a 3 fs
timestep then heats the system without a thermostat, and keeps the
target temperature only with a damping time *damp* of 2 ps or less.
All bonds and angles of a type present during the run must be present at
its start.

.. versionadded:: TBD

The *mollify* keyword, with *yes*, evaluates the forces at filtered
("mollified") positions instead of the actual ones.  Before each force
evaluation the bond lengths and angles *s* of every molecule are moved
from :math:`s_0 + (s - s_0)` to :math:`s_0 + \Phi (s - s_0)`, where
:math:`\Phi` scales each vibration of the fast model of frequency
:math:`\omega` by :math:`\sin(\omega \Delta t) / (\omega \Delta t)`;
the center of mass and orientation of the molecule are unchanged.  After
the force evaluation the positions are restored, and the slow force is
transformed back with the transpose of the same filter.  This removes the
resonance of the slow kicks with the fast vibrations that otherwise limits
the timestep, while the slow force stays, to a good approximation, the
gradient of a modified potential.  The filter uses the same averaged
force constants as the fast model (see above), so that the filtered
frequencies and those of the fast model agree.
With *heff_samples* > 0, the force constants are estimated from second
differences of consecutive steps of the filtered trajectory.  For water
described by the MACE-MP-0b3 potential, *mollify yes* conserved the total
energy at a 3 fs timestep with the thermostat off, where the plain fast
model heats; it heated slowly at 4 and 5 fs.

The *anharmonic* keyword adds the terms :math:`c_3 (r - r_c)^3 + c_4 (r -
r_c)^4` to the fast model of every bond of the molecules of up to 5 atoms.
The center :math:`r_c` is the mean bond length at the first step of the
run, and is printed to the screen and the log file; the coefficients must
be given as the Taylor coefficients of the bond potential about that
length.  The force constants *F* are then estimated or measured for the
remainder, that is with the force of these terms subtracted.

The *inner_pair_style* and *inner_pair_coeff* keywords add a pair
potential between all atoms of the fix group to the fast model, for
example the Coulomb interaction between molecules, which drives part of the
fast motion in liquid water.  They take the arguments of the
:doc:`pair_style <pair_style>` and :doc:`pair_coeff <pair_coeff>`
commands, each preceded by its number of words.  The pair style is a
separate copy, independent of the pair style of the system, and is
created with the accelerator suffix in effect at the fix command; it must
not be a KOKKOS style.  These keywords require *mollify yes* and a data
file with bonds.  Every atom of the fix group then takes the substeps, and
the pair force is recomputed after each substep; the pair force at the
filtered positions is subtracted from the slow force, and the force
constants *F* are fitted to the remainder.  If the
:doc:`special_bonds <special_bonds>` factors of the system are all 1 (as
needed by machine-learned potentials), the pair force between atoms
connected by a bond or an angle is removed from this term, since the bond
and angle terms of the fast model describe it; the factors must then all be
0 or all be 1, and the pair style must be able to compute the force between
a single pair of atoms.  With *inner_pair_project yes*, the pair force on
each molecule is reduced to its components along the molecule's bond
lengths and angles, so that it does not move or rotate the molecule as a
whole; the projected force is not the gradient of a potential.  For
flexible SPC/Fw water with a damped shifted Coulomb interaction
(:doc:`coul/dsf <pair_coul>`) in the system, the same interaction as the
inner pair term with *anharmonic* bond terms reproduced the stretch and
bend bands of a 0.5 fs reference at 3 and 4 fs with small energy drift.
The method is only as good as the agreement between this pair term and the
forces of the system: for MACE water with a fitted fixed-charge Coulomb
term the bands were reproduced but the energy was not conserved.

The *verbose* keyword prints, at every refresh, the number of
molecules and fast coordinates (or, with *heff_samples* > 0, the number
of molecules whose force constants were updated or kept), the fastest
frequency times the timestep, and the number of substeps, together with
the force constants of one molecule at the first refresh and, with
*heff_samples* > 0, the average diagonal force constants.

This fix requires a molecular atom style and :doc:`newton <newton>` bond
setting *off* (the bond and angle lists of every atom must hold all bonds
and angles it takes part in); the timestep stays fixed.  Molecules
are found from the bond and angle lists, so the bond and angle styles must
be able to report their atoms to this fix; with a machine-learned potential
that supplies all forces, use *bond_style harmonic* and *angle_style
harmonic* with zero force constants rather than the *zero* styles.  Every
atom of a molecule must be linked to every other one by a bond or an angle
(water, diatomics, linear triatomics such as carbon dioxide, ammonia-like
molecules), and the bonds and angles of a molecule must be independent of
each other, which excludes molecules with rings; the fix stops with an error
otherwise.

This fix runs in parallel without any communication during the
substeps.  Each processor integrates its own copy of every molecule that
has at least one atom it owns, using ghost atoms for the other atoms of the
molecule, and keeps the result only for its owned atoms; velocities and
forces of ghost atoms are communicated once per timestep, before the
substeps.  The thermostat noise of each atom is generated from the random
seed, the atom ID and the timestep, so all copies of a molecule draw the
same numbers and results do not depend on the number of processors, apart
from round-off.  Each molecule's force constants and averages are stored
with its lowest-ID atom and move with it between processors.  All atoms of
a molecule must be within the ghost-atom cutoff of each other, which holds
automatically for small molecules with the usual pair-style cutoffs.

Restart, fix_modify, output, run start/stop, minimize info
""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""

This fix writes the cumulative thermostat energy, the state of the
random-number generator of every processor, the per-atom molecule state
(force constants, reference geometry, trajectory estimates) and the fitted
student model to :doc:`binary restart files <restart>`.  A run restarted
with the same fix ID, style and settings continues as the same run split
by two :doc:`run <run>` commands.  On a different number of processors the
thermostat noise continues with new random numbers (with a warning).
None of the :doc:`fix_modify <fix_modify>` options apply.  This fix
computes a global scalar, the cumulative energy change from the
thermostat (as :doc:`fix baoab <fix_baoab>`; *etotal* plus this energy,
the thermo keyword *econserve*, is conserved), a global vector of length
1 and a per-atom vector, which can be accessed by various :doc:`output
commands <Howto_output>`.  The per-atom
vector is a corrected kinetic energy of each atom (energy units) and the
global vector holds the corresponding kinetic temperature of the fix group,
counting 3 degrees of freedom per atom.  The kinetic temperature computed
from the velocities at the end of a timestep, as by :doc:`compute temp
<compute_temp>`, is too low for this integrator by a fraction
:math:`(\omega \Delta t)^2 / 4` for each vibration of angular frequency
:math:`\omega` that is not in the fast model (about 4% for a peptide in
water at a 4 fs timestep), although positions are sampled at the target
temperature.  The corrected values use the velocities just before the last
half kick of the slow forces, which do not have this error; for molecules
of up to 5 atoms only the part of that kick perpendicular to the molecule's
bonds and angles is left out.  The dynamics
are not affected.  The vector value is "intensive".  The *start* and *stop* keywords of the
:doc:`run <run>` command ramp the target temperature.  This fix is not
invoked during :doc:`energy minimization <minimize>`.

Restrictions
""""""""""""

With a pair style that cannot compute the force on a single atom (most
many-body potentials), the force constants are measured by displacing one
atom at a time and recomputing all forces.  This takes 6 force
evaluations per atom for each measurement and is supported on one
processor only.  The response of the bonded partners is then read from
the pair neighbor list, so bonded atoms must stay in it with full weight:
such a pair style requires *special_bonds lj/coul 1.0 1.0 1.0* (which a
machine-learned potential needs anyway, so that it sees the bonded pairs).

This fix is part of the TETHER package.  It is only enabled if LAMMPS
was built with that package.  See the :doc:`Build package
<Build_package>` page for more info.

Related commands
""""""""""""""""

:doc:`fix baoab <fix_baoab>`,
:doc:`fix baoab/tether <fix_baoab_tether>`,
:doc:`fix baoab/hrespa <fix_baoab_hrespa>`,
:doc:`run_style respa <run_style>`

Default
"""""""

*heff_samples* = 0, *gamma_soft* = 1/*damp*, *eps* = :math:`10^{-4}` times
the neighbor skin, *inner* = 0, no *student* (harmonic fast model), no *anharmonic* terms,
*mollify* = *no*, no inner pair term, *inner_pair_project* = *no*, *verbose* = *no*.
