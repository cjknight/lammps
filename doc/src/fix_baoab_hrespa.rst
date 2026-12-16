.. index:: fix baoab/hrespa

fix baoab/hrespa command
========================

Syntax
""""""

.. code-block:: LAMMPS

   fix ID group-ID baoab/hrespa Tstart Tstop damp seed keyword values ...

* ID, group-ID are documented in :doc:`fix <fix>` command; group-ID must be *all*
* baoab/hrespa = style name of this fix command
* Tstart, Tstop = desired temperature at start/end of run (temperature units)
* damp = damping parameter (time units)
* seed = random number seed (positive integer)
* zero or more keyword/value pairs may be appended
* keyword = *inner* or *cut* or *eps* or *read* or *write* or *student_style* or *student_coeff* or *inner_force* or *middle* or *mollify*

  .. parsed-literal::

       *inner* value = number of inner substeps per timestep, must be >= 0
         (0 selects the number automatically)
       *cut* value = distance (distance units) beyond which atom pairs are
         not coupled in the harmonic model, must be > 0
       *eps* value = finite-difference displacement (distance units) for
         building the harmonic model, must be > 0
       *read* value = file to read the harmonic model from
       *write* value = file to write the harmonic model to
       *student_style* values = N style args
         N = number of words that follow
         style = pair style of the student (a cheaper approximation of the
           pair style of the system)
         args = arguments of that pair style
       *student_coeff* values = N args
         N = number of words that follow
         args = arguments of the :doc:`pair_coeff <pair_coeff>` command for
           the student
       *inner_force* value = *harmonic* or *student* or *graft*
       *middle* value = number of middle steps per timestep, must be >= 0
         (0 = two levels; requires *inner_force* *graft* otherwise)
       *mollify* value = *yes* or *no*

Examples
""""""""

.. code-block:: LAMMPS

   minimize 0.0 1.0e-6 2000 20000
   fix 1 all baoab/hrespa 300.0 300.0 1.0 12345 write hfo2.model
   run 100000

   fix 1 all baoab/hrespa 300.0 300.0 1.0e9 12345 read hfo2.model inner 0

   fix 1 all baoab/hrespa 300.0 300.0 0.1 12345 student_style 1 eam/fs &
         student_coeff 5 * * student.eam.fs H Pd

Description
"""""""""""

.. versionadded:: TBD

This fix performs Langevin (or, with a very large *damp*,
microcanonical) dynamics with a two-level multiple-time-step integrator
for systems without a molecular split, such as crystals, glasses, or
oxides described by machine-learned potentials.  Its fast level is a
harmonic model of the complete force field,

.. math::

   \mathbf{F}_h(\mathbf{x}) = \mathbf{f}_\text{ref} - \mathbf{K}\,(\mathbf{x} - \mathbf{x}_\text{ref}) ,

evaluated from displacement differences between coupled atoms (by the
minimum-image convention), so that a uniform drift of the whole system,
as a Langevin thermostat produces over a long run, does not change it.
Each
timestep starts and ends with a half kick by the difference between the
full force and :math:`\mathbf{F}_h`; in between, *inner* velocity Verlet
substeps integrate the atoms under :math:`\mathbf{F}_h` alone.  The
substeps need no force-field evaluations (one communication of positions
each), so the cost per timestep is about one force evaluation.  The
thermostat (with friction 1/*damp*) acts once per timestep, in the middle
of the substeps; a very large *damp* gives microcanonical dynamics.  With
*inner* 0 (the default) the number of substeps is chosen so that the
fastest harmonic frequency times the substep is at most 0.1.

Without *read*, the harmonic model is built at the start of the first
run from the current configuration: :math:`\mathbf{x}_\text{ref}` and
:math:`\mathbf{f}_\text{ref}` are the current positions and forces, and
:math:`\mathbf{K}` is obtained by central finite differences of the forces
(displacement *eps*, default 0.001 Angstrom).  Atoms far enough apart
are displaced together: each group holds atoms more than *cut* plus the
range of the force response apart, so 6 force evaluations per group give
the columns of all its atoms, and in large cells the number of groups no
longer grows with the number of atoms.  The range is measured first: one
atom of each type is displaced alone, and the range is the distance
beyond which the forces it causes stay below 1% of the largest block
that the model drops (blocks beyond *cut*).  It is at most twice the
pair cutoff for the student and twice the ghost-atom cutoff for the
teacher, and the full range is used when the model drops nothing, so
that the model is then exact.  The atoms displaced alone also check the
grouped columns: if they differ by more than 10% of the largest dropped
block (with a measured range), or at all (with the full range), a
warning is printed and the model is rebuilt with the full range, or one
atom at a time.  When LAMMPS runs several partitions (:doc:`-partition
<Run_options>`) that hold the same system (positions and forces), they
share the build: each displaces a share of the groups and all of them
get the whole model; only the first partition writes the *write* file.
This spreads the build of a costly force model over several GPUs.  It
is usually best to minimize the energy first.  Blocks of
:math:`\mathbf{K}` coupling atoms farther apart than *cut* at
:math:`\mathbf{x}_\text{ref}` are dropped, :math:`\mathbf{K}` is made
symmetric, and the blocks are adjusted (the off-diagonal ones by a small
antisymmetric correction, then the diagonal ones) so that a rigid
translation costs exactly no force.  *write* saves the model in a text file that *read* can
use for later runs; the model is kept for all subsequent runs in the
same input.  The file lists the number of atoms and of 3x3 blocks, one
line per atom with its ID, reference position and force, and one line
per block with the two atom IDs and the nine block entries (row by row).

The largest stable timestep is limited by a resonance of the slow forces
with the fastest vibrations (about one third of the shortest vibrational
period), so this fix is accurate when the anharmonic part of the forces
is small, e.g. a solid at moderate temperature.

.. versionadded:: TBD

The *student_style* and *student_coeff* keywords add a second, cheaper
pair style, the "student", which this fix creates and evaluates on its
own; it does not replace the pair style of the system (the "teacher"),
which still gives the full force.  The *inner_force* keyword selects the
force of the fast level:

* *harmonic*: :math:`\mathbf{F}_h` as above (the default without a
  student).
* *student*: the student's force :math:`\mathbf{F}_s`.  No harmonic model
  of the teacher is built.
* *graft*: :math:`\mathbf{F}_h + \mathbf{F}_s - \mathbf{F}_{hs}`, where
  :math:`\mathbf{F}_{hs}` is the student's own harmonic model at the same
  reference (built the same way, from the student's forces).  This keeps the
  teacher's harmonic forces exactly and takes only the anharmonic part
  from the student (the default with a student).

With a student, the student is evaluated once per substep, and the slow
force is the teacher's force minus the fast one.  With *middle* M > 0
(and *graft*) there are three levels: the teacher's harmonic model on the
substeps, the student's anharmonic part
:math:`\mathbf{F}_s - \mathbf{F}_{hs}` as M middle steps per timestep
(the student is then evaluated once per middle step, and *inner* is the
number of substeps per middle step), and the teacher's remainder on the
timestep.  At the end of each run the fix prints the rms remainder that
the outer kicks apply, by atom type.  The student is evaluated within the
timestep with the neighbor list of its start, while the atoms move up to
one timestep further.  The fix therefore requests a new neighbor list
whenever an atom's distance from its position at the last build, plus 1.5
times the largest distance any atom has moved within one timestep so far,
exceeds half the neighbor skin.  If two atoms may together have moved
more than the skin since the last build before a student evaluation (for
example when the atoms move more than half the skin within one timestep),
the fix prints a warning at the end of the run with a suggested skin.  For *student* and
*graft* the automatic number of substeps uses the student's harmonic
model or the teacher's, respectively.  The masses set in the input are
kept, even if the student's :doc:`pair_coeff <pair_coeff>` sets others
(as *eam/alloy* does from its potential file).  The student has its own
neighbor list and must run on the host (not a KOKKOS style).  *read*
applies to the teacher's harmonic model only, and the run must start
within half the neighbor skin of its reference positions when the
student's model is built there.

With *mollify* *yes* (not with *middle*), the outer force is mollified
in the manner of MOLLY (:ref:`Izaguirre <Izaguirre1>`): the force call of
each timestep is made at the positions

.. math::

   \mathbf{A}(\mathbf{x}) = \mathbf{x} + D\,\mathbf{F}_{in}(\mathbf{x}),
   \qquad D_i = \frac{\Delta t^2}{m_i}\,h(\Delta t^2 \Omega_i^2),
   \qquad h(z) = \frac{1 - \sin\sqrt{z}/\sqrt{z}}{z},

where :math:`\mathbf{F}_{in}` is the inner force and
:math:`\Omega_i^2 = K_{ii}/m_i` comes from the on-site 3x3 block of the
inner model at the reference (negative eigenvalues are clipped to zero,
where :math:`h = 1/6`).  For one harmonic atom this moves the atom to the
center of its well plus :math:`\mathrm{sinc}(\Delta t\,\Omega_i)` times
its displacement: the fast vibration is filtered out of the positions at
which the slow force is sampled.  The outer kicks then apply
:math:`A'(\mathbf{x})^T (\mathbf{F} - \mathbf{F}_{in})(\mathbf{A})`,
with :math:`A' = I - D H_{in}(\mathbf{x})`; the product with the Hessian
of the inner force is taken by central differences of the inner force
(three more inner-force evaluations per timestep).  The resulting force
is the gradient of :math:`V_{in}(\mathbf{x}) + V_{slow}(\mathbf{A}(\mathbf{x}))`,
so the method stays symplectic.  The potential energy that LAMMPS reports
is the teacher's at :math:`\mathbf{A}`; the fix outputs
:math:`V_{in}(\mathbf{x}) - V_{in}(\mathbf{A})` as its global vector
(see below), and *etotal* plus it is the energy conserved without a
thermostat.  The first half kick of a run is not mollified.

Pair styles that set atom charges at every force evaluation (such as
latent-Ewald machine-learned potentials) are supported: the charges of
the actual configuration are restored after each finite-difference
evaluation.

Restart, fix_modify, output, run start/stop, minimize info
""""""""""""""""""""""""""""""""""""""""""""""""""""""""""

This fix writes the cumulative thermostat energy, the state of the
random-number generator of every processor, and its harmonic model (the
reference positions and forces, the force constants, and with a student the
student's model) to :doc:`binary restart files <restart>`.  A run restarted
with the same fix ID, style and settings continues as the same run split
by two :doc:`run <run>` commands: the model is neither built again nor
read from a *read* file (and no *write* file is written).  On a different
number of processors the thermostat noise continues with new random
numbers (with a warning).  The harmonic model can also be saved with
*write* and read back with *read*.  None of the :doc:`fix_modify
<fix_modify>` options apply.
This fix computes a global scalar, the cumulative energy change from the
thermostat (as :doc:`fix baoab <fix_baoab>`), and a global vector of
length 1, :math:`V_{in}(\mathbf{x}) - V_{in}(\mathbf{A}(\mathbf{x}))` with
*mollify* *yes* (evaluated when requested, by Simpson's rule along
:math:`\mathbf{A} \to \mathbf{x}`) and 0 otherwise; it is extensive, in
energy units.  The *start* and *stop* keywords
of the :doc:`run <run>` command ramp the target temperature.  This fix
is not invoked during :doc:`energy minimization <minimize>`.

Restrictions
""""""""""""

This fix is part of the TETHER package.  It is only enabled if LAMMPS
was built with that package.  See the :doc:`Build package
<Build_package>` page for more info.

The fix must be applied to group *all*.  It requires consecutive atom
IDs, :doc:`atom_modify map <atom_modify>`, and that all atoms coupled by
the model are within the ghost-atom cutoff (which holds for the default
*cut*).  The model is stored on every processor, which limits system
sizes to some ten thousand atoms.  The model is fixed for the whole run.

Related commands
""""""""""""""""

:doc:`fix baoab <fix_baoab>`,
:doc:`fix baoab/tether <fix_baoab_tether>`,
:doc:`fix baoab/molblock <fix_baoab_molblock>`,
:doc:`run_style respa <run_style>`

Default
"""""""

*inner* = 0, *cut* = the pair style cutoff, *eps* = 0.001 Angstrom,
no *read* or *write* file, no student, *inner_force* = *harmonic*
without a student and *graft* with one, *middle* = 0, *mollify* = *no*.

----------

.. _Izaguirre1:

**(Izaguirre)** J. A. Izaguirre, S. Reich, and R. D. Skeel, J Chem Phys,
110, 9853 (1999).
