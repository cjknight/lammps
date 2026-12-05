/* ----------------------------------------------------------------------
   LAMMPS - Large-scale Atomic/Molecular Massively Parallel Simulator
   https://www.lammps.org/, Sandia National Laboratories

   Copyright (2003) Sandia Corporation.  Under the terms of Contract
   DE-AC04-94AL85000 with Sandia Corporation, the U.S. Government retains
   certain rights in this software.  This software is distributed under
   the GNU General Public License.

   See the README file in the top-level LAMMPS directory.
------------------------------------------------------------------------- */

#include "fix_baoab_molblock.h"

#include "accelerator_kokkos.h"
#include "angle.h"
#include "atom.h"
#include "bond.h"
#include "comm.h"
#include "dihedral.h"
#include "domain.h"
#include "error.h"
#include "fix.h"
#include "force.h"
#include "group.h"
#include "improper.h"
#include "integrate.h"
#include "kspace.h"
#include "math_eigen.h"
#include "math_eigen_impl.h"
#include "math_const.h"
#include "memory.h"
#include "modify.h"
#include "neigh_list.h"
#include "neighbor.h"
#include "output.h"
#include "pair.h"
#include "platform.h"
#include "random_mars.h"
#include "update.h"

#include <cstdint>
#include <array>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>
#include <unordered_map>
#include <unordered_set>
#include <vector>

using namespace LAMMPS_NS;
using namespace FixConst;

/* ---------------------------------------------------------------------- */

FixBAOABMolblock::FixBAOABMolblock(LAMMPS *lmp, int narg, char **arg) :
    FixBAOABTetherBase(lmp, narg, arg, "Fix baoab/molblock"), mb_state(nullptr), mb_anc(nullptr), mb_term(nullptr), mb_topo(nullptr), mb_ke(nullptr)
{
  // outputs: global vector [1] = corrected kinetic temperature of the fix group, per-atom vector =
  // corrected kinetic energy (see mb_final_integrate())
  vector_flag = 1;
  size_vector = 1;
  extvector = 0;
  peratom_flag = 1;
  size_peratom_cols = 0;
  peratom_freq = 1;
  mb_ngroup = 0;
  theta = -1.0;
  refresh_every = -1;
  heff_samples = 0;
  gamma_soft = 0.0;
  gamma_soft_was_set = 0;
  mb_verbose = 0;
  mb_average = 0;
  mb_inner_user = 0;
  mb_nin = 1;
  mb_wmax = 0.0;
  mb_last_refresh = -1;
  mb_step = 0;
  mb_nicmax = mb_ss = mb_bpa = mb_apa = mb_commflag = mb_probe_size = mb_nmax = 0;
  mb_ts = mb_anybig = mb_anchored = mb_tw = mb_sized = 0;
  mb_detect = -1;
  mb_ndrop = 0;
  mb_wbig = 0.0;

  int iarg = 7;
  while (iarg < narg) {
    if (strcmp(arg[iarg], "theta") == 0) {
      if (iarg + 2 > narg) utils::missing_cmd_args(FLERR, "fix baoab/molblock theta", error);
      theta = utils::numeric(FLERR, arg[iarg + 1], false, lmp);
      iarg += 2;
    } else if (strcmp(arg[iarg], "refresh") == 0) {
      if (iarg + 2 > narg) utils::missing_cmd_args(FLERR, "fix baoab/molblock refresh", error);
      refresh_every = utils::inumeric(FLERR, arg[iarg + 1], false, lmp);
      iarg += 2;
    } else if (strcmp(arg[iarg], "heff_samples") == 0) {
      if (iarg + 2 > narg) utils::missing_cmd_args(FLERR, "fix baoab/molblock heff_samples", error);
      heff_samples = utils::inumeric(FLERR, arg[iarg + 1], false, lmp);
      if (heff_samples < 0)
        error->all(FLERR, iarg + 1, "Fix baoab/molblock heff_samples must be >= 0");
      iarg += 2;
    } else if (strcmp(arg[iarg], "gamma_soft") == 0) {
      if (iarg + 2 > narg) utils::missing_cmd_args(FLERR, "fix baoab/molblock gamma_soft", error);
      gamma_soft = utils::numeric(FLERR, arg[iarg + 1], false, lmp);
      if (gamma_soft < 0.0) error->all(FLERR, iarg + 1, "Fix baoab/molblock gamma_soft must be >= 0");
      gamma_soft_was_set = 1;
      iarg += 2;
    } else if (strcmp(arg[iarg], "eps") == 0) {
      if (iarg + 2 > narg) utils::missing_cmd_args(FLERR, "fix baoab/molblock eps", error);
      eps = utils::numeric(FLERR, arg[iarg + 1], false, lmp);
      if (eps <= 0.0) error->all(FLERR, iarg + 1, "Fix baoab/molblock eps must be > 0");
      eps_was_set = 1;
      iarg += 2;
    } else if (strcmp(arg[iarg], "inner") == 0) {
      if (iarg + 2 > narg) utils::missing_cmd_args(FLERR, "fix baoab/molblock inner", error);
      mb_inner_user = utils::inumeric(FLERR, arg[iarg + 1], false, lmp);
      if (mb_inner_user < 0) error->all(FLERR, iarg + 1, "Fix baoab/molblock inner must be >= 0");
      iarg += 2;
    } else if (strcmp(arg[iarg], "bonds") == 0) {
      if (iarg + 2 > narg) utils::missing_cmd_args(FLERR, "fix baoab/molblock bonds", error);
      if (strcmp(arg[iarg + 1], "data") == 0) mb_detect = 0;
      else if (strcmp(arg[iarg + 1], "detect") == 0) mb_detect = 1;
      else error->all(FLERR, iarg + 1, "Fix baoab/molblock bonds must be data or detect");
      iarg += 2;
    } else if (strcmp(arg[iarg], "average") == 0) {
      // EXPERIMENT (workloads/airebo_polyethylene): see mb_avg
      if (iarg + 2 > narg) utils::missing_cmd_args(FLERR, "fix baoab/molblock average", error);
      mb_average = utils::logical(FLERR, arg[iarg + 1], false, lmp);
      iarg += 2;
    } else if (strcmp(arg[iarg], "verbose") == 0) {
      if (iarg + 2 > narg) utils::missing_cmd_args(FLERR, "fix baoab/molblock verbose", error);
      mb_verbose = utils::logical(FLERR, arg[iarg + 1], false, lmp);
      iarg += 2;
    } else {
      error->all(FLERR, iarg, "Unknown fix baoab/molblock keyword {}", arg[iarg]);
    }
  }
  if (theta <= 0.0) error->all(FLERR, "Fix baoab/molblock theta must be given and > 0");
  if (refresh_every <= 0) error->all(FLERR, "Fix baoab/molblock refresh must be given and > 0");
  // bonds and angles: those of the data file if it has any, else detected from the probes
  const bool has_bonds = (atom->molecular == Atom::MOLECULAR) && (atom->nbonds > 0);
  if (mb_detect < 0) mb_detect = has_bonds ? 0 : 1;
  if (!mb_detect && !has_bonds)
    error->all(FLERR, "Fix baoab/molblock bonds data requires a system with bonds");

  // molblock per-atom molecule state, sized for the largest set of bonds and angles any one atom
  // takes part in, counting each angle twice (a near-linear angle becomes two bend coordinates; a
  // molecule with more is rejected at its first refresh). With detected bonds: for the largest
  // molecule allowed, until the first detection
  {
    int nicmax = 0;
    if (!mb_detect)
      for (int i = 0; i < atom->nlocal; i++) {
        int n = atom->num_bond ? atom->num_bond[i] : 0;
        if (atom->num_angle) n += 2 * atom->num_angle[i];
        nicmax = MAX(nicmax, n);
      }
    MPI_Allreduce(&nicmax, &mb_nicmax, 1, MPI_INT, MPI_MAX, world);
    mb_nicmax = MAX(1, MIN(mb_nicmax, MBN));
    if (mb_detect) mb_nicmax = MBN;
    mb_ss = 1 + 8 + 2 * MBA + 8 * mb_nicmax + 6 * mb_nicmax * mb_nicmax;
    mb_bpa = mb_detect ? MBDB : MAX(1, atom->bond_per_atom);
    mb_apa = mb_detect ? MBDA : (atom->num_angle ? MAX(1, atom->angle_per_atom) : 0);
    const int MBMAX = MOLPART;
    mb_probe_size = 9 + MBMAX * 11 + 1 + 1 + mb_bpa + 1 + 3 * mb_apa;
    comm_forward = MAX(comm_forward, MAX(6, mb_probe_size));
    comm_border = mb_ss;
    mb_ts = 1 + 2 * (mb_bpa + mb_apa);
    mb_tw = 3 + mb_bpa + 3 * mb_apa;
    maxexchange += 1 + mb_ss + mb_ts + mb_tw;
  }

  FixBAOABMolblock::grow_arrays(atom->nmax);
  atom->add_callback(Atom::GROW);
  atom->add_callback(Atom::BORDER);
}

/* ---------------------------------------------------------------------- */

FixBAOABMolblock::~FixBAOABMolblock()
{
  if (copymode) return;
  atom->delete_callback(id, Atom::GROW);
  atom->delete_callback(id, Atom::BORDER);
  memory->destroy(mb_state);
  memory->destroy(mb_anc);
  memory->destroy(mb_term);
  memory->destroy(mb_topo);
  memory->destroy(mb_ke);
}

/* ---------------------------------------------------------------------- */

void FixBAOABMolblock::init()
{
  FixBAOAB::init();

  // the frictions must act on a timescale longer than one step (damp and gamma_soft are in the
  // run's time units, so a value copied between unit systems is off by orders of magnitude);
  // gamma_soft defaults to 1/damp
  if (!gamma_soft_was_set) gamma_soft = gamma;
  double dt = update->dt;
  if (gamma * dt > 1.0)
    error->all(FLERR, Error::NOLASTLINE, "Fix baoab/molblock damp {} is shorter than one timestep "
               "({}): the thermostat would re-randomize velocities every step. damp is in the "
               "run's time units; a typical choice is about 100 times the timestep, here {}",
               1.0 / gamma, dt, 100.0 * dt);
  if (gamma_soft * dt > 1.0)
    error->all(FLERR, Error::NOLASTLINE, "Fix baoab/molblock gamma_soft {} (1/time) exceeds 1 per "
               "timestep ({}): the thermostat would re-randomize velocities every step",
               gamma_soft, dt);

  // probe displacement: a small fraction of the neighbor skin unless given
  if (!eps_was_set) eps = 1.0e-4 * neighbor->skin;
  if (eps <= 0.0)
    error->all(FLERR, Error::NOLASTLINE, "Fix baoab/molblock eps must be > 0 (the neighbor skin "
               "is 0: set eps explicitly)");

  // a pair style with neither per-atom force routine (most many-body potentials): the probes
  // displace one atom at a time and recompute all forces instead, 6 force evaluations per atom
  if (force->pair && !force->pair->has_local_partial_force && !force->pair->single_enable) {
    if (comm->nprocs > 1)
      error->all(FLERR, Error::NOLASTLINE, "Fix baoab/molblock: pair style {} cannot give the "
                 "force on a single atom, so the force constants are measured by recomputing "
                 "all forces, which is supported on one processor only", force->pair_style);
    force_eval_full = 1;
    full_force_owner_image = 1;
    if (mb_verbose && (comm->me == 0))
      utils::logmesg(lmp, "MOLBLOCK: pair style {} cannot give the force on a single atom; force "
                     "constants are measured by recomputing all forces (6 force evaluations per "
                     "atom at each measurement)\n", force->pair_style);
  }
  init_probe_kernels();
  mb_ngroup = group->count(igroup);
  // the list is read only by the curvature probes at a refresh, so it is occasional and built
  // on demand (rebuilding it with every pair list cost about as much as the pair list itself)
  neighbor->add_request(this, NeighConst::REQ_FULL | NeighConst::REQ_OCCASIONAL);
}

/* ---------------------------------------------------------------------- */

void FixBAOABMolblock::initial_integrate(int /*vflag*/)
{
  compute_target();
  mb_initial_integrate();
}

/* ---------------------------------------------------------------------- */

void FixBAOABMolblock::final_integrate()
{
  mb_final_integrate();
}

/* ---------------------------------------------------------------------- */

double FixBAOABMolblock::memory_usage()
{
  double bytes = (double) atom->nmax * (mb_ss * sizeof(double) + sizeof(tagint));
  bytes += (double) mbmols.capacity() * sizeof(MBMol);
  bytes += (double) (mb_Hown.capacity() + mb_X.capacity()) * sizeof(double);
  return bytes;
}

/* ---------------------------------------------------------------------- */

void FixBAOABMolblock::grow_arrays(int nmax)
{
  // molecule state must survive a mid-run grow (more ghosts): clear only the new rows
  memory->grow(mb_state, nmax, mb_ss, "baoab/molblock:mb_state");
  memory->grow(mb_anc, nmax, "baoab/molblock:mb_anc");
  memory->grow(mb_term, nmax, mb_ts, "baoab/molblock:mb_term");
  memory->grow(mb_topo, nmax, mb_tw, "baoab/molblock:mb_topo");
  memory->grow(mb_ke, nmax, "baoab/molblock:mb_ke");
  vector_atom = mb_ke;
  for (int i = mb_nmax; i < nmax; i++) {
    mb_state[i][0] = 0.0;
    mb_anc[i] = 0;
    for (int k = 0; k < mb_ts; k++) mb_term[i][k] = 0.0;
    for (int k = 0; k < mb_tw; k++) mb_topo[i][k] = 0;
    mb_ke[i] = 0.0;
  }
  mb_nmax = MAX(mb_nmax, nmax);
}

/* ---------------------------------------------------------------------- */

void FixBAOABMolblock::copy_arrays(int i, int j, int /*delflag*/)
{
  mb_anc[j] = mb_anc[i];
  for (int k = 0; k < mb_ts; k++) mb_term[j][k] = mb_term[i][k];
  for (int k = 0; k < mb_tw; k++) mb_topo[j][k] = mb_topo[i][k];
  if (mb_state[i][0] != 0.0)
    for (int k = 0; k < mb_ss; k++) mb_state[j][k] = mb_state[i][k];
  else
    mb_state[j][0] = 0.0;
}

/* ---------------------------------------------------------------------- */

int FixBAOABMolblock::pack_exchange(int i, double *buf)
{
  int m = 0;
  buf[m++] = ubuf(mb_anc[i]).d;
  if (mb_state[i][0] != 0.0)
    for (int k = 0; k < mb_ss; k++) buf[m++] = mb_state[i][k];
  else
    buf[m++] = 0.0;
  for (int k = 0; k < mb_ts; k++) buf[m++] = mb_term[i][k];
  for (int k = 0; k < mb_tw; k++) buf[m++] = ubuf(mb_topo[i][k]).d;
  return m;
}

/* ---------------------------------------------------------------------- */

int FixBAOABMolblock::unpack_exchange(int nlocal, double *buf)
{
  int m = 0;
  mb_anc[nlocal] = (tagint) ubuf(buf[m++]).i;
  mb_state[nlocal][0] = buf[m++];
  if (mb_state[nlocal][0] != 0.0)
    for (int k = 1; k < mb_ss; k++) mb_state[nlocal][k] = buf[m++];
  for (int k = 0; k < mb_ts; k++) mb_term[nlocal][k] = buf[m++];
  for (int k = 0; k < mb_tw; k++) mb_topo[nlocal][k] = (tagint) ubuf(buf[m++]).i;
  return m;
}

/* ----------------------------------------------------------------------
   forward comm: velocities and forces (once per outer step), or the refresh probe data
------------------------------------------------------------------------- */

int FixBAOABMolblock::pack_forward_comm(int n, int *list, double *buf, int /*pbc_flag*/,
                                        int * /*pbc*/)
{
  int m = 0;
  if (mb_commflag == 1) {
    for (int i = 0; i < n; i++) {
      int j = list[i];
      for (int k = 0; k < 3; k++) buf[m++] = atom->v[j][k];
      for (int k = 0; k < 3; k++) buf[m++] = atom->f[j][k];
    }
    return m;
  }
  if ((mb_commflag == 3) || (mb_commflag == 4)) {
    for (int i = 0; i < n; i++) {
      int j = list[i];
      for (int k = 0; k < 3; k++) buf[m++] = mb_dx[(size_t) j * 3 + k];
    }
    return m;
  }
  if (mb_commflag == 5) {
    for (int i = 0; i < n; i++) {
      int j = list[i];
      buf[m++] = mb_nbt[j];
      for (int k = 0; k < mb_bpa; k++) buf[m++] = ubuf(mb_btop[(size_t) j * mb_bpa + k]).d;
      buf[m++] = mb_nat[j];
      for (int k = 0; k < 3 * mb_apa; k++) buf[m++] = ubuf(mb_atop[(size_t) j * 3 * mb_apa + k]).d;
    }
    return m;
  }
  if (mb_commflag == 2) {
    const int MBMAX = MOLPART;
    for (int i = 0; i < n; i++) {
      int j = list[i];
      for (int k = 0; k < 9; k++) buf[m++] = mb_Hown[(size_t) j * 9 + k];
      for (int k = 0; k < MBMAX * 9; k++) buf[m++] = mb_X[(size_t) j * MBMAX * 9 + k];
      for (int k = 0; k < MBMAX; k++) buf[m++] = ubuf(mb_tag[(size_t) j * MBMAX + k]).d;
      for (int k = 0; k < MBMAX; k++) buf[m++] = mb_K[(size_t) j * MBMAX + k];
      buf[m++] = mb_n[j];
      buf[m++] = mb_nbt[j];
      for (int k = 0; k < mb_bpa; k++) buf[m++] = ubuf(mb_btop[(size_t) j * mb_bpa + k]).d;
      buf[m++] = mb_nat[j];
      for (int k = 0; k < 3 * mb_apa; k++) buf[m++] = ubuf(mb_atop[(size_t) j * 3 * mb_apa + k]).d;
    }
  }
  return m;
}

/* ---------------------------------------------------------------------- */

void FixBAOABMolblock::unpack_forward_comm(int n, int first, double *buf)
{
  int m = 0;
  int last = first + n;
  if (mb_commflag == 1) {
    for (int i = first; i < last; i++) {
      for (int k = 0; k < 3; k++) atom->v[i][k] = buf[m++];
      for (int k = 0; k < 3; k++) atom->f[i][k] = buf[m++];
    }
    return;
  }
  if (mb_commflag == 4) {
    for (int i = first; i < last; i++)
      for (int k = 0; k < 3; k++) mb_dx[(size_t) i * 3 + k] = buf[m++];
    return;
  }
  if (mb_commflag == 3) {
    // substep displacement of the atoms of large molecules (zero for all other atoms)
    for (int i = first; i < last; i++)
      for (int k = 0; k < 3; k++) {
        mb_dx[(size_t) i * 3 + k] = buf[m];
        atom->x[i][k] += buf[m++];
      }
    return;
  }
  if (mb_commflag == 5) {
    for (int i = first; i < last; i++) {
      mb_nbt[i] = (int) buf[m++];
      for (int k = 0; k < mb_bpa; k++) mb_btop[(size_t) i * mb_bpa + k] = (tagint) ubuf(buf[m++]).i;
      mb_nat[i] = (int) buf[m++];
      for (int k = 0; k < 3 * mb_apa; k++)
        mb_atop[(size_t) i * 3 * mb_apa + k] = (tagint) ubuf(buf[m++]).i;
    }
    return;
  }
  if (mb_commflag == 2) {
    const int MBMAX = MOLPART;
    for (int i = first; i < last; i++) {
      for (int k = 0; k < 9; k++) mb_Hown[(size_t) i * 9 + k] = buf[m++];
      for (int k = 0; k < MBMAX * 9; k++) mb_X[(size_t) i * MBMAX * 9 + k] = buf[m++];
      for (int k = 0; k < MBMAX; k++) mb_tag[(size_t) i * MBMAX + k] = (tagint) ubuf(buf[m++]).i;
      for (int k = 0; k < MBMAX; k++) mb_K[(size_t) i * MBMAX + k] = buf[m++];
      mb_n[i] = (int) buf[m++];
      mb_nbt[i] = (int) buf[m++];
      for (int k = 0; k < mb_bpa; k++) mb_btop[(size_t) i * mb_bpa + k] = (tagint) ubuf(buf[m++]).i;
      mb_nat[i] = (int) buf[m++];
      for (int k = 0; k < 3 * mb_apa; k++)
        mb_atop[(size_t) i * 3 * mb_apa + k] = (tagint) ubuf(buf[m++]).i;
    }
  }
}

/* ----------------------------------------------------------------------
   ghost copies of anchor atoms get the owner's molecule state at
   every reneighboring (state of other atoms: a single 0 flag)
------------------------------------------------------------------------- */

int FixBAOABMolblock::pack_border(int n, int *list, double *buf)
{
  int m = 0;
  for (int i = 0; i < n; i++) {
    int j = list[i];
    if (mb_state[j][0] != 0.0)
      for (int k = 0; k < mb_ss; k++) buf[m++] = mb_state[j][k];
    else
      buf[m++] = 0.0;
  }
  return m;
}

/* ---------------------------------------------------------------------- */

int FixBAOABMolblock::unpack_border(int n, int first, double *buf)
{
  int m = 0;
  int last = first + n;
  for (int i = first; i < last; i++) {
    mb_state[i][0] = buf[m++];
    if (mb_state[i][0] != 0.0)
      for (int k = 1; k < mb_ss; k++) mb_state[i][k] = buf[m++];
    mb_anc[i] = 0;
  }
  return m;
}

/* ----------------------------------------------------------------------
   molblock (auto-RESPA): impulse multiple time stepping for the stiff
   internal motion of small bonded molecules, with the fast force field
   built from the measured Hessian instead of from a force-field split.

   A molecule is an atom plus its bond/angle partners (at most MBA atoms),
   owned by its lowest-tag atom; all its atoms must be local (serial or
   whole-molecule-per-rank). At each refresh (mb_refresh):
   - assemble the molecular Hessian from the per-atom own/cross blocks
     refresh_one_atom() measures (same collection as molblock_diag);
   - if any internal mode (span of the molecule's bond/angle gradients) has
     omega*dt > theta, all its bonds and angles form the fast set s;
   - Wilson GF force constants F of s from that Hessian and the raw forces
     (mb_gf_forceconst); the fastest GF frequency sets the substep count.
   The fast potential is V_fast = 1/2 (s - s0)^T F (s - s0), with the
   reference s0 anchored once at the molecule's first Newton center and kept
   for the rest of the run. Each outer step (consistent splitting):
     B_slow(dt/2) [ B_fast(h/2) A(h) B_fast(h/2) ]^n (O over dt mid-loop) B_slow(dt/2)
   with slow force f - f_fast. When F is refreshed, the step in progress
   keeps its old F through its closing kick and the new F takes over at the
   start of the next step, so every outer step uses a single split.
   Changes nothing unless "molblock yes" is given.
------------------------------------------------------------------------- */

// local indices of molecule M's atoms (owned, else the ghost image nearest an owned member) and
// their positions relative to its COM (minimum image); false if no member is owned or one is missing
bool FixBAOABMolblock::mb_locate(const MBMol &M, int *loc, double (*xr)[3]) const
{
  double **x = atom->x;
  int nlocal = atom->nlocal;
  int iref = -1;
  for (int a = 0; a < M.n; a++) {
    loc[a] = atom->map(M.tag[a]);
    if (loc[a] < 0) return false;
    if ((loc[a] < nlocal) && (iref < 0)) iref = loc[a];
  }
  if (iref < 0) return false;
  double xa[MBA][3];
  for (int a = 0; a < M.n; a++) {
    if (loc[a] >= nlocal) loc[a] = domain->closest_image(iref, loc[a]);
    for (int k = 0; k < 3; k++) xa[a][k] = x[loc[a]][k];
  }
  mb_rel(M, xa, xr);
  return true;
}

// positions xr relative to the COM of molecule M from its atoms' absolute positions xa
void FixBAOABMolblock::mb_rel(const MBMol &M, const double (*xa)[3], double (*xr)[3]) const
{
  double com[3] = {0, 0, 0}, mt = 0.0;
  for (int a = 0; a < M.n; a++) {
    double d[3] = {xa[a][0] - xa[0][0], xa[a][1] - xa[0][1], xa[a][2] - xa[0][2]};
    domain->minimum_image(FLERR, d);
    for (int k = 0; k < 3; k++) {
      xr[a][k] = d[k];
      com[k] += M.m[a] * d[k];
    }
    mt += M.m[a];
  }
  for (int a = 0; a < M.n; a++)
    for (int k = 0; k < 3; k++) xr[a][k] -= com[k] / mt;
}

// persistent molecule state <-> flat per-atom buffer (layout fixed by mb_nicmax)
int FixBAOABMolblock::mb_pack(const MBMol &M, double *buf) const
{
  int m = 0, nc = M.nic, L = mb_nicmax;
  buf[m++] = 1.0;
  buf[m++] = M.n;
  buf[m++] = nc;
  buf[m++] = M.nm;
  buf[m++] = M.have_s0 ? 1.0 : 0.0;
  buf[m++] = M.pending ? 1.0 : 0.0;
  buf[m++] = M.nd;
  buf[m++] = M.hprev ? 1.0 : 0.0;
  buf[m++] = M.has_mom ? 1.0 : 0.0;
  for (int a = 0; a < MBA; a++) buf[m++] = (a < M.n) ? ubuf(M.tag[a]).d : 0.0;
  for (int a = 0; a < MBA; a++) buf[m++] = (a < M.n) ? M.m[a] : 0.0;
  for (int q = 0; q < L; q++) {
    bool in = q < nc;
    buf[m++] = in ? M.ic_type[q] : 0;
    for (int k = 0; k < 3; k++) buf[m++] = in ? M.ic_at[q][k] : 0;
    buf[m++] = in ? M.sig0[q] : 0.0;
    buf[m++] = in ? M.sprev[q] : 0.0;
    buf[m++] = in ? M.pprev[q] : 0.0;
    buf[m++] = (q < M.nm) ? M.w[q] : 0.0;
  }
  const double(*mats[6])[MBN] = {M.Fic, M.Fold, M.dss, M.dps, M.Sss, M.Sps};
  for (auto mat : mats)
    for (int q = 0; q < L; q++)
      for (int r = 0; r < L; r++) buf[m++] = ((q < nc) && (r < nc)) ? mat[q][r] : 0.0;
  return m;
}

void FixBAOABMolblock::mb_unpack(MBMol &M, const double *buf) const
{
  int m = 1, L = mb_nicmax;
  M.n = (int) buf[m++];
  M.nic = (int) buf[m++];
  M.nm = (int) buf[m++];
  M.have_s0 = buf[m++] != 0.0;
  M.pending = buf[m++] != 0.0;
  M.nd = (int) buf[m++];
  M.hprev = buf[m++] != 0.0;
  M.has_mom = buf[m++] != 0.0;
  for (int a = 0; a < MBA; a++) M.tag[a] = (tagint) ubuf(buf[m++]).i;
  for (int a = 0; a < MBA; a++) M.m[a] = buf[m++];
  for (int q = 0; q < L; q++) {
    M.ic_type[q] = (int) buf[m++];
    for (int k = 0; k < 3; k++) M.ic_at[q][k] = (int) buf[m++];
    M.sig0[q] = buf[m++];
    M.sprev[q] = buf[m++];
    M.pprev[q] = buf[m++];
    M.w[q] = buf[m++];
  }
  double(*mats[6])[MBN] = {M.Fic, M.Fold, M.dss, M.dps, M.Sss, M.Sps};
  for (auto mat : mats)
    for (int q = 0; q < L; q++)
      for (int r = 0; r < L; r++) mat[q][r] = buf[m++];
  M.valid = false;
}

// this rank's molecule copies: one per molecule with an owned atom, state read from its anchor
void FixBAOABMolblock::mb_gather()
{
  int nlocal = atom->nlocal;
  tagint *tag = atom->tag;
  mbmols.clear();
  mb_aidx.clear();
  // a ghost anchor's state is kept on its image nearest the molecule's lowest-ID owned atom (owned
  // atoms of one molecule can sit in different periodic images, so "nearest an owned atom" alone is
  // ambiguous); mb_refresh() uses the same rule
  std::unordered_map<tagint, int> first;
  std::vector<tagint> order;
  for (int i = 0; i < nlocal; i++) {
    tagint t = mb_anc[i];
    if (t == 0) continue;
    auto it = first.find(t);
    if (it == first.end()) {
      first[t] = i;
      order.push_back(t);
    } else if (tag[i] < tag[it->second]) {
      it->second = i;
    }
  }
  for (tagint t : order) {
    int i = first[t];
    int j = atom->map(t);
    if (j >= nlocal) j = domain->closest_image(i, j);
    if ((j < 0) || (mb_state[j][0] == 0.0))
      error->one(FLERR, "Fix baoab/molblock: the molecule of atom ID {} is not fully within "
                 "this processor's ghost atoms; increase the communication cutoff (comm_modify cutoff)",
                 tag[i]);
    MBMol M;
    mb_unpack(M, mb_state[j]);
    mbmols.push_back(M);
    mb_aidx.push_back(j);
  }
}

// write each copy's state back to its anchor (owned or ghost) and the anchor tag to owned members
void FixBAOABMolblock::mb_scatter()
{
  int nlocal = atom->nlocal;
  for (size_t k = 0; k < mbmols.size(); k++) {
    const MBMol &M = mbmols[k];
    mb_pack(M, mb_state[mb_aidx[k]]);
    for (int a = 0; a < M.n; a++) {
      int j = atom->map(M.tag[a]);
      if ((j >= 0) && (j < nlocal)) mb_anc[j] = M.tag[0];
    }
  }
}

// thermostat noise keyed by (seed, atom ID, step, component): every copy of a molecule draws the
// same numbers on every rank, and results do not depend on the number of processors
static inline uint64_t mb_mix(uint64_t z)
{
  z += 0x9e3779b97f4a7c15ULL;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

double FixBAOABMolblock::mb_gauss(tagint tag, int k) const
{
  uint64_t h = mb_mix(mb_mix(mb_mix((uint64_t) seed) ^ (uint64_t) tag) ^ (uint64_t) update->ntimestep);
  uint64_t a = mb_mix(h ^ (uint64_t) (2 * k + 1)), b = mb_mix(h ^ (uint64_t) (2 * k + 2));
  const double inv53 = 1.0 / 9007199254740992.0;
  double u1 = ((double) (a >> 11) + 0.5) * inv53;
  double u2 = (double) (b >> 11) * inv53;
  return sqrt(-2.0 * log(u1)) * cos(2.0 * MathConst::MY_PI * u2);
}

// small dense solve A x = b (Gaussian elimination, partial pivoting); b overwritten by x
template <int W> static bool mb_solve(int n, double (*A)[W], double *b)
{
  for (int k = 0; k < n; k++) {
    int p = k;
    for (int i = k + 1; i < n; i++)
      if (fabs(A[i][k]) > fabs(A[p][k])) p = i;
    if (fabs(A[p][k]) < 1.0e-300) return false;
    if (p != k) {
      for (int j = 0; j < n; j++) std::swap(A[k][j], A[p][j]);
      std::swap(b[k], b[p]);
    }
    for (int i = k + 1; i < n; i++) {
      double f = A[i][k] / A[k][k];
      for (int j = k; j < n; j++) A[i][j] -= f * A[k][j];
      b[i] -= f * b[k];
    }
  }
  for (int k = n - 1; k >= 0; k--) {
    double s = b[k];
    for (int j = k + 1; j < n; j++) s -= A[k][j] * b[j];
    b[k] = s / A[k][k];
  }
  return true;
}

static int mb_lin_axis(const double (*xr)[3], int a, int c, double *e);

// EXPERIMENT (keyword average yes; workloads/airebo_polyethylene): running sums of the probed blocks
// dF_j/dx_i of every pair of atom IDs (and of each atom's own block), over all probes of this process,
// in the fixed frame of the box. With it, bonds are detected and force constants fitted from the mean
// second derivatives and not from one snapshot. Kept outside the fix so that a first fix can collect
// the snapshots at a small timestep and a second one use them. One processor, 32-bit atom IDs, no
// rotation of the molecules between the snapshots: not for production.
static std::unordered_map<uint64_t, std::array<double, 10>> mb_avg;
static int mb_avg_rounds = 0;

void FixBAOABMolblock::mb_refresh()
{
  const int MBMAX = MOLPART;
  int nlocal = atom->nlocal;
  int *mask = atom->mask;
  double **x = atom->x;
  double *mass = atom->mass;
  double *rmass = atom->rmass;
  int *type = atom->type;

  // probes of the owned atoms, then the probe data and bond/angle lists of all atoms to the ghosts
  int nall = nlocal + atom->nghost;
  mb_Hown.assign((size_t) nall * 9, 0.0);
  mb_X.assign((size_t) nall * MBMAX * 9, 0.0);
  mb_tag.assign((size_t) nall * MBMAX, 0);
  mb_n.assign(nall, 0);
  mb_btop.assign((size_t) nall * mb_bpa, 0);
  mb_atop.assign((size_t) nall * 3 * mb_apa, 0);
  mb_nbt.assign(nall, 0);
  mb_nat.assign(nall, 0);
  if (list) neighbor->build_one(list);    // occasional under molblock, see init()
  if (mb_average && mb_detect && (comm->me == 0))
    utils::logmesg(lmp, "MOLBLOCK average: probe round {} of this process\n", ++mb_avg_rounds);
  mb_K.assign((size_t) nall * MBMAX, 0.0);
  for (int i = 0; i < nlocal; i++) {
    if (!(mask[i] & groupbit)) continue;
    double xi[3] = {x[i][0], x[i][1], x[i][2]};
    double H[3][3];
    int jnum, nb;
    int *jlist;
    std::vector<double> Hc, Hcb;
    std::vector<tagint> bt;
    probe_atom(i, xi, true, true, H, jnum, jlist, Hc, bt, Hcb, nb);
    if (mb_detect)
      mb_candidates(i, H, jnum, jlist, Hc, nb, bt, Hcb);
    else
      collect_partners(H, jnum, jlist, Hc, nb, bt, Hcb, &mb_Hown[(size_t) i * 9],
                       &mb_X[(size_t) i * MBMAX * 9], &mb_tag[(size_t) i * MBMAX], mb_n[i]);
  }
  if (!mb_detect)
    for (int i = 0; i < nlocal; i++) {
      mb_nbt[i] = MIN(atom->num_bond[i], mb_bpa);
      for (int b = 0; b < mb_nbt[i]; b++) mb_btop[(size_t) i * mb_bpa + b] = atom->bond_atom[i][b];
      if (mb_apa) {
        mb_nat[i] = MIN(atom->num_angle[i], mb_apa);
        for (int b = 0; b < mb_nat[i]; b++) {
          tagint *t = &mb_atop[(size_t) i * 3 * mb_apa + 3 * b];
          t[0] = atom->angle_atom1[i][b];
          t[1] = atom->angle_atom2[i][b];
          t[2] = atom->angle_atom3[i][b];
        }
      }
    }
  mb_commflag = 2;
  comm->forward_comm(this, mb_probe_size);
  mb_commflag = 0;
  if (mb_detect) mb_detect_topology();
  mb_classify();

  std::vector<MBMol> mbold;
  mbold.swap(mbmols);
  mb_aidx.clear();
  for (int i = 0; i < nall; i++) {
    mb_state[i][0] = 0.0;
    mb_anc[i] = 0;
  }
  double wmax_ref = 0.0;
  mb_member.assign(nlocal, 0);
  int nmasked = 0, nskip = 0, nmol = 0;
  for (int i = 0; i < nlocal; i++) {
    if (!(mask[i] & groupbit)) continue;
    int np = mb_n[i];
    if ((np <= 0) || mb_isbig(i)) continue;
    if (np > MBA - 1) {
      nskip++;
      continue;
    }
    // the molecule is the anchor (lowest ID) and its partners, in the anchor's own partner order so
    // that every rank's copy lists atoms and coordinates identically; built once per rank, from the
    // anchor if it is owned, else from the lowest-ID owned member
    tagint tanc = atom->tag[i];
    for (int p = 0; p < np; p++) tanc = MIN(tanc, mb_tag[(size_t) i * MBMAX + p]);
    int ja = atom->map(tanc);
    if (ja < 0) {
      if (tanc == atom->tag[i]) nskip++;
      continue;
    }
    if ((ja < nlocal) && (i != ja)) continue;
    if (ja >= nlocal) ja = domain->closest_image(i, ja);
    if (mb_n[ja] != np) {
      if (tanc == atom->tag[i]) nskip++;
      continue;
    }
    MBMol M;
    M.n = np + 1;
    M.tag[0] = tanc;
    for (int p = 0; p < np; p++) M.tag[p + 1] = mb_tag[(size_t) ja * MBMAX + p];
    int n = M.n, N = 3 * n;
    int loc[MBMAX + 1];
    bool ok = true;
    int ifirst = -1;
    for (int a = 0; a < n; a++) {
      loc[a] = atom->map(M.tag[a]);
      if (loc[a] < 0) {
        ok = false;
        continue;
      }
      if (loc[a] < nlocal) {
        if ((ifirst < 0) || (atom->tag[loc[a]] < atom->tag[ifirst])) ifirst = loc[a];
      } else {
        loc[a] = domain->closest_image(i, loc[a]);
      }
      if ((mb_n[loc[a]] != np) || !(mask[loc[a]] & groupbit)) ok = false;
    }
    if (ja < nlocal) {
      if (i != ja) continue;
    } else if (i != ifirst) {
      continue;
    }
    if (!ok) {
      if (ja < nlocal) nskip++;
      continue;
    }
    for (int a = 0; a < n; a++) M.m[a] = rmass ? rmass[loc[a]] : mass[type[loc[a]]];

    // raw Hessian, column b from atom b's own probes (see molblock_diagnostic())
    double Hm[MBN][MBN];
    for (int A = 0; A < N; A++)
      for (int B = 0; B < N; B++) Hm[A][B] = 0.0;
    for (int b = 0; b < n; b++) {
      int lb = loc[b];
      for (int r = 0; r < 3; r++)
        for (int s = 0; s < 3; s++) Hm[3 * b + r][3 * b + s] = mb_Hown[(size_t) lb * 9 + 3 * r + s];
      for (int p = 0; p < mb_n[lb]; p++) {
        tagint ta = mb_tag[(size_t) lb * MBMAX + p];
        int a = -1;
        for (int q = 0; q < n; q++)
          if (M.tag[q] == ta) a = q;
        if ((a < 0) || (a == b)) continue;
        const double *X = &mb_X[((size_t) lb * MBMAX + p) * 9];
        for (int r = 0; r < 3; r++)
          for (int s = 0; s < 3; s++) Hm[3 * a + r][3 * b + s] = -X[3 * r + s];
      }
    }

    // reference geometry and mass-weighted Hessian
    if (!mb_locate(M, loc, M.xref)) continue;
    for (int A = 0; A < N; A++)
      for (int B = 0; B < N; B++)
        M.Dref[A][B] = 0.5 * (Hm[A][B] + Hm[B][A]) / sqrt(M.m[A / 3] * M.m[B / 3]);

    // bonds and angles with all atoms inside this molecule (newton_bond off: every atom stores its
    // own; lists of ghost atoms come with the probe data)
    auto idx = [&](tagint t) {
      for (int q = 0; q < n; q++)
        if (M.tag[q] == t) return q;
      return -1;
    };
    M.nic = 0;
    for (int a = 0; a < n; a++) {
      int la = loc[a];
      for (int b = 0; b < mb_nbt[la]; b++) {
        int j = idx(mb_btop[(size_t) la * mb_bpa + b]);
        if ((j < 0) || (j <= a) || (M.nic >= MBN)) continue;
        M.ic_type[M.nic] = 0;
        M.ic_at[M.nic][0] = a;
        M.ic_at[M.nic][1] = j;
        M.nic++;
      }
      for (int b = 0; b < mb_nat[la]; b++) {
        const tagint *t = &mb_atop[(size_t) la * 3 * mb_apa + 3 * b];
        {
          int i1 = idx(t[0]), i2 = idx(t[1]), i3 = idx(t[2]);
          if ((i1 < 0) || (i2 < 0) || (i3 < 0) || (M.nic >= MBN)) continue;
          bool dup = false;
          for (int q = 0; q < M.nic; q++)
            if ((M.ic_type[q] == 1) && (M.ic_at[q][1] == i2) &&
                (((M.ic_at[q][0] == i1) && (M.ic_at[q][2] == i3)) ||
                 ((M.ic_at[q][0] == i3) && (M.ic_at[q][2] == i1))))
              dup = true;
          if (dup) continue;
          M.ic_type[M.nic] = 1;
          M.ic_at[M.nic][0] = i1;
          M.ic_at[M.nic][1] = i2;
          M.ic_at[M.nic][2] = i3;
          M.nic++;
        }
      }
    }
    // angles above 150 degrees at the refresh geometry become linear bends (two coordinates)
    for (int q = 0; q < M.nic; q++) {
      if (M.ic_type[q] != 1) continue;
      int a = M.ic_at[q][0], b = M.ic_at[q][1], cc = M.ic_at[q][2];
      double e1[3], e2[3], r1 = 0.0, r2 = 0.0, d = 0.0;
      for (int p = 0; p < 3; p++) {
        e1[p] = M.xref[a][p] - M.xref[b][p];
        e2[p] = M.xref[cc][p] - M.xref[b][p];
        r1 += e1[p] * e1[p];
        r2 += e2[p] * e2[p];
        d += e1[p] * e2[p];
      }
      if (d / sqrt(r1 * r2) > cos(150.0 * MathConst::MY_PI / 180.0)) continue;
      if (M.nic >= MBN) error->one(FLERR, "Fix baoab/molblock: molecule too large");
      for (int r = M.nic; r > q + 1; r--) {
        M.ic_type[r] = M.ic_type[r - 1];
        for (int k = 0; k < 3; k++) M.ic_at[r][k] = M.ic_at[r - 1][k];
      }
      double e[3];
      int ax = mb_lin_axis(M.xref, a, cc, e);
      M.ic_type[q] = 2 + 2 * ax;
      M.ic_type[q + 1] = 3 + 2 * ax;
      for (int k = 0; k < 3; k++) M.ic_at[q + 1][k] = M.ic_at[q][k];
      M.nic++;
      q++;
    }
    if (M.nic > mb_nicmax)
      error->one(FLERR, "Fix baoab/molblock: the molecule with atom ID {} has more bonds and "
                 "angles ({}) than any one of its atoms takes part in; this molecule shape is not "
                 "supported", M.tag[0], M.nic);

    // fast set: every bond and angle of a molecule with any stiff internal mode, else none
    if (mb_stiff_modes(M, M.xref) == 0) M.nic = 0;
    double fr[MBA][3];
    for (int a = 0; a < n; a++)
      for (int p = 0; p < 3; p++) fr[a][p] = atom->f[loc[a]][p];
    mb_gf_forceconst(M, M.xref, fr);
    mb_gf_freqs(M, M.xref);
    for (int k = 0; k < M.nm; k++) wmax_ref = MAX(wmax_ref, M.w[k]);
    if (mb_verbose && (comm->me == 0) && mbmols.empty() && (M.nic > 0) && (ja < nlocal)) {
      std::string s = fmt::format("MOLBLOCK IC force constants (molecule of atom {}):", M.tag[0]);
      for (int q = 0; q < M.nic; q++) s += fmt::format(" {:.2f}", M.Fic[q][q]);
      s += " | off-diag:";
      for (int q = 0; q < M.nic; q++)
        for (int r = q + 1; r < M.nic; r++) s += fmt::format(" {:.2f}", M.Fic[q][r]);
      utils::logmesg(lmp, s + "\n");
    }

    // same molecule as before the refresh: keep its reference s0 (re-anchoring it would change
    // the fast/slow split mid-run); the step in progress keeps its old force constants through
    // its closing kick, the new ones take over at the start of the next step
    for (auto &O : mbold) {
      if ((O.tag[0] != M.tag[0]) || (O.nic != M.nic)) continue;
      bool same = true;
      for (int q = 0; q < M.nic; q++)
        if ((MIN(O.ic_type[q], 2) != MIN(M.ic_type[q], 2)) || (O.ic_at[q][0] != M.ic_at[q][0]) ||
            (O.ic_at[q][1] != M.ic_at[q][1]))
          same = false;
      if (!same) break;
      M.have_s0 = O.have_s0;
      for (int q = 0; q < M.nic; q++) M.sig0[q] = O.sig0[q];
      M.hprev = O.hprev;
      for (int q = 0; q < M.nic; q++) {
        M.sprev[q] = O.sprev[q];
        M.pprev[q] = O.pprev[q];
      }
      if (O.have_s0) {
        M.pending = true;
        for (int q = 0; q < M.nic; q++)
          for (int r = 0; r < M.nic; r++) M.Fold[q][r] = O.pending ? O.Fold[q][r] : O.Fic[q][r];
      }
      break;
    }
    if (ja < nlocal) {
      nmol++;
      nmasked += M.nm;
    }
    for (int a = 0; a < n; a++)
      if (loc[a] < nlocal) mb_member[loc[a]] = 1;
    mbmols.push_back(M);
    mb_aidx.push_back(ja);
  }
  mb_last_refresh = mb_step;
  mb_big_refresh();
  MPI_Allreduce(&wmax_ref, &mb_wmax, 1, MPI_DOUBLE, MPI_MAX, world);
  mb_wmax = MAX(mb_wmax, mb_wbig);
  mb_nin = mb_inner_user;
  if (mb_nin == 0) {
    mb_nin = (int) ceil(mb_wmax * update->dt / 0.3);
    mb_nin = MAX(2, mb_nin + (mb_nin % 2));
  }
  int cnt[3] = {nmol, nmasked, nskip}, all[3];
  MPI_Allreduce(cnt, all, 3, MPI_INT, MPI_SUM, world);
  if (mb_verbose && (comm->me == 0))
    utils::logmesg(lmp, "MOLBLOCK refresh step {}: {} molecules, {} fast modes, {} skipped; fastest "
                   "w*dt = {:.3f}, {} inner substeps\n", mb_step, all[0], all[1], all[2],
                   mb_wmax * update->dt, mb_nin);
  if (all[2] > 0)
    error->all(FLERR, "Fix baoab/molblock: {} groups of bonded atoms could not be treated as "
               "molecules (every atom of a molecule must be linked to every other one by a bond or "
               "an angle, at most 5 atoms)", all[2]);
}

/* ----------------------------------------------------------------------
   bonds detect: the bonds and angles are not read from the data file but found from the
   measured second derivatives, for force fields that have no list of bonds (machine-learned
   potentials). The stretch stiffness of a pair of atoms is K = e^T (dF_j/dx_i) e, e the unit
   vector between them. mb_candidates() keeps, for each atom, the MOLPART stiffest pairs of its
   probe. mb_detect_topology() then calls a pair a bond if
   1. its own vibration is fast, omega*dt > theta with omega^2 = K (1/m_i + 1/m_j);
   2. it is at least 0.4 times as stiff as the stiffest pair of the less stiffly bound of its two
      atoms. Close contacts between molecules reach 0.1 to 0.3 (two water oxygens at 2.7 A against
      their O-H bonds), the bonds of a peptide are at 0.7 or more, and a single bond between two
      atoms that both carry stiffer bonds is at about 0.5. (Known limit: with a many-body potential
      the stiffness of a bond changes with the thermal motion, and real bonds fall below 0.4; see
      workloads/airebo_polyethylene/README.md);
   3. its atoms are not joined by a chain of one, two or three other pairs that are all more
      than twice as stiff (two atoms bonded to the same atom, or the ends of three bonds in a
      row, are tied to each other through those bonds, not by a bond of their own).
   Angles are the pairs of bonds that share an atom. On a peptide with a classical force field
   the rule returns exactly the bonds of the data file (85 of 85, none extra).
------------------------------------------------------------------------- */

void FixBAOABMolblock::mb_candidates(int i, const double (*H)[3], int jnum, const int *jlist,
                                     const std::vector<double> &Hc, int nb,
                                     const std::vector<tagint> &bt, const std::vector<double> &Hcb)
{
  const int MBMAX = MOLPART;
  double **x = atom->x;
  tagint *tag = atom->tag;
  for (int a = 0; a < 3; a++)
    for (int b = 0; b < 3; b++) mb_Hown[(size_t) i * 9 + 3 * a + b] = 0.5 * (H[a][b] + H[b][a]);

  // force columns of all atoms the probe reached, bonded and pairwise parts added per atom ID
  std::unordered_map<tagint, int> slot;
  std::vector<tagint> tg;
  std::vector<double> X;
  auto add = [&](tagint t, const double *col) {
    if (t == tag[i]) return;
    auto it = slot.find(t);
    int p;
    if (it == slot.end()) {
      p = (int) tg.size();
      slot[t] = p;
      tg.push_back(t);
      X.resize(X.size() + 9, 0.0);
    } else {
      p = it->second;
    }
    for (int s = 0; s < 9; s++) X[(size_t) p * 9 + s] += col[s];
  };
  for (int k = 0; k < nb; k++) add(bt[k], &Hcb[(size_t) k * 9]);
  for (int k = 0; k < jnum; k++) add(tag[jlist[k] & NEIGHMASK], &Hc[(size_t) k * 9]);
  if (mb_average) {
    auto mean = [&](tagint t, double *blk) {
      auto &A = mb_avg[((uint64_t) tag[i] << 32) | (uint64_t) t];
      for (int s = 0; s < 9; s++) {
        A[s] += blk[s];
        blk[s] = A[s] / (A[9] + 1.0);
      }
      A[9] += 1.0;
    };
    mean(tag[i], &mb_Hown[(size_t) i * 9]);
    for (int p = 0; p < (int) tg.size(); p++) mean(tg[p], &X[(size_t) p * 9]);
  }

  std::vector<std::pair<double, int>> order;
  for (int p = 0; p < (int) tg.size(); p++) {
    int j = atom->map(tg[p]);
    if (j < 0) continue;
    j = domain->closest_image(i, j);
    double e[3], r = 0.0;
    for (int c = 0; c < 3; c++) {
      e[c] = x[i][c] - x[j][c];
      r += e[c] * e[c];
    }
    r = sqrt(r);
    double K = 0.0;
    for (int a = 0; a < 3; a++)
      for (int b = 0; b < 3; b++) K += e[a] * X[(size_t) p * 9 + 3 * a + b] * e[b];
    K /= r * r;
    if (K > 0.0) order.emplace_back(-K, p);
  }
  std::sort(order.begin(), order.end());
  int np = MIN((int) order.size(), MBMAX);
  for (int q = 0; q < np; q++) {
    int p = order[q].second;
    mb_tag[(size_t) i * MBMAX + q] = tg[p];
    mb_K[(size_t) i * MBMAX + q] = -order[q].first;
    for (int s = 0; s < 9; s++) mb_X[((size_t) i * MBMAX + q) * 9 + s] = X[(size_t) p * 9 + s];
  }
  mb_n[i] = np;
}

void FixBAOABMolblock::mb_detect_topology()
{
  const int MBMAX = MOLPART;
  int nlocal = atom->nlocal;
  int *mask = atom->mask;
  double *mass = atom->mass;
  double *rmass = atom->rmass;
  int *type = atom->type;
  tagint *tag = atom->tag;
  double conv = sqrt(force->ftm2v), dt = update->dt;

  // stiffness of the pair (a, b) as measured from a; from both sides (negative: not a candidate
  // of both); the stiffest pair of a
  auto kone = [&](int a, tagint tb) {
    for (int p = 0; p < mb_n[a]; p++)
      if (mb_tag[(size_t) a * MBMAX + p] == tb) return mb_K[(size_t) a * MBMAX + p];
    return -1.0;
  };
  auto kpair = [&](int a, int b) {
    double ka = kone(a, tag[b]), kb = kone(b, tag[a]);
    return ((ka < 0.0) || (kb < 0.0)) ? -1.0 : 0.5 * (ka + kb);
  };
  auto kmax = [&](int a) { return (mb_n[a] > 0) ? mb_K[(size_t) a * MBMAX] : 0.0; };

  // with a bond list in the data file as well: how the detected bonds compare with it
  const bool check = (atom->molecular == Atom::MOLECULAR) && (atom->nbonds > 0);
  auto listed = [&](int i, tagint t) {
    for (int b = 0; b < atom->num_bond[i]; b++)
      if (atom->bond_atom[i][b] == t) return true;
    return false;
  };
  bigint nbond = 0, nbond_all, cmp[2] = {0, 0}, cmp_all[2];    // not in the data file, not detected
  for (int i = 0; i < nlocal; i++) {
    if (!(mask[i] & groupbit)) continue;
    double mi = rmass ? rmass[i] : mass[type[i]];
    for (int p = 0; p < mb_n[i]; p++) {
      int j = atom->map(mb_tag[(size_t) i * MBMAX + p]);
      if (j < 0) continue;
      double k = kpair(i, j);
      if (k <= 0.0) continue;
      double mj = rmass ? rmass[j] : mass[type[j]];
      if (sqrt(k * (1.0 / mi + 1.0 / mj)) * conv * dt <= theta) continue;
      if (k < 0.4 * MIN(kmax(i), kmax(j))) continue;
      const double s = 2.0 * k;
      bool chain = false;
      for (int pa = 0; (pa < mb_n[i]) && !chain; pa++) {
        int a = atom->map(mb_tag[(size_t) i * MBMAX + pa]);
        if ((a < 0) || (tag[a] == tag[j]) || (kpair(i, a) <= s)) continue;
        if (kpair(a, j) > s) chain = true;
        for (int pb = 0; (pb < mb_n[a]) && !chain; pb++) {
          int b = atom->map(mb_tag[(size_t) a * MBMAX + pb]);
          if ((b < 0) || (tag[b] == tag[i]) || (tag[b] == tag[j])) continue;
          if ((kpair(a, b) > s) && (kpair(b, j) > s)) chain = true;
        }
      }
      if (chain) continue;
      if (mb_nbt[i] >= mb_bpa)
        error->one(FLERR, "Fix baoab/molblock: more than {} bonds detected on atom ID {}", mb_bpa,
                   tag[i]);
      mb_btop[(size_t) i * mb_bpa + mb_nbt[i]++] = tag[j];
      if (tag[i] < tag[j]) {
        nbond++;
        if (check && !listed(i, tag[j])) cmp[0]++;
      }
    }
    if (check)
      for (int b = 0; b < atom->num_bond[i]; b++) {
        tagint t = atom->bond_atom[i][b];
        if (tag[i] > t) continue;
        bool found = false;
        for (int q = 0; q < mb_nbt[i]; q++)
          if (mb_btop[(size_t) i * mb_bpa + q] == t) found = true;
        if (!found) cmp[1]++;
      }
  }
  mb_commflag = 5;
  comm->forward_comm(this, 2 + mb_bpa + 3 * mb_apa);
  mb_commflag = 0;

  // angles: every pair of bonds that share an atom, listed with each of the three atoms
  bigint nangle = 0, nangle_all;
  int nicmax = 0;
  for (int i = 0; i < nlocal; i++) {
    if (!(mask[i] & groupbit)) continue;
    auto addangle = [&](tagint t1, tagint t2, tagint t3) {
      if (mb_nat[i] >= mb_apa)
        error->one(FLERR, "Fix baoab/molblock: more than {} angles detected on atom ID {}", mb_apa,
                   tag[i]);
      tagint *t = &mb_atop[(size_t) i * 3 * mb_apa + 3 * mb_nat[i]++];
      t[0] = t1;
      t[1] = t2;
      t[2] = t3;
    };
    const tagint *bi = &mb_btop[(size_t) i * mb_bpa];
    for (int b1 = 0; b1 < mb_nbt[i]; b1++)
      for (int b2 = b1 + 1; b2 < mb_nbt[i]; b2++) {
        addangle(bi[b1], tag[i], bi[b2]);
        if ((tag[i] < bi[b1]) && (tag[i] < bi[b2])) nangle++;
      }
    for (int b1 = 0; b1 < mb_nbt[i]; b1++) {
      int a = atom->map(bi[b1]);
      if (a < 0) continue;
      for (int b2 = 0; b2 < mb_nbt[a]; b2++) {
        tagint tk = mb_btop[(size_t) a * mb_bpa + b2];
        if (tk == tag[i]) continue;
        addangle(tag[i], bi[b1], tk);
        if ((tag[i] < bi[b1]) && (tag[i] < tk)) nangle++;
      }
    }
    nicmax = MAX(nicmax, mb_nbt[i] + 2 * mb_nat[i]);

    // partners of the atom from here on: its bond and angle partners, as with a bond list
    tagint T[MOLPART];
    double Xn[MOLPART * 9], Kn[MOLPART];
    int np = 0;
    auto partner = [&](tagint t) {
      if (t == tag[i]) return;
      for (int q = 0; q < np; q++)
        if (T[q] == t) return;
      if (np >= MBMAX) return;
      T[np] = t;
      Kn[np] = 0.0;
      for (int s = 0; s < 9; s++) Xn[np * 9 + s] = 0.0;
      for (int p = 0; p < mb_n[i]; p++)
        if (mb_tag[(size_t) i * MBMAX + p] == t) {
          Kn[np] = mb_K[(size_t) i * MBMAX + p];
          for (int s = 0; s < 9; s++) Xn[np * 9 + s] = mb_X[((size_t) i * MBMAX + p) * 9 + s];
        }
      np++;
    };
    for (int b = 0; b < mb_nbt[i]; b++) partner(bi[b]);
    for (int b = 0; b < 3 * mb_nat[i]; b++) partner(mb_atop[(size_t) i * 3 * mb_apa + b]);
    for (int q = 0; q < MBMAX; q++) {
      mb_tag[(size_t) i * MBMAX + q] = (q < np) ? T[q] : 0;
      mb_K[(size_t) i * MBMAX + q] = (q < np) ? Kn[q] : 0.0;
      for (int s = 0; s < 9; s++) mb_X[((size_t) i * MBMAX + q) * 9 + s] = (q < np) ? Xn[q * 9 + s] : 0.0;
    }
    mb_n[i] = np;
  }
  mb_commflag = 2;
  comm->forward_comm(this, mb_probe_size);
  mb_commflag = 0;

  MPI_Allreduce(&nbond, &nbond_all, 1, MPI_LMP_BIGINT, MPI_SUM, world);
  MPI_Allreduce(&nangle, &nangle_all, 1, MPI_LMP_BIGINT, MPI_SUM, world);
  if (!mb_sized) {
    // the molecule state was sized for the largest molecule allowed: now for the largest found
    int nicall;
    MPI_Allreduce(&nicmax, &nicall, 1, MPI_INT, MPI_MAX, world);
    mb_nicmax = MAX(1, MIN(nicall, MBN));
    mb_ss = 1 + 8 + 2 * MBA + 8 * mb_nicmax + 6 * mb_nicmax * mb_nicmax;
    mb_sized = 1;
  }
  if (mb_verbose && (comm->me == 0))
    utils::logmesg(lmp, "MOLBLOCK bonds detected step {}: {} bonds, {} angles\n", mb_step, nbond_all,
                   nangle_all);
  if (check) {
    MPI_Allreduce(cmp, cmp_all, 2, MPI_LMP_BIGINT, MPI_SUM, world);
    if (mb_verbose && (comm->me == 0))
      utils::logmesg(lmp, "MOLBLOCK bonds detected against the data file ({} bonds): {} not in the "
                     "file, {} of the file not detected\n", atom->nbonds, cmp_all[0], cmp_all[1]);
  }
}

// size class of each owned atom's molecule (the atoms reached from it along bonds: more than MBA
// or not) and its bonds and angles, kept with the atom until the next refresh
void FixBAOABMolblock::mb_classify()
{
  int nlocal = atom->nlocal;
  int *mask = atom->mask;
  for (int i = 0; i < nlocal; i++) {
    tagint *T = mb_topo[i];
    // the terms of the atom (large molecules) keep their constants and reference values through a
    // refresh: matched by their atoms, since a new detection can list them in another order
    std::vector<tagint> Told(T, T + mb_tw);
    std::vector<double> Rold(mb_term[i], mb_term[i] + mb_ts);
    for (int k = 0; k < mb_tw; k++) T[k] = 0;
    for (int k = 1; k < mb_ts; k++) mb_term[i][k] = (k % 2) ? 0.0 : MB_UNSET;
    if (!(mask[i] & groupbit)) continue;
    tagint comp[MBA + 1];
    int nc = 1;
    comp[0] = atom->tag[i];
    for (int c = 0; (c < nc) && (nc <= MBA); c++) {
      int a = atom->map(comp[c]);
      if (a < 0)
        error->one(FLERR, "Fix baoab/molblock: the molecule of atom ID {} is not fully within "
                   "this processor's ghost atoms; increase the communication cutoff (comm_modify "
                   "cutoff)", atom->tag[i]);
      for (int b = 0; (b < mb_nbt[a]) && (nc <= MBA); b++) {
        tagint t = mb_btop[(size_t) a * mb_bpa + b];
        bool seen = false;
        for (int q = 0; q < nc; q++)
          if (comp[q] == t) seen = true;
        if (!seen) comp[nc++] = t;
      }
    }
    T[0] = (nc > MBA) ? 1 : 0;
    T[1] = mb_nbt[i];
    T[2] = mb_nat[i];
    for (int b = 0; b < mb_nbt[i]; b++) T[3 + b] = mb_btop[(size_t) i * mb_bpa + b];
    for (int b = 0; b < 3 * mb_nat[i]; b++) T[3 + mb_bpa + b] = mb_atop[(size_t) i * 3 * mb_apa + b];
    for (int b = 0; b < mb_nbt[i]; b++)
      for (int q = 0; q < (int) Told[1]; q++)
        if (Told[3 + q] == T[3 + b]) {
          mb_term[i][1 + 2 * b] = Rold[1 + 2 * q];
          mb_term[i][2 + 2 * b] = Rold[2 + 2 * q];
        }
    for (int b = 0; b < mb_nat[i]; b++) {
      const tagint *tn = &T[3 + mb_bpa + 3 * b];
      for (int q = 0; q < (int) Told[2]; q++) {
        const tagint *to = &Told[3 + mb_bpa + 3 * q];
        if ((to[1] == tn[1]) && (((to[0] == tn[0]) && (to[2] == tn[2])) || ((to[0] == tn[2]) && (to[2] == tn[0])))) {
          mb_term[i][1 + 2 * mb_bpa + 2 * b] = Rold[1 + 2 * mb_bpa + 2 * q];
          mb_term[i][2 + 2 * mb_bpa + 2 * b] = Rold[2 + 2 * mb_bpa + 2 * q];
        }
      }
    }
  }
}

/* ----------------------------------------------------------------------
   molecules of more than MBA atoms (a peptide, a polymer): too large for one block, and blocks
   of a few atoms each would leave the bonds between them slow. Instead every bond and every
   angle of the molecule is one harmonic term of the fast force field,
     V_fast = 1/2 sum_q F_q (s_q - s0_q)^2,
   with the constants taken from the measured Hessian by a rule that needs only an atom's own
   bonds and angles and the probe data of its partners (mb_big_refresh()):
   1. angle (j,a,k): the 3x3 Hessian block between its end atoms j and k holds, of all bond and
      angle terms, only this angle (unless j and k are bonded): F = <H_jk, K> / <K, K> with
      K = (ds/dx_j)(ds/dx_k)^T;
   2. bond (i,j): the block between i and j holds the bond and the angles through i or j that
      contain both; with those subtracted, F = -e^T (H_ij - sum_angles F K_ij) e, e the bond
      direction.
   A term is used if its own frequency has omega*dt > theta. The reference s0 is set once, from
   the raw force (mb_big_anchor()). Every atom of a term
   stores the term (F, s0) in the order of its own bond and angle lists (newton_bond off), so
   the terms travel with the atoms. The substeps are those of the small molecules; because a
   chain of terms has no end, ghost positions are updated every substep (mb_initial_integrate()).
------------------------------------------------------------------------- */

bool FixBAOABMolblock::mb_isbig(int i) const
{
  return mb_topo[i][0] != 0;
}

// local indices ix of the atoms of bond k (kind 0; ix[0] = i) or angle k (kind 1; vertex ix[1]) of
// atom i, the images closest to i; false if an atom is not on this processor
bool FixBAOABMolblock::mb_term_atoms(int i, int kind, int k, int *ix) const
{
  if (kind == 0) {
    ix[0] = i;
    ix[1] = atom->map(mb_topo[i][3 + k]);
    ix[2] = -1;
    if (ix[1] < 0) return false;
    ix[1] = domain->closest_image(i, ix[1]);
    return true;
  }
  const tagint *t = &mb_topo[i][3 + mb_bpa + 3 * k];
  for (int a = 0; a < 3; a++) {
    if (t[a] == atom->tag[i]) {
      ix[a] = i;
    } else {
      ix[a] = atom->map(t[a]);
      if (ix[a] < 0) return false;
      ix[a] = domain->closest_image(i, ix[a]);
    }
  }
  return true;
}

// value s of a bond (two atoms) or angle (three atoms, vertex second) and its gradients g
static void mb_term_geom(double **x, int kind, const int *ix, double &s, double (*g)[3])
{
  if (kind == 0) {
    double d[3], r = 0.0;
    for (int p = 0; p < 3; p++) {
      d[p] = x[ix[0]][p] - x[ix[1]][p];
      r += d[p] * d[p];
    }
    r = sqrt(r);
    s = r;
    for (int p = 0; p < 3; p++) {
      g[0][p] = d[p] / r;
      g[1][p] = -d[p] / r;
      g[2][p] = 0.0;
    }
    return;
  }
  double e1[3], e2[3], r1 = 0.0, r2 = 0.0, cth = 0.0;
  for (int p = 0; p < 3; p++) {
    e1[p] = x[ix[0]][p] - x[ix[1]][p];
    e2[p] = x[ix[2]][p] - x[ix[1]][p];
    r1 += e1[p] * e1[p];
    r2 += e2[p] * e2[p];
  }
  r1 = sqrt(r1);
  r2 = sqrt(r2);
  for (int p = 0; p < 3; p++) {
    e1[p] /= r1;
    e2[p] /= r2;
    cth += e1[p] * e2[p];
  }
  cth = MAX(-1.0, MIN(1.0, cth));
  s = acos(cth);
  double sth = sqrt(MAX(1.0 - cth * cth, 1.0e-12));
  for (int p = 0; p < 3; p++) {
    g[0][p] = (cth * e1[p] - e2[p]) / (r1 * sth);
    g[2][p] = (cth * e2[p] - e1[p]) / (r2 * sth);
    g[1][p] = -g[0][p] - g[2][p];
  }
}

// force constants of the bond and angle terms of the owned atoms of large molecules, from the
// probe data of this refresh (owned and ghost atoms)
void FixBAOABMolblock::mb_big_refresh()
{
  const int MBMAX = MOLPART;
  int nlocal = atom->nlocal;
  int *mask = atom->mask;
  double **x = atom->x;
  double *mass = atom->mass;
  double *rmass = atom->rmass;
  int *type = atom->type;
  tagint *tag = atom->tag;
  double conv = sqrt(force->ftm2v), dt = update->dt;
  const double coslin = cos(150.0 * MathConst::MY_PI / 180.0);

  // symmetrized Hessian block between atoms a (rows) and b (columns), from the probes of both
  auto block = [&](int a, int b, double (*Hab)[3]) {
    int nf = 0;
    for (int r = 0; r < 3; r++)
      for (int c = 0; c < 3; c++) Hab[r][c] = 0.0;
    for (int p = 0; p < mb_n[b]; p++)
      if (mb_tag[(size_t) b * MBMAX + p] == tag[a]) {
        const double *X = &mb_X[((size_t) b * MBMAX + p) * 9];
        for (int r = 0; r < 3; r++)
          for (int c = 0; c < 3; c++) Hab[r][c] -= X[3 * r + c];
        nf++;
        break;
      }
    for (int p = 0; p < mb_n[a]; p++)
      if (mb_tag[(size_t) a * MBMAX + p] == tag[b]) {
        const double *X = &mb_X[((size_t) a * MBMAX + p) * 9];
        for (int r = 0; r < 3; r++)
          for (int c = 0; c < 3; c++) Hab[r][c] -= X[3 * c + r];
        nf++;
        break;
      }
    if (nf == 2)
      for (int r = 0; r < 3; r++)
        for (int c = 0; c < 3; c++) Hab[r][c] *= 0.5;
    return nf > 0;
  };

  double wbig = 0.0;
  bigint cnt[5] = {0, 0, 0, 0, 0};    // atoms, bond terms, angle terms, fast bonds, fast angles
  int nbig = 0, nmiss = 0;
  std::vector<double> Fa;
  for (int i = 0; i < nlocal; i++) {
    if (!(mask[i] & groupbit) || !mb_isbig(i)) continue;
    nbig++;
    cnt[0]++;
    double *T = mb_term[i];
    int nb = (int) mb_topo[i][1], na = (int) mb_topo[i][2];
    Fa.assign(na, 0.0);
    int ix[3];
    double s, g[3][3], Hab[3][3];
    for (int k = 0; k < na; k++) {
      double *Fk = &T[1 + 2 * mb_bpa + 2 * k];
      Fk[0] = 0.0;
      if (!mb_term_atoms(i, 1, k, ix)) {
        nmiss++;
        continue;
      }
      bool first = (tag[i] <= tag[ix[0]]) && (tag[i] <= tag[ix[1]]) && (tag[i] <= tag[ix[2]]);
      if (first) cnt[2]++;
      mb_term_geom(x, 1, ix, s, g);
      if (cos(s) < coslin) continue;    // near-linear angle: left to the slow force
      bool bonded = false;
      for (int b = 0; b < mb_nbt[ix[0]]; b++)
        if (mb_btop[(size_t) ix[0] * mb_bpa + b] == tag[ix[2]]) bonded = true;
      if (bonded) continue;
      if (!block(ix[0], ix[2], Hab)) {
        nmiss++;
        continue;
      }
      double num = 0.0, n0 = 0.0, n2 = 0.0;
      for (int r = 0; r < 3; r++) {
        n0 += g[0][r] * g[0][r];
        n2 += g[2][r] * g[2][r];
        for (int c = 0; c < 3; c++) num += g[0][r] * Hab[r][c] * g[2][c];
      }
      Fa[k] = MAX(0.0, num / (n0 * n2));
      double G = 0.0;
      for (int a = 0; a < 3; a++) {
        double ma = rmass ? rmass[ix[a]] : mass[type[ix[a]]];
        for (int r = 0; r < 3; r++) G += g[a][r] * g[a][r] / ma;
      }
      double w = sqrt(Fa[k] * G) * conv;
      if (w * dt > theta) {
        Fk[0] = Fa[k];
        wbig = MAX(wbig, w);
        if (first) cnt[4]++;
      }
    }
    for (int k = 0; k < nb; k++) {
      double *Fk = &T[1 + 2 * k];
      Fk[0] = 0.0;
      if (!mb_term_atoms(i, 0, k, ix)) {
        nmiss++;
        continue;
      }
      int j = ix[1];
      bool first = tag[i] < tag[j];
      if (first) cnt[1]++;
      if (!block(i, j, Hab)) {
        nmiss++;
        continue;
      }
      mb_term_geom(x, 0, ix, s, g);
      double eHe = 0.0;
      for (int r = 0; r < 3; r++)
        for (int c = 0; c < 3; c++) eHe += g[0][r] * Hab[r][c] * g[0][c];
      // angle terms that contain both atoms of the bond
      for (int a = 0; a < na; a++) {
        if (Fa[a] == 0.0) continue;
        int ia[3];
        double sa, ga[3][3];
        if (!mb_term_atoms(i, 1, a, ia)) continue;
        int pi = -1, pj = -1;
        for (int q = 0; q < 3; q++) {
          if (ia[q] == i) pi = q;
          if (tag[ia[q]] == tag[j]) pj = q;
        }
        if ((pi < 0) || (pj < 0)) continue;
        mb_term_geom(x, 1, ia, sa, ga);
        double di = 0.0, dj = 0.0;
        for (int r = 0; r < 3; r++) {
          di += g[0][r] * ga[pi][r];
          dj += g[0][r] * ga[pj][r];
        }
        eHe -= Fa[a] * di * dj;
      }
      double F = MAX(0.0, -eHe);
      double mi = rmass ? rmass[i] : mass[type[i]];
      double mj = rmass ? rmass[j] : mass[type[j]];
      double w = sqrt(F * (1.0 / mi + 1.0 / mj)) * conv;
      if (w * dt > theta) {
        Fk[0] = F;
        wbig = MAX(wbig, w);
        if (first) cnt[3]++;
      }
    }
  }
  int nunset = 0;
  for (int i = 0; i < nlocal; i++) {
    if (!(mask[i] & groupbit) || !mb_isbig(i)) continue;
    for (int k = 1; k < mb_ts; k += 2)
      if ((mb_term[i][k] > 0.0) && (mb_term[i][k + 1] == MB_UNSET)) nunset++;
  }
  int flags[3] = {nbig, nmiss, nunset}, fall[3];
  bigint call[5];
  MPI_Allreduce(flags, fall, 3, MPI_INT, MPI_SUM, world);
  MPI_Allreduce(cnt, call, 5, MPI_LMP_BIGINT, MPI_SUM, world);
  MPI_Allreduce(&wbig, &mb_wbig, 1, MPI_DOUBLE, MPI_MAX, world);
  mb_anybig = fall[0] > 0;
  mb_anchored = (fall[2] == 0);
  if (!mb_anybig) return;
  if (fall[1] > 0)
    error->all(FLERR, "Fix baoab/molblock: {} bonds or angles of large molecules have an atom "
               "outside this processor's ghost atoms or more than {} bond and angle partners; "
               "increase the communication cutoff (comm_modify cutoff)", fall[1], MOLPART);
  bigint ndrop_all;
  MPI_Allreduce(&mb_ndrop, &ndrop_all, 1, MPI_LMP_BIGINT, MPI_SUM, world);
  mb_ndrop = 0;
  if (mb_verbose && (comm->me == 0))
    utils::logmesg(lmp, "MOLBLOCK large molecules step {}: {} atoms, fast terms {} of {} bonds, "
                   "{} of {} angles; fastest w*dt = {:.3f}; {} terms dropped since the last refresh\n",
                   mb_step, call[0], call[3], call[1], call[4], call[2], mb_wbig * dt, ndrop_all);
}

// reference values s0 of the terms that have none yet (all at the first refresh; later, terms that
// became fast or were newly detected): the generalized forces g_q = F_q (s_q - s0_q) are
// those that best reproduce the raw force on the atoms, min_g sum_i |f_i + sum_q g_q ds_q/dx_i|^2 / m_i
// (the choice of the small molecules, phi = G^-1 B M^-1 f, for coordinates that are not independent),
// so that the fast force field starts at its own center. The bonds and angles of a large molecule
// are not independent (six angles at a tetrahedral atom, rings), which leaves combinations of g that
// no force determines: the fast energy sum_q g_q^2 / F_q is added to the minimized sum with the weight
// (theta/dt)^2, the squared frequency below which a term is not fast, so only forces on vibrations
// stiffer than that move s0. The equations (G + (theta/dt)^2 F^-1) g = -B M^-1 f are solved by
// conjugate gradients; G = B M^-1 B^T couples terms that share an atom, so one iteration is one
// exchange of a vector per atom with the ghost atoms. A start with s0 = s instead removes the
// potential energy of every fast vibration (the hydrogens of a peptide cooled by half for 0.5 ps).
void FixBAOABMolblock::mb_big_anchor()
{
  int nlocal = atom->nlocal, nall = nlocal + atom->nghost;
  int *mask = atom->mask;
  double **x = atom->x;
  double **f = atom->f;
  double *mass = atom->mass;
  double *rmass = atom->rmass;
  int *type = atom->type;
  tagint *tag = atom->tag;
  const int nslot = mb_bpa + mb_apa;
  const double mu = theta * theta / (update->dt * update->dt * force->ftm2v);
  auto big = [&](int i) { return (mask[i] & groupbit) && mb_isbig(i); };
  auto term = [&](int i, int k) {
    return (k < mb_bpa) ? &mb_term[i][1 + 2 * k] : &mb_term[i][1 + 2 * mb_bpa + 2 * (k - mb_bpa)];
  };
  // atoms and gradients of slot k of atom i; false if the slot is empty or its term is not fast
  auto geom = [&](int i, int k, int *ix, double &s, double (*g)[3]) {
    int kind = (k < mb_bpa) ? 0 : 1, kk = kind ? k - mb_bpa : k;
    int n = (int) mb_topo[i][kind ? 2 : 1];
    if ((kk >= n) || (term(i, k)[0] <= 0.0)) return 0;
    if (!mb_term_atoms(i, kind, kk, ix))
      error->one(FLERR, "Fix baoab/molblock: a bond or angle partner of atom ID {} is outside "
                 "this processor's ghost atoms; increase the communication cutoff (comm_modify "
                 "cutoff)", tag[i]);
    mb_term_geom(x, kind, ix, s, g);
    return kind ? 3 : 2;
  };
  // out_q = sum_a ds_q/dx_a . w_a with the per-atom vectors w in mb_dx (owned and ghost atoms)
  auto project = [&](std::vector<double> &out) {
    for (int i = 0; i < nlocal; i++) {
      if (!big(i)) continue;
      for (int k = 0; k < nslot; k++) {
        int ix[3];
        double s, g[3][3], sum = 0.0;
        int nat = geom(i, k, ix, s, g);
        for (int a = 0; a < nat; a++)
          for (int p = 0; p < 3; p++) sum += g[a][p] * mb_dx[(size_t) ix[a] * 3 + p];
        out[(size_t) i * nslot + k] = sum;
      }
    }
  };
  // out = G in: w_a = (1/m_a) sum_q in_q ds_q/dx_a on the owned atoms, sent to the ghosts, projected
  auto applyG = [&](const std::vector<double> &in, std::vector<double> &out) {
    mb_dx.assign((size_t) nall * 3, 0.0);
    for (int i = 0; i < nlocal; i++) {
      if (!big(i)) continue;
      double mi = rmass ? rmass[i] : mass[type[i]];
      for (int k = 0; k < nslot; k++) {
        int ix[3];
        double s, g[3][3];
        int nat = geom(i, k, ix, s, g);
        for (int a = 0; a < nat; a++)
          if (ix[a] == i)
            for (int p = 0; p < 3; p++)
              mb_dx[(size_t) i * 3 + p] += in[(size_t) i * nslot + k] * g[a][p] / mi;
      }
    }
    mb_commflag = 4;
    comm->forward_comm(this, 3);
    mb_commflag = 0;
    project(out);
    for (int i = 0; i < nlocal; i++) {
      if (!big(i)) continue;
      for (int k = 0; k < nslot; k++) {
        double Fq = term(i, k)[0];
        if (Fq > 0.0) out[(size_t) i * nslot + k] += mu * in[(size_t) i * nslot + k] / Fq;
      }
    }
  };
  // every term counted once, on the processor that owns its lowest-ID atom
  auto dot = [&](const std::vector<double> &a, const std::vector<double> &b) {
    double sum = 0.0, all;
    for (int i = 0; i < nlocal; i++) {
      if (!big(i)) continue;
      for (int k = 0; k < nslot; k++) {
        int ix[3];
        double s, g[3][3];
        int nat = geom(i, k, ix, s, g);
        bool first = nat > 0;
        for (int q = 0; q < nat; q++)
          if (tag[ix[q]] < tag[i]) first = false;
        if (first) sum += a[(size_t) i * nslot + k] * b[(size_t) i * nslot + k];
      }
    }
    MPI_Allreduce(&sum, &all, 1, MPI_DOUBLE, MPI_SUM, world);
    return all;
  };

  size_t nv = (size_t) nlocal * nslot;
  std::vector<double> gq(nv, 0.0), r(nv, 0.0), z(nv, 0.0), pv(nv, 0.0), Ap(nv, 0.0), dinv(nv, 0.0);
  // right-hand side -B M^-1 f and the diagonal of G (preconditioner)
  mb_dx.assign((size_t) nall * 3, 0.0);
  for (int i = 0; i < nall; i++) {
    double mi = rmass ? rmass[i] : mass[type[i]];
    for (int p = 0; p < 3; p++) mb_dx[(size_t) i * 3 + p] = -f[i][p] / mi;
  }
  project(r);
  for (int i = 0; i < nlocal; i++) {
    if (!big(i)) continue;
    for (int k = 0; k < nslot; k++) {
      int ix[3];
      double s, g[3][3], d = 0.0;
      int nat = geom(i, k, ix, s, g);
      for (int a = 0; a < nat; a++) {
        double ma = rmass ? rmass[ix[a]] : mass[type[ix[a]]];
        for (int p = 0; p < 3; p++) d += g[a][p] * g[a][p] / ma;
      }
      dinv[(size_t) i * nslot + k] = (nat > 0) ? 1.0 / (d + mu / term(i, k)[0]) : 0.0;
    }
  }
  for (size_t q = 0; q < nv; q++) pv[q] = z[q] = dinv[q] * r[q];
  double rz = dot(r, z);
  const double rz0 = rz;
  int iter = 0;
  const int maxiter = 500;
  while ((rz > 1.0e-16 * rz0) && (iter < maxiter)) {
    applyG(pv, Ap);
    double pAp = dot(pv, Ap);
    if (pAp <= 0.0) break;
    double alpha = rz / pAp;
    for (size_t q = 0; q < nv; q++) {
      gq[q] += alpha * pv[q];
      r[q] -= alpha * Ap[q];
      z[q] = dinv[q] * r[q];
    }
    double rznew = dot(r, z);
    double beta = rznew / rz;
    rz = rznew;
    for (size_t q = 0; q < nv; q++) pv[q] = z[q] + beta * pv[q];
    iter++;
  }
  double dmax[2] = {0.0, 0.0}, dall[2];    // largest shift s - s0 of a bond, an angle
  for (int i = 0; i < nlocal; i++) {
    if (!big(i)) continue;
    for (int k = 0; k < nslot; k++) {
      int ix[3];
      double s, g[3][3];
      if (geom(i, k, ix, s, g) == 0) continue;
      double *Fk = term(i, k);
      if (Fk[1] != MB_UNSET) continue;    // set at an earlier refresh: kept
      double d = gq[(size_t) i * nslot + k] / Fk[0];
      Fk[1] = s - d;
      int kind = (k < mb_bpa) ? 0 : 1;
      dmax[kind] = MAX(dmax[kind], fabs(d));
    }
    mb_term[i][0] = 1.0;
  }
  mb_anchored = 1;
  MPI_Allreduce(dmax, dall, 2, MPI_DOUBLE, MPI_MAX, world);
  if (mb_verbose && (comm->me == 0))
    utils::logmesg(lmp, "MOLBLOCK large molecules: reference values set in {} iterations (residual "
                   "{:.1e}); largest shift from the current value: bonds {:.4f}, angles {:.2f} "
                   "degrees\n", iter, sqrt(rz / MAX(rz0, 1.0e-300)), dall[0],
                   dall[1] * 180.0 / MathConst::MY_PI);
}

// a term whose coordinate is more than 10 thermal amplitudes sqrt(kT/F) from its reference value is
// no longer the vibration it was fitted to (a bond that broke, or a close contact between two
// molecules that was taken for a bond): it is dropped, on every atom that stores it (each owner
// applies the same test to the same positions), until a later refresh measures it again
void FixBAOABMolblock::mb_big_guard()
{
  int nlocal = atom->nlocal;
  int *mask = atom->mask;
  double **x = atom->x;
  const double kT = force->boltz * t_target;
  int ndrop = 0;
  for (int i = 0; i < nlocal; i++) {
    if (!(mask[i] & groupbit) || !mb_isbig(i)) continue;
    double *T = mb_term[i];
    int nb = (int) mb_topo[i][1], na = (int) mb_topo[i][2];
    int ix[3];
    double s, g[3][3];
    for (int k = 0; k < nb + na; k++) {
      int kind = (k < nb) ? 0 : 1;
      int kk = kind ? k - nb : k;
      double *Fk = kind ? &T[1 + 2 * mb_bpa + 2 * kk] : &T[1 + 2 * kk];
      if ((Fk[0] <= 0.0) || (Fk[1] == MB_UNSET) || !mb_term_atoms(i, kind, kk, ix)) continue;
      mb_term_geom(x, kind, ix, s, g);
      double d = s - Fk[1];
      if (Fk[0] * d * d <= 100.0 * kT) continue;
      const double F0 = Fk[0];
      Fk[0] = 0.0;
      Fk[1] = MB_UNSET;
      bool first = true;
      for (int a = 0; a < (kind ? 3 : 2); a++)
        if (atom->tag[ix[a]] < atom->tag[i]) first = false;
      if (!first) continue;
      ndrop++;
      if (mb_verbose)
        utils::logmesg(lmp, "MOLBLOCK step {}: {} of atoms {} {} {} dropped from the fast model, {:.1f} "
                       "thermal amplitudes from its reference value\n", update->ntimestep,
                       kind ? "angle" : "bond", atom->tag[ix[0]], atom->tag[ix[1]],
                       kind ? atom->tag[ix[2]] : 0, fabs(d) * sqrt(F0 / kT));
    }
  }
  mb_ndrop += ndrop;
}

// force of the bond and angle terms on the owned atoms of large molecules (mb_ft). Each term is
// evaluated once per processor, from its owned atom with the lowest local index
void FixBAOABMolblock::mb_big_force()
{
  int nlocal = atom->nlocal;
  int *mask = atom->mask;
  double **x = atom->x;
  mb_ft.assign((size_t) nlocal * 3, 0.0);
  for (int i = 0; i < nlocal; i++) {
    if (!(mask[i] & groupbit) || !mb_isbig(i)) continue;
    const double *T = mb_term[i];
    int nb = (int) mb_topo[i][1], na = (int) mb_topo[i][2];
    int ix[3];
    double s, g[3][3];
    for (int k = 0; k < nb + na; k++) {
      int kind = (k < nb) ? 0 : 1;
      int kk = kind ? k - nb : k;
      const double *Fk = kind ? &T[1 + 2 * mb_bpa + 2 * kk] : &T[1 + 2 * kk];
      if (Fk[0] <= 0.0) continue;
      if (!mb_term_atoms(i, kind, kk, ix))
        error->one(FLERR, "Fix baoab/molblock: a bond or angle partner of atom ID {} is outside "
                   "this processor's ghost atoms; increase the communication cutoff (comm_modify "
                   "cutoff)", atom->tag[i]);
      int nat = kind ? 3 : 2;
      bool mine = true;
      for (int a = 0; a < nat; a++)
        if (ix[a] < i) mine = false;
      if (!mine) continue;
      mb_term_geom(x, kind, ix, s, g);
      double gq = Fk[0] * (s - Fk[1]);
      for (int a = 0; a < nat; a++) {
        if (ix[a] >= nlocal) continue;
        for (int p = 0; p < 3; p++) mb_ft[(size_t) ix[a] * 3 + p] -= gq * g[a][p];
      }
    }
  }
}




/* linear bend of a near-linear triple (a,b,c): a single angle cannot describe the bend of a linear
   molecule (two perpendicular directions; no defined direction of change at 180 degrees). It is
   replaced by the two components of the displacement of the middle atom b from the line a-c,
   d = P (x_b - x_a), P = 1 - e e^T, e = (x_c - x_a)/|x_c - x_a|, along two unit vectors u1, u2
   perpendicular to e (u1 from the lab axis stored in the coordinate type, u2 = e x u1). The bend
   block of the force constants is kept isotropic (k times the unit matrix) and uncoupled from the
   other coordinates, and its reference is d = 0 (both exact by symmetry for a linear equilibrium),
   so the fast energy 1/2 k |d|^2 and its force do not depend on the choice of u1, u2. */
static void mb_lin_frame(const double *e, int ax, double u[2][3])
{
  double nn = 0.0;
  for (int p = 0; p < 3; p++) {
    u[0][p] = ((p == ax) ? 1.0 : 0.0) - e[ax] * e[p];
    nn += u[0][p] * u[0][p];
  }
  nn = sqrt(nn);
  for (int p = 0; p < 3; p++) u[0][p] /= nn;
  u[1][0] = e[1] * u[0][2] - e[2] * u[0][1];
  u[1][1] = e[2] * u[0][0] - e[0] * u[0][2];
  u[1][2] = e[0] * u[0][1] - e[1] * u[0][0];
}

// unit vector from atom a to atom c and the lab axis least aligned with it
static int mb_lin_axis(const double (*xr)[3], int a, int c, double *e)
{
  double nn = 0.0;
  for (int p = 0; p < 3; p++) {
    e[p] = xr[c][p] - xr[a][p];
    nn += e[p] * e[p];
  }
  nn = sqrt(nn);
  int ax = 0;
  for (int p = 0; p < 3; p++) {
    e[p] /= nn;
    if (fabs(e[p]) < fabs(e[ax])) ax = p;
  }
  return ax;
}

// bend block of linear bends made isotropic and uncoupled (see mb_lin_frame) in matrix F
void FixBAOABMolblock::mb_lin_sym(MBMol &M, double (*F)[MBN]) const
{
  for (int q = 0; q + 1 < M.nic; q++) {
    if ((M.ic_type[q] < 2) || ((M.ic_type[q] - 2) % 2 != 0)) continue;
    int q2 = q + 1;
    double k = 0.5 * (F[q][q] + F[q2][q2]);
    for (int r = 0; r < M.nic; r++) F[q][r] = F[r][q] = F[q2][r] = F[r][q2] = 0.0;
    F[q][q] = F[q2][q2] = k;
  }
}

// re-pick the frame axis of linear bends whose line has turned toward it (keeps u1 well defined);
// the next step-to-step difference is skipped, its two ends would be in different frames
void FixBAOABMolblock::mb_lin_reframe(MBMol &M, const double (*xr)[3]) const
{
  for (int q = 0; q + 1 < M.nic; q++) {
    if ((M.ic_type[q] < 2) || ((M.ic_type[q] - 2) % 2 != 0)) continue;
    double e[3];
    int ax = mb_lin_axis(xr, M.ic_at[q][0], M.ic_at[q][2], e);
    int cur = (M.ic_type[q] - 2) / 2;
    if (fabs(e[cur]) < 0.8) continue;
    M.ic_type[q] = 2 + 2 * ax;
    M.ic_type[q + 1] = 3 + 2 * ax;
    M.hprev = false;
  }
}

// internal coordinate values and Cartesian gradients (rows) of molecule M at geometry xr
void FixBAOABMolblock::mb_ic_eval(const MBMol &M, const double (*xr)[3], double *sig,
                                double (*Bc)[MBN]) const
{
  int N = 3 * M.n;
  for (int q = 0; q < M.nic; q++) {
    for (int A = 0; A < N; A++) Bc[q][A] = 0.0;
    if (M.ic_type[q] >= 2) {
      // linear bend component: d_i = u_i . P (x_b - x_a); gradient rows u_i on b, -t u_i on c,
      // -(1 - t) u_i on a, t = e . (x_b - x_a) / |x_c - x_a| (frame held fixed, see mb_lin_frame)
      int a = M.ic_at[q][0], b = M.ic_at[q][1], cc = M.ic_at[q][2];
      int comp = (M.ic_type[q] - 2) % 2, ax = (M.ic_type[q] - 2) / 2;
      double e[3], u[2][3], r[3], L = 0.0, er = 0.0;
      mb_lin_axis(xr, a, cc, e);
      mb_lin_frame(e, ax, u);
      for (int p = 0; p < 3; p++) {
        r[p] = xr[b][p] - xr[a][p];
        double lp = xr[cc][p] - xr[a][p];
        L += lp * lp;
        er += e[p] * r[p];
      }
      L = sqrt(L);
      double t = er / L, s = 0.0;
      for (int p = 0; p < 3; p++) s += u[comp][p] * (r[p] - er * e[p]);
      sig[q] = s;
      for (int p = 0; p < 3; p++) {
        Bc[q][3 * b + p] = u[comp][p];
        Bc[q][3 * cc + p] = -t * u[comp][p];
        Bc[q][3 * a + p] = -(1.0 - t) * u[comp][p];
      }
    } else if (M.ic_type[q] == 0) {
      int a = M.ic_at[q][0], b = M.ic_at[q][1];
      double d[3] = {xr[a][0] - xr[b][0], xr[a][1] - xr[b][1], xr[a][2] - xr[b][2]};
      double r = sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
      sig[q] = r;
      for (int p = 0; p < 3; p++) {
        Bc[q][3 * a + p] = d[p] / r;
        Bc[q][3 * b + p] = -d[p] / r;
      }
    } else {
      int a = M.ic_at[q][0], b = M.ic_at[q][1], cc = M.ic_at[q][2];
      double e1[3], e2[3], r1 = 0.0, r2 = 0.0;
      for (int p = 0; p < 3; p++) {
        e1[p] = xr[a][p] - xr[b][p];
        e2[p] = xr[cc][p] - xr[b][p];
        r1 += e1[p] * e1[p];
        r2 += e2[p] * e2[p];
      }
      r1 = sqrt(r1);
      r2 = sqrt(r2);
      double cth = 0.0;
      for (int p = 0; p < 3; p++) {
        e1[p] /= r1;
        e2[p] /= r2;
        cth += e1[p] * e2[p];
      }
      cth = MAX(-1.0, MIN(1.0, cth));
      sig[q] = acos(cth);
      double sth = sqrt(MAX(1.0 - cth * cth, 1.0e-12));
      for (int p = 0; p < 3; p++) {
        double ga = (cth * e1[p] - e2[p]) / (r1 * sth);
        double gc = (cth * e2[p] - e1[p]) / (r2 * sth);
        Bc[q][3 * a + p] = ga;
        Bc[q][3 * cc + p] = gc;
        Bc[q][3 * b + p] = -ga - gc;
      }
    }
  }
}


// at refresh: internal-coordinate force constants from the measured Cartesian
// Hessian H at geometry xr with raw forces fr (Wilson): B^T F B = H + sum_q phi_q d2sigma_q,
// phi = G^-1 B M^-1 f; F = G^-1 B M^-1 (H + sum phi d2sigma) M^-1 B^T G^-1
void FixBAOABMolblock::mb_gf_forceconst(MBMol &M, const double (*xr)[3], const double (*fr)[3])
{
  int n = M.n, N = 3 * n, nc = M.nic;
  if (nc == 0) return;
  double sg[MBN], Bc[MBN][MBN], G[MBN][MBN], phi[MBN];
  mb_ic_eval(M, xr, sg, Bc);
  for (int q = 0; q < nc; q++) {
    double s = 0.0;
    for (int a = 0; a < n; a++)
      for (int p = 0; p < 3; p++) s += Bc[q][3 * a + p] * fr[a][p] / M.m[a];
    phi[q] = s;
    for (int r = 0; r < nc; r++) {
      double t = 0.0;
      for (int C = 0; C < N; C++) t += Bc[q][C] * Bc[r][C] / M.m[C / 3];
      G[q][r] = t;
    }
  }
  double Gs[MBN][MBN];
  for (int q = 0; q < nc; q++)
    for (int r = 0; r < nc; r++) Gs[q][r] = G[q][r];
  mb_solve(nc, Gs, phi);
  // Hc = H + sum_q phi_q d2sigma_q  (d2sigma by central differences of the analytic gradient)
  double Hc[MBN][MBN];
  for (int A = 0; A < N; A++)
    for (int B = 0; B < N; B++) Hc[A][B] = M.Dref[A][B] * sqrt(M.m[A / 3] * M.m[B / 3]);
  const double h = 1.0e-5;
  for (int C = 0; C < N; C++) {
    double xp[MBA][3], xm[MBA][3], sp[MBN], sm2[MBN], Bp[MBN][MBN], Bm[MBN][MBN];
    for (int a = 0; a < n; a++)
      for (int p = 0; p < 3; p++) xp[a][p] = xm[a][p] = xr[a][p];
    xp[C / 3][C % 3] += h;
    xm[C / 3][C % 3] -= h;
    mb_ic_eval(M, xp, sp, Bp);
    mb_ic_eval(M, xm, sm2, Bm);
    for (int A = 0; A < N; A++) {
      double s = 0.0;
      for (int q = 0; q < nc; q++) s += phi[q] * (Bp[q][A] - Bm[q][A]) / (2.0 * h);
      Hc[A][C] += s;
    }
  }
  // W = G^-1 B M^-1  (nc x N);  F = W Hc W^T
  double W[MBN][MBN];
  for (int A = 0; A < N; A++) {
    double col[MBN];
    for (int q = 0; q < nc; q++) col[q] = Bc[q][A] / M.m[A / 3];
    for (int q = 0; q < nc; q++)
      for (int r = 0; r < nc; r++) Gs[q][r] = G[q][r];
    mb_solve(nc, Gs, col);
    for (int q = 0; q < nc; q++) W[q][A] = col[q];
  }
  for (int q = 0; q < nc; q++)
    for (int r = 0; r < nc; r++) {
      double s = 0.0;
      for (int A = 0; A < N; A++)
        for (int B = 0; B < N; B++) s += W[q][A] * 0.5 * (Hc[A][B] + Hc[B][A]) * W[r][B];
      M.Fic[q][r] = s;
    }
  for (int q = 0; q < nc; q++)
    for (int r = q + 1; r < nc; r++) M.Fic[q][r] = M.Fic[r][q] = 0.5 * (M.Fic[q][r] + M.Fic[r][q]);
  mb_lin_sym(M, M.Fic);
}

// at refresh: GF normal-mode frequencies of the fast internal coordinates with force constants
// Fic: eigenvalues of A = G^1/2 F G^1/2, G = B M^-1 B^T (sets M.nm = M.nic, M.w)
void FixBAOABMolblock::mb_gf_freqs(MBMol &M, const double (*xr)[3])
{
  int n = M.n, N = 3 * n, nc = M.nic;
  double conv = sqrt(force->ftm2v);
  M.nm = 0;
  if (nc == 0) return;
  double sg[MBN], Bc[MBN][MBN];
  mb_ic_eval(M, xr, sg, Bc);
  double **G, **V, *ev;
  memory->create(G, nc, nc, "baoab/tether:gfG");
  memory->create(V, nc, nc, "baoab/tether:gfV");
  memory->create(ev, nc, "baoab/tether:gfev");
  for (int q = 0; q < nc; q++)
    for (int r = 0; r < nc; r++) {
      double t = 0.0;
      for (int C = 0; C < N; C++) t += Bc[q][C] * Bc[r][C] / M.m[C / 3];
      G[q][r] = t;
    }
  MathEigen::Jacobi<double, double *, double **, double const *const *> ecalc(nc);
  ecalc.Diagonalize(G, ev, V);
  // eigenvalues come sorted in decreasing order
  if (ev[nc - 1] < 1.0e-10 * ev[0])
    error->one(FLERR, "Fix baoab/molblock: the bonds and angles of the molecule with atom "
               "ID {} are not independent (e.g. a linear or ring molecule)", M.tag[0]);
  double Gh[MBN][MBN];
  for (int q = 0; q < nc; q++)
    for (int r = 0; r < nc; r++) {
      double a = 0.0;
      for (int e = 0; e < nc; e++) {
        double le = MAX(ev[e], 1.0e-300);
        a += V[e][q] * sqrt(le) * V[e][r];
      }
      Gh[q][r] = a;
    }
  for (int q = 0; q < nc; q++)
    for (int r = 0; r < nc; r++) {
      double s = 0.0;
      for (int a = 0; a < nc; a++)
        for (int b = 0; b < nc; b++) s += Gh[q][a] * M.Fic[a][b] * Gh[b][r];
      G[q][r] = s;
    }
  for (int q = 0; q < nc; q++)
    for (int r = q + 1; r < nc; r++) G[q][r] = G[r][q] = 0.5 * (G[q][r] + G[r][q]);
  ecalc.Diagonalize(G, ev, V);
  for (int k = 0; k < nc; k++) M.w[k] = sqrt(MAX(ev[k], 1.0e-6 * fabs(ev[0]) + 1.0e-300)) * conv;
  M.nm = nc;
  memory->destroy(G);
  memory->destroy(V);
  memory->destroy(ev);
}


// fast (harmonic internal-coordinate) force on the atoms of molecule M at geometry xr
void FixBAOABMolblock::mb_fast_force(const MBMol &M, const double (*xr)[3], double (*ff)[3],
                                   bool old) const
{
  int n = M.n, nc = M.nic;
  for (int a = 0; a < n; a++) ff[a][0] = ff[a][1] = ff[a][2] = 0.0;
  if ((nc == 0) || !M.have_s0) return;
  double sg[MBN], Bc[MBN][MBN], g[MBN];
  mb_ic_eval(M, xr, sg, Bc);
  for (int q = 0; q < nc; q++) {
    double s = 0.0;
    for (int r = 0; r < nc; r++) s += (old ? M.Fold[q][r] : M.Fic[q][r]) * (sg[r] - M.sig0[r]);
    g[q] = s;
  }
  for (int a = 0; a < n; a++)
    for (int p = 0; p < 3; p++) {
      double s = 0.0;
      for (int q = 0; q < nc; q++) s += Bc[q][3 * a + p] * g[q];
      ff[a][p] = -s;
    }
}

// internal coordinates s of molecule M at geometry xr (local indices loc) and the raw force on
// them, phi = G^-1 B M^-1 f with G = B M^-1 B^T (atom->f must hold the raw force)
void FixBAOABMolblock::mb_ic_force(const MBMol &M, const double (*xr)[3], const int *loc, double *sg,
                                 double *phi) const
{
  double **f = atom->f;
  int N = 3 * M.n, nc = M.nic;
  double Bc[MBN][MBN], G[MBN][MBN];
  mb_ic_eval(M, xr, sg, Bc);
  for (int q = 0; q < nc; q++) {
    double s = 0.0;
    for (int a = 0; a < M.n; a++)
      for (int p = 0; p < 3; p++) s += Bc[q][3 * a + p] * f[loc[a]][p] / M.m[a];
    phi[q] = s;
    for (int r = 0; r < nc; r++) {
      double t = 0.0;
      for (int C = 0; C < N; C++) t += Bc[q][C] * Bc[r][C] / M.m[C / 3];
      G[q][r] = t;
    }
  }
  mb_solve(nc, G, phi);
}

// heff_samples > 0, every refresh_every steps after the first: force constants from the step-to-step
// differences, dphi = -F ds. The block moments D_ss = sum ds ds^T and D_ps = sum dphi ds^T enter
// exponential moving averages S (weight 1/heff_samples per block), and F = -S_ps S_ss^-1, so each
// block counts by how much the coordinates moved in it. The finite-difference F of the first refresh
// is the prior: S_ps starts at -F_fd D_ss of the first block, making the first update
// (1 - w) F_fd + w F_block. An estimate that is not positive definite is not used (the molecule
// keeps its F). The step in progress finishes with the old constants (same switch as after a
// probe refresh).
void FixBAOABMolblock::mb_reestimate()
{
  double wt = 1.0 / heff_samples;
  double wmax = 0.0;
  int nupd = 0, nrej = 0;
  int nlocal = atom->nlocal;
  for (size_t km = 0; km < mbmols.size(); km++) {
    MBMol &M = mbmols[km];
    bool counted = mb_aidx[km] < nlocal;    // count each molecule once, on its anchor's rank
    int nc = M.nic;
    if ((nc == 0) || !M.have_s0) continue;
    int loc[MBA];
    double xr[MBA][3];
    bool ok = mb_locate(M, loc, xr) && (M.nd >= nc + 1);
    double Fb[MBN][MBN];
    if (ok) {
      if (!M.has_mom) {
        for (int q = 0; q < nc; q++)
          for (int r = 0; r < nc; r++) {
            double s = 0.0;
            for (int t = 0; t < nc; t++) s += M.Fic[q][t] * M.dss[t][r];
            M.Sss[q][r] = M.dss[q][r];
            M.Sps[q][r] = -s;
          }
        M.has_mom = true;
      }
      for (int q = 0; q < nc; q++)
        for (int r = 0; r < nc; r++) {
          M.Sss[q][r] += wt * (M.dss[q][r] - M.Sss[q][r]);
          M.Sps[q][r] += wt * (M.dps[q][r] - M.Sps[q][r]);
        }
      for (int q = 0; q < nc; q++) {
        double A[MBN][MBN], x[MBN];
        for (int r = 0; r < nc; r++) {
          for (int t = 0; t < nc; t++) A[r][t] = M.Sss[r][t];
          x[r] = -M.Sps[q][r];
        }
        if (!mb_solve(nc, A, x)) ok = false;
        for (int r = 0; r < nc; r++) Fb[q][r] = x[r];
      }
    }
    if (ok) {
      // symmetrize; positive definite (Cholesky) or reject
      double L[MBN][MBN];
      for (int q = 0; q < nc; q++)
        for (int r = q; r < nc; r++) Fb[q][r] = Fb[r][q] = 0.5 * (Fb[q][r] + Fb[r][q]);
      mb_lin_sym(M, Fb);
      for (int q = 0; (q < nc) && ok; q++)
        for (int r = 0; r <= q; r++) {
          double s = Fb[q][r];
          for (int t = 0; t < r; t++) s -= L[q][t] * L[r][t];
          if (q == r) {
            if (s <= 0.0) {
              ok = false;
              break;
            }
            L[q][q] = sqrt(s);
          } else {
            L[q][r] = s / L[r][r];
          }
        }
    }
    M.nd = 0;
    if (ok) {
      if (!M.pending)
        for (int q = 0; q < nc; q++)
          for (int r = 0; r < nc; r++) M.Fold[q][r] = M.Fic[q][r];
      M.pending = true;
      for (int q = 0; q < nc; q++)
        for (int r = 0; r < nc; r++) M.Fic[q][r] = Fb[q][r];
      mb_gf_freqs(M, xr);
      if (counted) nupd++;
    } else if (counted) {
      nrej++;
    }
    for (int k = 0; k < M.nm; k++) wmax = MAX(wmax, M.w[k]);
  }
  mb_last_refresh = mb_step;
  MPI_Allreduce(&wmax, &mb_wmax, 1, MPI_DOUBLE, MPI_MAX, world);
  mb_wmax = MAX(mb_wmax, mb_wbig);
  mb_nin = mb_inner_user;
  if (mb_nin == 0) {
    mb_nin = (int) ceil(mb_wmax * update->dt / 0.3);
    mb_nin = MAX(2, mb_nin + (mb_nin % 2));
  }
  if (mb_verbose) {
    int cnt[2] = {nupd, nrej}, all[2];
    MPI_Allreduce(cnt, all, 2, MPI_INT, MPI_SUM, world);
    double fsum[MBN] = {0.0}, fall[MBN];
    int nf = 0, nfall;
    for (size_t km = 0; km < mbmols.size(); km++) {
      const MBMol &M = mbmols[km];
      if ((mb_aidx[km] < nlocal) && (M.nic == mbmols.front().nic)) {
        nf++;
        for (int q = 0; q < M.nic; q++) fsum[q] += M.Fic[q][q];
      }
    }
    MPI_Allreduce(fsum, fall, MBN, MPI_DOUBLE, MPI_SUM, world);
    MPI_Allreduce(&nf, &nfall, 1, MPI_INT, MPI_SUM, world);
    if (comm->me == 0) {
      std::string s = fmt::format("MOLBLOCK re-estimate step {}: {} molecules updated, {} kept; "
                                  "fastest w*dt = {:.3f}, {} inner substeps; mean diagonal F:",
                                  mb_step, all[0], all[1], mb_wmax * update->dt, mb_nin);
      if (!mbmols.empty())
        for (int q = 0; q < mbmols.front().nic; q++) s += fmt::format(" {:.2f}", fall[q] / MAX(nfall, 1));
      utils::logmesg(lmp, s + "\n");
    }
  }
}

// atom->f holds the raw force at x on entry (owned atoms, and ghosts after the forward comm in
// mb_initial_integrate()); on exit the slow force f - f_fast for every atom of this rank's
// molecule copies, owned or ghost
void FixBAOABMolblock::mb_prepare()
{
  double **f = atom->f;
  int nlocal = atom->nlocal;
  mb_gather();
  // force constants every refresh_every steps: heff_samples = 0, finite-difference probes (the
  // instantaneous curvature); heff_samples > 0, probes only at the first refresh, afterwards a
  // thermally averaged estimate from the trajectory (no extra force evaluations)
  if (mb_last_refresh < 0) mb_refresh();
  else if ((mb_step - mb_last_refresh) >= refresh_every) {
    if (heff_samples > 0) mb_reestimate();
    else mb_refresh();
  }
  mb_member.assign(nlocal, 0);
  for (auto &M : mbmols) {
    int loc[MBA];
    double xr[MBA][3];
    if (!mb_locate(M, loc, xr))
      error->one(FLERR, "Fix baoab/molblock: the molecule of atom ID {} is not fully within "
                 "this processor's ghost atoms; increase the communication cutoff (comm_modify cutoff)",
                 M.tag[0]);
    M.valid = true;
    for (int a = 0; a < M.n; a++)
      if (loc[a] < nlocal) mb_member[loc[a]] = 1;
    int nc = M.nic;
    if (nc == 0) continue;
    mb_lin_reframe(M, xr);
    double sg[MBN], phi[MBN];
    mb_ic_force(M, xr, loc, sg, phi);
    // trajectory estimate of F: consecutive differences, dphi = -F ds (the slowly moving center
    // the molecule vibrates about cancels from the differences but not from the values)
    if (M.nd == 0)
      for (int q = 0; q < nc; q++)
        for (int r = 0; r < nc; r++) M.dss[q][r] = M.dps[q][r] = 0.0;
    if (M.hprev) {
      M.nd++;
      for (int q = 0; q < nc; q++)
        for (int r = 0; r < nc; r++) {
          double dsr = sg[r] - M.sprev[r];
          M.dss[q][r] += (sg[q] - M.sprev[q]) * dsr;
          M.dps[q][r] += (phi[q] - M.pprev[q]) * dsr;
        }
    }
    M.hprev = true;
    for (int q = 0; q < nc; q++) {
      M.sprev[q] = sg[q];
      M.pprev[q] = phi[q];
    }
    if (!M.have_s0) {
      // anchor s0 at the center: s0 = s + F^-1 phi
      double Fm[MBN][MBN], d[MBN];
      for (int q = 0; q < nc; q++) {
        d[q] = phi[q];
        for (int r = 0; r < nc; r++) Fm[q][r] = M.Fic[q][r];
      }
      mb_solve(nc, Fm, d);
      for (int q = 0; q < nc; q++) M.sig0[q] = (M.ic_type[q] >= 2) ? 0.0 : sg[q] + d[q];
      M.have_s0 = true;
    }
    double ff[MBA][3];
    mb_fast_force(M, xr, ff, M.pending);
    for (int a = 0; a < M.n; a++)
      for (int p = 0; p < 3; p++) f[loc[a]][p] -= ff[a][p];
  }
  if (mb_anybig) {
    if (!mb_anchored) mb_big_anchor();
    mb_big_guard();
    mb_big_force();
    for (int i = 0; i < nlocal; i++) {
      if (!(atom->mask[i] & groupbit) || !mb_isbig(i)) continue;
      mb_member[i] = 1;
      for (int p = 0; p < 3; p++) f[i][p] -= mb_ft[(size_t) i * 3 + p];
    }
  }
}

/* ----------------------------------------------------------------------
   molblock outer step, first half: B_slow(dt/2) [B_fast A B_fast]^n with
   O mid-loop. The only communication is the forward comm of velocities
   and forces at its start; afterwards every rank integrates its own copy
   of each molecule with an owned atom (ghost members included) and keeps
   the result for the owned atoms only. Copies agree because they start
   from the same data and draw the same noise (mb_gauss()).
------------------------------------------------------------------------- */

void FixBAOABMolblock::mb_initial_integrate()
{
  double **x = atom->x;
  double **v = atom->v;
  double **f = atom->f;
  double *mass = atom->mass;
  double *rmass = atom->rmass;
  int *type = atom->type;
  int *mask = atom->mask;
  tagint *tag = atom->tag;
  int nlocal = atom->nlocal;
  double dt = update->dt;
  double kT = force->boltz * t_target / force->mvv2e;
  double c1s = exp(-gamma_soft * dt), s1s = sqrt(kT * (-std::expm1(-2.0 * gamma_soft * dt)));

  mb_commflag = 1;
  comm->forward_comm(this, 6);
  mb_commflag = 0;

  // positions and forces are those of the end of the last step (the first refresh counts as step 1)
  mb_step = (mb_last_refresh < 0) ? update->ntimestep : update->ntimestep - 1;
  mb_prepare();

  // molecules refreshed just now switch to their new force constants: the slow force at the same
  // x changes by f_fast(old F) - f_fast(new F) (the last step closed with the old F)
  for (auto &M : mbmols) {
    if (!M.pending) continue;
    int loc[MBA];
    double xr[MBA][3], fo[MBA][3], fn[MBA][3];
    mb_locate(M, loc, xr);
    mb_fast_force(M, xr, fo, true);
    mb_fast_force(M, xr, fn, false);
    for (int a = 0; a < M.n; a++)
      for (int p = 0; p < 3; p++) f[loc[a]][p] += fo[a][p] - fn[a][p];
    M.pending = false;
  }
  mb_scatter();

  int nin = MAX(1, mb_nin);
  double h = dt / nin, hf = 0.5 * h * force->ftm2v;
  int omid = nin / 2;

  // molecules: B_slow, then velocity Verlet substeps under the fast force, O mid-loop
  for (auto &M : mbmols) {
    int loc[MBA];
    double xr[MBA][3], xa[MBA][3], va[MBA][3], ff[MBA][3];
    mb_locate(M, loc, xr);
    for (int a = 0; a < M.n; a++)
      for (int p = 0; p < 3; p++) {
        xa[a][p] = x[loc[a]][p];
        va[a][p] = v[loc[a]][p] + dtf * f[loc[a]][p] / M.m[a];
      }
    for (int s = 0; s < nin; s++) {
      mb_rel(M, xa, xr);
      mb_fast_force(M, xr, ff);
      for (int a = 0; a < M.n; a++)
        for (int p = 0; p < 3; p++) {
          va[a][p] += hf * ff[a][p] / M.m[a];
          xa[a][p] += h * va[a][p];
          xr[a][p] += h * va[a][p];
        }
      mb_fast_force(M, xr, ff);
      for (int a = 0; a < M.n; a++)
        for (int p = 0; p < 3; p++) va[a][p] += hf * ff[a][p] / M.m[a];
      if ((s == omid - 1) || (nin == 1))
        for (int a = 0; a < M.n; a++) {
          double sv = s1s / sqrt(M.m[a]);
          for (int p = 0; p < 3; p++) va[a][p] = c1s * va[a][p] + sv * mb_gauss(M.tag[a], p);
        }
    }
    for (int a = 0; a < M.n; a++) {
      if (loc[a] >= nlocal) continue;
      for (int p = 0; p < 3; p++) {
        x[loc[a]][p] = xa[a][p];
        v[loc[a]][p] = va[a][p];
      }
    }
  }

  // everything else: B_slow, drift, O mid-loop
  for (int i = 0; i < nlocal; i++) {
    if (!(mask[i] & groupbit) || mb_member[i]) continue;
    double mi = rmass ? rmass[i] : mass[type[i]];
    double sv = s1s / sqrt(mi);
    for (int k = 0; k < 3; k++) v[i][k] += dtf * f[i][k] / mi;
    for (int s = 0; s < nin; s++) {
      for (int k = 0; k < 3; k++) x[i][k] += h * v[i][k];
      if ((s == omid - 1) || (nin == 1))
        for (int k = 0; k < 3; k++) v[i][k] = c1s * v[i][k] + sv * mb_gauss(tag[i], k);
    }
  }

  // atoms of large molecules: the same substeps under the bond and angle terms. A term can reach
  // across processors, so the displacement of every substep is sent to the ghost atoms
  if (mb_anybig) {
    mb_dx.assign((size_t) (nlocal + atom->nghost) * 3, 0.0);
    for (int i = 0; i < nlocal; i++) {
      if (!(mask[i] & groupbit) || !mb_isbig(i)) continue;
      double mi = rmass ? rmass[i] : mass[type[i]];
      for (int k = 0; k < 3; k++) v[i][k] += dtf * f[i][k] / mi;
    }
    mb_big_force();
    for (int s = 0; s < nin; s++) {
      for (int i = 0; i < nlocal; i++) {
        if (!(mask[i] & groupbit) || !mb_isbig(i)) continue;
        double mi = rmass ? rmass[i] : mass[type[i]];
        for (int k = 0; k < 3; k++) {
          v[i][k] += hf * mb_ft[(size_t) i * 3 + k] / mi;
          double d = h * v[i][k];
          x[i][k] += d;
          mb_dx[(size_t) i * 3 + k] = d;
        }
      }
      mb_commflag = 3;
      comm->forward_comm(this, 3);
      mb_commflag = 0;
      mb_big_force();
      bool ostep = (s == omid - 1) || (nin == 1);
      for (int i = 0; i < nlocal; i++) {
        if (!(mask[i] & groupbit) || !mb_isbig(i)) continue;
        double mi = rmass ? rmass[i] : mass[type[i]];
        double sv = s1s / sqrt(mi);
        for (int k = 0; k < 3; k++) {
          v[i][k] += hf * mb_ft[(size_t) i * 3 + k] / mi;
          if (ostep) v[i][k] = c1s * v[i][k] + sv * mb_gauss(tag[i], k);
        }
      }
    }
  }
}

// number of stiff internal modes of molecule M at its refresh geometry xr: the refresh Hessian
// (M.Dref) diagonalized within the span of the mass-weighted bond/angle gradients (orthonormalized);
// a mode is stiff if omega*dt > theta
int FixBAOABMolblock::mb_stiff_modes(const MBMol &M, const double (*xr)[3]) const
{
  int n = M.n, N = 3 * n;
  double conv = sqrt(force->ftm2v);
  double E[MBN][MBN], sg[MBN], Bc[MBN][MBN];
  int ne = 0;
  mb_ic_eval(M, xr, sg, Bc);
  for (int q = 0; q < M.nic; q++) {
    double g[MBN];
    for (int A = 0; A < N; A++) g[A] = Bc[q][A] / sqrt(M.m[A / 3]);
    for (int e = 0; e < ne; e++) {
      double dp = 0.0;
      for (int A = 0; A < N; A++) dp += E[e][A] * g[A];
      for (int A = 0; A < N; A++) g[A] -= dp * E[e][A];
    }
    double nn = 0.0;
    for (int A = 0; A < N; A++) nn += g[A] * g[A];
    if (nn < 1.0e-12) continue;
    for (int A = 0; A < N; A++) E[ne][A] = g[A] / sqrt(nn);
    ne++;
  }
  if (ne == 0) return 0;
  double **K, **V, *ev;
  memory->create(K, ne, ne, "baoab/tether:mbK");
  memory->create(V, ne, ne, "baoab/tether:mbKV");
  memory->create(ev, ne, "baoab/tether:mbKev");
  for (int e = 0; e < ne; e++)
    for (int f2 = 0; f2 < ne; f2++) {
      double s = 0.0;
      for (int A = 0; A < N; A++)
        for (int B = 0; B < N; B++) s += E[e][A] * M.Dref[A][B] * E[f2][B];
      K[e][f2] = s;
    }
  for (int e = 0; e < ne; e++)
    for (int f2 = e + 1; f2 < ne; f2++) K[e][f2] = K[f2][e] = 0.5 * (K[e][f2] + K[f2][e]);
  MathEigen::Jacobi<double, double *, double **, double const *const *> ecalc(ne);
  ecalc.Diagonalize(K, ev, V);
  int nstiff = 0;
  for (int m = 0; m < ne; m++)
    if ((ev[m] > 0.0) && (sqrt(ev[m]) * conv * update->dt > theta)) nstiff++;
  memory->destroy(K);
  memory->destroy(V);
  memory->destroy(ev);
  return nstiff;
}

/* molblock outer step, second half: B_slow(dt/2) with the slow force f - f_fast at the new x.

   Corrected kinetic energy. The velocities at the end of a step give a kinetic temperature that is
   too low by (omega*dt)^2/4 for every vibration of frequency omega that is left to the large step
   (the positions are sampled correctly; -4% on a peptide at 4 fs). The velocities just before
   this closing kick of the slow force do not have that error: for a vibration on the large step
   they are the half-step velocities, v - (dt/2) omega^2 x, whose mean square is kT/m. Along a fast
   coordinate it is the other way round: the slow force has a nearly constant part there (what the
   harmonic fast model leaves over), the end-of-step velocity is the right one and the velocity before
   the kick is too large (water read +15 K at 4 fs). So for the small molecules the kick is undone
   only perpendicular to the fast coordinates: v_c = v_end - (dt/2) (a - a_par), with
   a_par = M^-1 B^T G^-1 B a the part of the slow acceleration a along the molecule's bonds and angles.
   For the atoms of large molecules that projection would need a solve over the whole molecule at
   every step and the full kick is undone (peptide: within 2 K of the target from 2 to 4 fs). The
   kinetic energy of v_c is stored per atom (mb_ke) and gives the temperature of compute_vector().
   The dynamics are not changed; the forces on ghost atoms this needs cost one exchange per step. */
void FixBAOABMolblock::mb_final_integrate()
{
  double **v = atom->v;
  double **f = atom->f;
  double *mass = atom->mass;
  double *rmass = atom->rmass;
  int *type = atom->type;
  int *mask = atom->mask;
  int nlocal = atom->nlocal;

  mb_commflag = 1;
  comm->forward_comm(this, 6);
  mb_commflag = 0;
  mb_gather();
  mb_member.assign(nlocal, 0);
  const double kefac = 0.5 * force->mvv2e;
  for (int i = 0; i < nlocal; i++) mb_ke[i] = 0.0;
  for (auto &M : mbmols) {
    int loc[MBA];
    double xr[MBA][3], ff[MBA][3];
    if (!mb_locate(M, loc, xr))
      error->one(FLERR, "Fix baoab/molblock: the molecule of atom ID {} is not fully within "
                 "this processor's ghost atoms; increase the communication cutoff (comm_modify cutoff)",
                 M.tag[0]);
    mb_fast_force(M, xr, ff);
    // part of the slow acceleration along the molecule's fast coordinates, M^-1 B^T G^-1 B a
    double apar[MBA][3];
    for (int a = 0; a < M.n; a++) apar[a][0] = apar[a][1] = apar[a][2] = 0.0;
    int nc = M.nic;
    if ((nc > 0) && M.have_s0) {
      double sg[MBN], Bc[MBN][MBN], G[MBN][MBN], lam[MBN];
      mb_ic_eval(M, xr, sg, Bc);
      for (int q = 0; q < nc; q++) {
        double sum = 0.0;
        for (int a = 0; a < M.n; a++)
          for (int p = 0; p < 3; p++) sum += Bc[q][3 * a + p] * (f[loc[a]][p] - ff[a][p]) / M.m[a];
        lam[q] = sum;
        for (int r = 0; r < nc; r++) {
          double t = 0.0;
          for (int C = 0; C < 3 * M.n; C++) t += Bc[q][C] * Bc[r][C] / M.m[C / 3];
          G[q][r] = t;
        }
      }
      if (mb_solve(nc, G, lam))
        for (int a = 0; a < M.n; a++)
          for (int p = 0; p < 3; p++) {
            double sum = 0.0;
            for (int q = 0; q < nc; q++) sum += Bc[q][3 * a + p] * lam[q];
            apar[a][p] = sum / M.m[a];
          }
    }
    for (int a = 0; a < M.n; a++) {
      int i = loc[a];
      if (i >= nlocal) continue;
      mb_member[i] = 1;
      double vc[3];
      for (int p = 0; p < 3; p++) vc[p] = v[i][p] + dtf * apar[a][p];
      mb_ke[i] = kefac * M.m[a] * (vc[0] * vc[0] + vc[1] * vc[1] + vc[2] * vc[2]);
      for (int p = 0; p < 3; p++) v[i][p] += dtf * (f[i][p] - ff[a][p]) / M.m[a];
    }
  }
  if (mb_anybig) {
    mb_big_force();
    for (int i = 0; i < nlocal; i++) {
      if (!(mask[i] & groupbit) || !mb_isbig(i)) continue;
      mb_member[i] = 1;
      double mi = rmass ? rmass[i] : mass[type[i]];
      mb_ke[i] = kefac * mi * (v[i][0] * v[i][0] + v[i][1] * v[i][1] + v[i][2] * v[i][2]);
      for (int p = 0; p < 3; p++) v[i][p] += dtf * (f[i][p] - mb_ft[(size_t) i * 3 + p]) / mi;
    }
  }
  for (int i = 0; i < nlocal; i++) {
    if (!(mask[i] & groupbit) || mb_member[i]) continue;
    double mi = rmass ? rmass[i] : mass[type[i]];
    mb_ke[i] = kefac * mi * (v[i][0] * v[i][0] + v[i][1] * v[i][1] + v[i][2] * v[i][2]);
    for (int k = 0; k < 3; k++) v[i][k] += dtf * f[i][k] / mi;
  }
}

/* ----------------------------------------------------------------------
   global vector [1]: corrected kinetic temperature of the fix group, from the
   per-atom corrected kinetic energies and 3 degrees of freedom per atom (the
   thermostat acts on every degree of freedom)
------------------------------------------------------------------------- */

double FixBAOABMolblock::compute_vector(int /*n*/)
{
  int nlocal = atom->nlocal;
  int *mask = atom->mask;
  double sum = 0.0, all;
  for (int i = 0; i < nlocal; i++)
    if (mask[i] & groupbit) sum += mb_ke[i];
  MPI_Allreduce(&sum, &all, 1, MPI_DOUBLE, MPI_SUM, world);
  if (mb_ngroup == 0) return 0.0;
  return 2.0 * all / (3.0 * mb_ngroup * force->boltz);
}

