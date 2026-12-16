/* ----------------------------------------------------------------------
   LAMMPS - Large-scale Atomic/Molecular Massively Parallel Simulator
   https://www.lammps.org/, Sandia National Laboratories

   Copyright (2003) Sandia Corporation.  Under the terms of Contract
   DE-AC04-94AL85000 with Sandia Corporation, the U.S. Government retains
   certain rights in this software.  This software is distributed under
   the GNU General Public License.

   See the README file in the top-level LAMMPS directory.
------------------------------------------------------------------------- */

#include "fix_baoab_hrespa.h"

#include "atom.h"
#include "comm.h"
#include "domain.h"
#include "error.h"
#include "force.h"
#include "kspace.h"
#include "math_eigen.h"
#include "memory.h"
#include "neighbor.h"
#include "pair.h"
#include "platform.h"
#include "random_mars.h"
#include "safe_pointers.h"
#include "text_file_reader.h"
#include "tokenizer.h"
#include "universe.h"
#include "update.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <map>


using namespace LAMMPS_NS;
using namespace FixConst;

/* ---------------------------------------------------------------------- */

FixBAOABHRespa::FixBAOABHRespa(LAMMPS *lmp, int narg, char **arg) :
    FixBAOABTetherBase(lmp, narg, arg, "Fix baoab/hrespa"), inner_user(0), nin(1),
    inner_kind(-1), middle(0), cut(0.0), wmax(0.0), eps(0.0), file_in(nullptr), file_out(nullptr),
    ready(false), natoms_ref(0), restored(false), fin_step(-1), moll(0), fin_x_step(-1),
    moll_active(false), moll_ec(0.0),
    student(nullptr), n_student_calls(0), n_student_calls_run0(0), nb_build(-1), nb_dmax(0.0), nb_pair(0.0), nb_e(0.0), nb_emax(0.0)
{
  build_worlds = 1;
  student_suffix = lmp->suffix_enable;
  int iarg = 7;
  while (iarg < narg) {
    if (strcmp(arg[iarg], "inner") == 0) {
      if (iarg + 2 > narg) utils::missing_cmd_args(FLERR, "fix baoab/hrespa inner", error);
      inner_user = utils::inumeric(FLERR, arg[iarg + 1], false, lmp);
      if (inner_user < 0) error->all(FLERR, iarg + 1, "Fix baoab/hrespa inner must be >= 0");
      iarg += 2;
    } else if (strcmp(arg[iarg], "cut") == 0) {
      if (iarg + 2 > narg) utils::missing_cmd_args(FLERR, "fix baoab/hrespa cut", error);
      cut = utils::numeric(FLERR, arg[iarg + 1], false, lmp);
      if (cut <= 0.0) error->all(FLERR, iarg + 1, "Fix baoab/hrespa cut must be > 0");
      iarg += 2;
    } else if (strcmp(arg[iarg], "eps") == 0) {
      if (iarg + 2 > narg) utils::missing_cmd_args(FLERR, "fix baoab/hrespa eps", error);
      eps = utils::numeric(FLERR, arg[iarg + 1], false, lmp);
      if (eps <= 0.0) error->all(FLERR, iarg + 1, "Fix baoab/hrespa eps must be > 0");
      iarg += 2;
    } else if (strcmp(arg[iarg], "read") == 0) {
      if (iarg + 2 > narg) utils::missing_cmd_args(FLERR, "fix baoab/hrespa read", error);
      delete[] file_in;
      file_in = utils::strdup(arg[iarg + 1]);
      iarg += 2;
    } else if (strcmp(arg[iarg], "write") == 0) {
      if (iarg + 2 > narg) utils::missing_cmd_args(FLERR, "fix baoab/hrespa write", error);
      delete[] file_out;
      file_out = utils::strdup(arg[iarg + 1]);
      iarg += 2;
    } else if (strcmp(arg[iarg], "student_style") == 0) {
      std::vector<std::string> w;
      iarg = parse_counted_args(narg, arg, iarg, w);
      student_name = w[0];
      student_settings.assign(w.begin() + 1, w.end());
    } else if (strcmp(arg[iarg], "student_coeff") == 0) {
      iarg = parse_counted_args(narg, arg, iarg, student_coeff);
    } else if (strcmp(arg[iarg], "middle") == 0) {
      if (iarg + 2 > narg) utils::missing_cmd_args(FLERR, "fix baoab/hrespa middle", error);
      middle = utils::inumeric(FLERR, arg[iarg + 1], false, lmp);
      if (middle < 0) error->all(FLERR, iarg + 1, "Fix baoab/hrespa middle must be >= 0");
      iarg += 2;
    } else if (strcmp(arg[iarg], "mollify") == 0) {
      if (iarg + 2 > narg) utils::missing_cmd_args(FLERR, "fix baoab/hrespa mollify", error);
      moll = utils::logical(FLERR, arg[iarg + 1], false, lmp);
      iarg += 2;
    } else if (strcmp(arg[iarg], "inner_force") == 0) {
      if (iarg + 2 > narg) utils::missing_cmd_args(FLERR, "fix baoab/hrespa inner_force", error);
      if (strcmp(arg[iarg + 1], "harmonic") == 0) inner_kind = HARMONIC;
      else if (strcmp(arg[iarg + 1], "student") == 0) inner_kind = STUDENT;
      else if (strcmp(arg[iarg + 1], "graft") == 0) inner_kind = GRAFT;
      else error->all(FLERR, iarg + 1, "Fix baoab/hrespa inner_force must be harmonic, student or graft");
      iarg += 2;
    } else {
      error->all(FLERR, iarg, "Unknown fix baoab/hrespa keyword {}", arg[iarg]);
    }
  }
  if (igroup != 0) error->all(FLERR, 1, "Fix baoab/hrespa must be applied to group all");
  // the student's neighbor list must stay valid through the substeps: the fix asks for a rebuild
  // when the next step could carry an atom past half the skin (see initial_integrate())
  if (!student_name.empty()) {
    force_reneighbor = 1;
    next_reneighbor = -1;
  }
  if (student_name.empty() != student_coeff.empty())
    error->all(FLERR, "Fix baoab/hrespa: student_style and student_coeff must be given together");
  if (inner_kind < 0) inner_kind = student_name.empty() ? HARMONIC : GRAFT;
  if ((inner_kind != HARMONIC) && student_name.empty())
    error->all(FLERR, "Fix baoab/hrespa inner_force student or graft requires student_style and "
               "student_coeff");
  if ((middle > 0) && (inner_kind != GRAFT))
    error->all(FLERR, "Fix baoab/hrespa middle requires inner_force graft (and a student)");
  if (moll && (middle > 0))
    error->all(FLERR, "Fix baoab/hrespa mollify is not available with middle");
  vector_flag = 1;    // f_ID[1]: the mollify energy term (0 without mollify)
  size_vector = 1;
  extvector = 1;
  if ((inner_kind == STUDENT) && file_in)
    error->all(FLERR, "Fix baoab/hrespa inner_force student does not use a harmonic model: "
               "remove read");
}

/* ---------------------------------------------------------------------- */

FixBAOABHRespa::~FixBAOABHRespa()
{
  delete[] file_in;
  delete[] file_out;
  delete student;
}

/* ---------------------------------------------------------------------- */

void FixBAOABHRespa::init()
{
  FixBAOAB::init();
  // the friction must act on a timescale longer than one step (damp is in the run's time
  // units, so a value copied between unit systems is off by orders of magnitude)
  if (gamma * update->dt > 1.0)
    error->all(FLERR, Error::NOLASTLINE, "Fix baoab/hrespa damp {} is shorter than one timestep "
               "({}): the thermostat would re-randomize velocities every step. damp is in the "
               "run's time units; a typical choice is about 100 times the timestep, here {}",
               1.0 / gamma, update->dt, 100.0 * update->dt);
  if (atom->map_style == Atom::MAP_NONE)
    error->all(FLERR, Error::NOLASTLINE, "Fix baoab/hrespa requires atom_modify map (yes|array)");

  // the student is constructed once, but (like force->pair) re-initialized for every run, which
  // registers its own neighbor list request
  if (!student_name.empty()) {
    if (!student)
      student = create_aux_pair(student_name, student_settings, student_coeff, "student", student_suffix);
    if (student->kokkosable && lmp->kokkos)
      error->all(FLERR, Error::NOLASTLINE, "Fix baoab/hrespa: the student pair style must run on "
                 "the host (use a non-KOKKOS style, or suffix off around the fix command)");
    student->init();
  }
}

/* ---------------------------------------------------------------------- */

/* ----------------------------------------------------------------------
   mollify at the setup of a run whose model already exists (a run after the first, or after a
   restart): the setup force call is mollified too, so the first step's outer kick uses the filtered
   slow force as in a continuous run (as fix baoab/molblock). The first run builds or reads the model
   in setup(), after the setup force call, and starts unmollified.
------------------------------------------------------------------------- */

void FixBAOABHRespa::setup_pre_force(int vflag)
{
  fin_step = -1;
  if (moll && !mdblk.empty()) pre_force(vflag);
}

void FixBAOABHRespa::setup(int vflag)
{
  bool mollified = moll_active;
  fin_step = -1;
  fin_x_step = -1;
  moll_ec = 0.0;
  n_student_calls_run0 = n_student_calls;
  rem2.assign(atom->ntypes + 1, 0.0);
  mid2.assign(atom->ntypes + 1, 0.0);
  remn.assign(atom->ntypes + 1, 0);
  nb_dmax = nb_pair = nb_e = nb_emax = 0.0;
  nb_xs.clear();
  nb_save();
  setup_model();
  if (mollified) post_force(vflag);
}

// positions of the owned atoms at the latest neighbor list build (called while they are unchanged:
// at setup and at the start of a step, before the substeps move them)
void FixBAOABHRespa::nb_save()
{
  double **x = atom->x;
  int nlocal = atom->nlocal;
  nb_x.resize(3 * (size_t) nlocal);
  for (int i = 0; i < nlocal; i++)
    for (int a = 0; a < 3; a++) nb_x[3 * i + a] = x[i][a];
  nb_build = neighbor->lastcall;
}

/* ---------------------------------------------------------------------- */

void FixBAOABHRespa::post_run()
{
  if (student && (comm->me == 0))
    utils::logmesg(lmp, "  baoab/hrespa: {} student force evaluations in this run\n",
                   n_student_calls - n_student_calls_run0);
  // the student is evaluated within the timestep with the neighbor list of its start: a pair of atoms
  // can be missed only if together they moved more than the skin since the list was built. Upper
  // bound over the run: the largest two-atom sum on one processor, or the largest single distances
  // of two processors added
  if (student) {
    int np = comm->nprocs;
    double mine[2] = {nb_pair, nb_dmax};
    std::vector<double> all(2 * (size_t) np);
    MPI_Allgather(mine, 2, MPI_DOUBLE, all.data(), 2, MPI_DOUBLE, world);
    double bound = 0.0, d1 = 0.0, d2 = 0.0;
    for (int p = 0; p < np; p++) {
      bound = MAX(bound, all[2 * p]);
      double d = all[2 * p + 1];
      if (d > d1) {
        d2 = d1;
        d1 = d;
      } else if (d > d2) {
        d2 = d;
      }
    }
    if (np > 1) bound = MAX(bound, d1 + d2);
    if ((bound > neighbor->skin) && (comm->me == 0))
      error->warning(FLERR, "Fix baoab/hrespa: two atoms may together have moved up to {:.4g} from "
                     "their positions at the last neighbor list build, more than the neighbor skin "
                     "({:.4g}), before a student force evaluation: the student may have missed a "
                     "neighbor. Atoms moved up to {:.4g} within one timestep; use a skin (neighbor "
                     "command) of at least {:.4g}", bound, neighbor->skin, nb_emax,
                     MAX(2.5 * nb_emax, 1.25 * neighbor->skin));
  }

  // rms of the outer remainder (force - fast force; it is applied as the outer kicks) and of
  // the middle force, per force component, by atom type, over the steps of this run
  int nt = atom->ntypes;
  std::vector<double> r(nt + 1, 0.0), q(nt + 1, 0.0);
  std::vector<bigint> c(nt + 1, 0);
  MPI_Allreduce(rem2.data(), r.data(), nt + 1, MPI_DOUBLE, MPI_SUM, world);
  MPI_Allreduce(mid2.data(), q.data(), nt + 1, MPI_DOUBLE, MPI_SUM, world);
  MPI_Allreduce(remn.data(), c.data(), nt + 1, MPI_LMP_BIGINT, MPI_SUM, world);
  if (comm->me != 0) return;
  std::string line = "  baoab/hrespa: rms outer remainder by atom type:";
  std::string mline = "  baoab/hrespa: rms middle force by atom type:";
  for (int t = 1; t <= nt; t++)
    if (c[t] > 0) {
      line += fmt::format(" {} {:.4g}", t, sqrt(r[t] / (3.0 * c[t])));
      mline += fmt::format(" {} {:.4g}", t, sqrt(q[t] / (3.0 * c[t])));
    }
  utils::logmesg(lmp, line + " (force units)\n");
  if (middle > 0) utils::logmesg(lmp, mline + " (force units)\n");
}

/* ---------------------------------------------------------------------- */

double FixBAOABHRespa::memory_usage()
{
  double bytes = (double) (xref.size() + fref.size() + mass_id.size() + hm.K.size() + fin.size() +
                          fs.size()) * sizeof(double);
  bytes += (double) hm.rowptr.size() * sizeof(bigint) + (double) hm.col.size() * sizeof(tagint);
  return bytes;
}

/* ----------------------------------------------------------------------
   restart payload: version, inner kind, middle, N, cut, fastest frequency, x_ref and f_ref
   (3 (N + 1) each), the student's force at x_ref and the mollify filter (length, values each), then
   the teacher's and the student's harmonic models
   (number of blocks B, rowptr (N + 2), B column IDs, 9 B values; B = -1 for an empty model).
   IDs and counts are stored as doubles (exact below 2^53).
------------------------------------------------------------------------- */

void FixBAOABHRespa::restart_payload(std::vector<double> &p) const
{
  // nothing built yet: a restarted run builds or reads the model as usual; the model is replicated,
  // only rank 0's copy is written
  if (!ready || (comm->me != 0)) return;
  p = {1.0, (double) inner_kind, (double) middle, (double) natoms_ref, cut, wmax};
  p.insert(p.end(), xref.begin(), xref.end());
  p.insert(p.end(), fref.begin(), fref.end());
  for (const auto *v : {&fsref, &mdblk}) {
    p.push_back((double) v->size());
    p.insert(p.end(), v->begin(), v->end());
  }
  for (const HModel *m : {&hm, &hs}) {
    if (m->rowptr.empty()) {
      p.push_back(-1.0);
      continue;
    }
    p.push_back((double) m->col.size());
    for (auto r : m->rowptr) p.push_back((double) r);
    for (auto c : m->col) p.push_back((double) c);
    p.insert(p.end(), m->K.begin(), m->K.end());
  }
}

void FixBAOABHRespa::restart_apply(const double *p, bigint n)
{
  if (n == 0) return;
  if ((n < 6) || (p[0] != 1.0))
    error->all(FLERR, "Fix baoab/hrespa: the restart file holds a model in an unknown layout");
  if (((int) p[1] != inner_kind) || ((int) p[2] != middle))
    error->all(FLERR, "Fix baoab/hrespa: the restart file's model was made for a different inner "
               "force (inner/student/middle settings); use the same fix settings as the first run");
  bigint N = (bigint) p[3];
  if (N != atom->natoms)
    error->all(FLERR, "Fix baoab/hrespa: the restart file's model has {} atoms, the system {}", N,
               atom->natoms);
  if ((cut > 0.0) && (cut != p[4]) && (comm->me == 0))
    error->warning(FLERR, "Fix baoab/hrespa: cut {} differs from the restart file's model ({}); the "
                   "model is used as it was built", cut, p[4]);
  cut = p[4];
  wmax = p[5];
  bigint k = 6;
  size_t nx = 3 * (size_t) (N + 1);
  xref.assign(p + k, p + k + nx);
  k += nx;
  fref.assign(p + k, p + k + nx);
  k += nx;
  for (auto *v : {&fsref, &mdblk}) {
    auto nv = (size_t) p[k++];
    v->assign(p + k, p + k + nv);
    k += nv;
  }
  for (HModel *m : {&hm, &hs}) {
    *m = HModel();
    auto nb = (bigint) p[k++];
    if (nb < 0) continue;
    m->rowptr.resize(N + 2);
    for (bigint i = 0; i < N + 2; i++) m->rowptr[i] = (bigint) p[k++];
    m->col.resize(nb);
    for (bigint b = 0; b < nb; b++) m->col[b] = (tagint) p[k++];
    m->K.assign(p + k, p + k + 9 * nb);
    k += 9 * nb;
  }
  if (k != n) error->all(FLERR, "Fix baoab/hrespa: inconsistent model data in the restart file");
  if (moll && (mdblk.size() != 9 * (size_t) (N + 1)))
    error->all(FLERR, "Fix baoab/hrespa: mollify yes, but the restart file's run did not use mollify");
  natoms_ref = N;
  ready = true;
  restored = true;
}

/* ----------------------------------------------------------------------
   The harmonic inner model (see the header) is
     F_h(x) = f_ref - K (x - x_ref),
   with K symmetric, cut at "cut" (atom pairs farther apart at x_ref are dropped) and the
   acoustic sum rule restored exactly (diagonal blocks from the off-diagonal ones, after a
   small antisymmetric correction of those, see finish_model()). The Python prototype
   (workloads/mtp-les_HfO/mts_proto/mts_levels.py, HarmonicCartesian) symmetrizes the diagonal
   instead, which leaves the sum rule slightly violated. With the exact sum rule the force
   depends only on displacement differences, which is how harmonic_eval() computes it, so a
   uniform drift of the whole system does not change it.
------------------------------------------------------------------------- */

void FixBAOABHRespa::setup_model()
{
  if (atom->natoms > MAXSMALLINT || atom->map_tag_max != atom->natoms)
    error->all(FLERR, "Fix baoab/hrespa requires consecutive atom IDs 1..N");
  if (!force->pair) error->all(FLERR, "Fix baoab/hrespa requires a pair style");
  if (cut <= 0.0) cut = force->pair->cutforce;
  double cutghost = comm->get_comm_cutoff();
  if (cut > cutghost)
    error->all(FLERR, "Fix baoab/hrespa cut {} exceeds the ghost-atom cutoff {}; increase it "
               "with comm_modify cutoff", cut, cutghost);

  int nlocal = atom->nlocal;
  tagint *tag = atom->tag;
  if (ready && atom->natoms != natoms_ref)
    error->all(FLERR, "Fix baoab/hrespa: the number of atoms changed since the harmonic "
               "model was built");

  // masses by atom ID (the model is replicated, so are they)
  bigint N = atom->natoms;
  {
    std::vector<double> m(N + 1, 0.0);
    for (int i = 0; i < nlocal; i++)
      m[tag[i]] = atom->rmass ? atom->rmass[i] : atom->mass[atom->type[i]];
    mass_id.assign(N + 1, 0.0);
    MPI_Allreduce(m.data(), mass_id.data(), N + 1, MPI_DOUBLE, MPI_SUM, world);
  }

  if (!ready) {
    natoms_ref = N;
    double t0 = platform::walltime();
    std::vector<tagint> rows, cols;
    std::vector<double> vals;

    // the reference is the current configuration, unless read from a file
    if (!file_in) {
      std::vector<double> xl(3 * (N + 1), 0.0), fl(3 * (N + 1), 0.0);
      for (int i = 0; i < nlocal; i++)
        for (int a = 0; a < 3; a++) {
          xl[3 * tag[i] + a] = atom->x[i][a];
          fl[3 * tag[i] + a] = atom->f[i][a];
        }
      xref.assign(3 * (N + 1), 0.0);
      fref.assign(3 * (N + 1), 0.0);
      MPI_Allreduce(xl.data(), xref.data(), 3 * (N + 1), MPI_DOUBLE, MPI_SUM, world);
      MPI_Allreduce(fl.data(), fref.data(), 3 * (N + 1), MPI_DOUBLE, MPI_SUM, world);
    }

    // the teacher's harmonic model (not needed by inner_force student)
    if (inner_kind != STUDENT) {
      if (file_in) read_model(file_in, rows, cols, vals);
      else build_model_fd(nullptr, fref, rows, cols, vals);
      finish_model(rows, cols, vals, hm);
      if (file_out) write_model(file_out);
      wmax = fastest_frequency(hm);
      if (moll) moll_setup(hm);    // harmonic, or the graft's curvature (the teacher's K)
    }

    // the student's harmonic model at the same reference: the substep size for inner_force
    // student, the subtracted part of the graft
    if (inner_kind != HARMONIC) {
      build_model_fd(student, fsref, rows, cols, vals);
      finish_model(rows, cols, vals, hs);
      if (middle > 0) {
        if (comm->me == 0)
          utils::logmesg(lmp, "  baoab/hrespa: graft in three levels, student fastest frequency "
                         "{:.4g} rad/time unit\n", fastest_frequency(hs));
      } else if (inner_kind == STUDENT) {
        wmax = fastest_frequency(hs);
        if (moll) moll_setup(hs);
        hm = HModel();
      } else {
        // graft = F_h + F_s - F_hs: one harmonic model with K - K_s, f_ref - f_s,ref
        double ws = fastest_frequency(hs);
        std::map<std::pair<tagint, tagint>, std::array<double, 9>> D;
        for (bigint i = 1; i <= N; i++) {
          for (bigint k = hm.rowptr[i]; k < hm.rowptr[i + 1]; k++) {
            auto &d = D[std::make_pair((tagint) i, hm.col[k])];
            for (int q = 0; q < 9; q++) d[q] += hm.K[9 * k + q];
          }
          for (bigint k = hs.rowptr[i]; k < hs.rowptr[i + 1]; k++) {
            auto &d = D[std::make_pair((tagint) i, hs.col[k])];
            for (int q = 0; q < 9; q++) d[q] -= hs.K[9 * k + q];
          }
        }
        hm.rowptr.assign(N + 2, 0);
        hm.col.clear();
        hm.K.clear();
        for (auto &kv : D) {
          hm.rowptr[kv.first.first + 1]++;
          hm.col.push_back(kv.first.second);
          hm.K.insert(hm.K.end(), kv.second.begin(), kv.second.end());
        }
        for (bigint i = 1; i <= N + 1; i++) hm.rowptr[i] += hm.rowptr[i - 1];
        double kmax = 0.0;
        for (auto kq : hm.K) kmax = MAX(kmax, fabs(kq));
        for (bigint t = 1; t <= N; t++)
          for (int a = 0; a < 3; a++) fref[3 * t + a] -= fsref[3 * t + a];
        double fmax = 0.0;
        for (bigint t = 1; t <= N; t++)
          for (int a = 0; a < 3; a++) fmax = MAX(fmax, fabs(fref[3 * t + a]));
        if (comm->me == 0)
          utils::logmesg(lmp, "  baoab/hrespa: graft inner force; student fastest frequency {:.4g} "
                         "rad/time unit; teacher - student at the reference: max |K| element "
                         "{:.4g}, max |f| {:.4g}\n", ws, kmax, fmax);
        hs = HModel();
        fsref.clear();
      }
    }
    ready = true;

    if (comm->me == 0)
      utils::logmesg(lmp, "  baoab/hrespa: inner force {}, model of {} atoms, {} 3x3 blocks ({:.1f} "
                     "per atom, cut {}), fastest frequency {:.4g} rad/time unit, built in {:.1f} s\n",
                     inner_kind == HARMONIC ? "harmonic" : (inner_kind == STUDENT ? "student" : "graft"),
                     N, hm.K.size() / 9, (double) hm.K.size() / 9.0 / N, cut, wmax,
                     platform::walltime() - t0);
  }

  if (restored) {
    // wmax and the mollify filter come from the restart file too (with graft both are the teacher's,
    // whose K is no longer kept separately)
    restored = false;
    if (comm->me == 0)
      utils::logmesg(lmp, "  baoab/hrespa: inner force {}, model of {} atoms from the restart file{}, "
                     "{} 3x3 blocks, cut {}, fastest frequency {:.4g} rad/time unit\n",
                     inner_kind == HARMONIC ? "harmonic" : (inner_kind == STUDENT ? "student" : "graft"),
                     natoms_ref, (file_in || file_out) ? " (the read/write model files are not used)" : "",
                     (inner_kind == STUDENT ? hs.K.size() : hm.K.size()) / 9, cut, wmax);
  }

  // inner substeps: omega_max * h <= 0.1 (velocity Verlet's frequency error ~(omega h)^2/24 ~ 4e-4)
  // (per middle step with middle > 0)
  double dsub = (middle > 0) ? update->dt / middle : update->dt;
  nin = inner_user;
  if (nin == 0) {
    nin = (int) ceil(wmax * dsub / 0.1);
    nin = MAX(2, nin + (nin % 2));
  }
  if (comm->me == 0) {
    if (middle > 0)
      utils::logmesg(lmp, "  baoab/hrespa: {} middle steps per timestep, {} inner substeps per "
                     "middle step (omega_max * middle step = {:.3f})\n", middle, nin, wmax * dsub);
    else
      utils::logmesg(lmp, "  baoab/hrespa: {} inner substeps per timestep (omega_max * dt = {:.3f})\n",
                     nin, wmax * update->dt);
  }
}

// K of the teacher (p = nullptr: whole-system recomputes of every force contribution) or of the
// pair style p, at the reference x_ref, by central differences (6 evaluations per group of atoms
// displaced together, see below; step eps if given, else 0.001 Angstrom as in the Python prototype). For p, its force at x_ref is returned in fr
// (by atom ID); for the teacher fr must already hold it. The configuration is moved to x_ref for
// the build (by minimum image, so at most a thermal displacement) and restored afterwards.
void FixBAOABHRespa::build_model_fd(Pair *p, std::vector<double> &fr, std::vector<tagint> &rows,
                                    std::vector<tagint> &cols, std::vector<double> &vals)
{
  double **x = atom->x;
  double **f = atom->f;
  tagint *tag = atom->tag;
  int nlocal = atom->nlocal;
  int ntotal = nlocal + atom->nghost;
  bigint N = natoms_ref;
  const char *who = p ? "student" : "teacher";

  // the probes overwrite forces, charges and the accumulated energies/virials: save them
  std::vector<double> fsave(3 * ntotal);
  if (ntotal) memcpy(fsave.data(), &f[0][0], 3 * ntotal * sizeof(double));
  std::vector<double> qsave;
  save_charges(qsave);
  double esave[NACCUM];
  save_accumulators(esave);

  // move to the reference
  std::vector<double> xsave(3 * nlocal);
  double dmax = 0.0;
  for (int i = 0; i < nlocal; i++) {
    double d[3];
    for (int a = 0; a < 3; a++) {
      xsave[3 * i + a] = x[i][a];
      d[a] = xref[3 * tag[i] + a] - x[i][a];
    }
    domain->minimum_image(FLERR, d);
    for (int a = 0; a < 3; a++) x[i][a] += d[a];
    dmax = MAX(dmax, sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]));
  }
  double dmax_all;
  MPI_Allreduce(&dmax, &dmax_all, 1, MPI_DOUBLE, MPI_MAX, world);
  if (dmax_all > 0.5 * neighbor->skin)
    error->all(FLERR, "Fix baoab/hrespa: the reference configuration is {} away from the current "
               "one, more than half the neighbor skin ({}): start the run closer to it",
               dmax_all, neighbor->skin);
  bool moved = dmax_all > 0.0;
  if (moved) host_forward_comm();

  // force of the model being built on the owned atoms at the current positions
  std::vector<double> fo;
  auto evaluate = [&](std::vector<double> &out) {
    if (p) {
      aux_pair_force(p, out);
      n_student_calls++;
    } else {
      recompute_forces_local();
      out.resize(3 * nlocal);
      if (nlocal) memcpy(out.data(), &f[0][0], 3 * nlocal * sizeof(double));
    }
  };
  if (p) {
    evaluate(fo);
    std::vector<double> fl(3 * (N + 1), 0.0);
    for (int i = 0; i < nlocal; i++)
      for (int a = 0; a < 3; a++) fl[3 * tag[i] + a] = fo[3 * i + a];
    fr.assign(3 * (N + 1), 0.0);
    MPI_Allreduce(fl.data(), fr.data(), 3 * (N + 1), MPI_DOUBLE, MPI_SUM, world);
  }

  double e = (eps > 0.0) ? eps : 1.0e-3 * force->angstrom;
  double cut2 = cut * cut;
  auto dist2 = [&](tagint i, tagint j) {
    double d[3];
    for (int a = 0; a < 3; a++) d[a] = xref[3 * i + a] - xref[3 * j + a];
    domain->minimum_image(FLERR, d);
    return d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
  };

  // Atoms are displaced together in groups whose members are farther apart than cut plus the
  // range R of the force response, so every block within cut of a displaced atom comes from that
  // atom alone (up to the response beyond R): 6 evaluations per group instead of per atom, O(N) work
  // in cells larger than the group spacing. The largest possible range is twice the cutoff of the
  // student pair style (a pair or many-body term couples atoms within its cutoff of one atom), or
  // for the teacher twice the ghost cutoff (bounds any force computed from ghost atoms, message
  // passing models included). R is measured: one atom of each type is displaced alone first, and R
  // is where its response falls below 1% of the largest block the model drops (beyond cut). A model
  // that drops nothing (cut covers the whole range) keeps the full range and is exact. The atoms
  // displaced alone then check the grouped columns; on a mismatch the model is rebuilt with the full
  // range, and failing that one atom at a time.
  const double range_full = 2.0 * (p ? p->cutforce : comm->get_comm_cutoff());

  // periodic bins of the reference positions in fractional coordinates (any box shape), at least
  // s/reach wide across, so atoms closer than s are at most reach bins apart along each axis
  struct Bins {
    int nb[3], reach;
    std::vector<int> bin;
    std::vector<std::vector<tagint>> list;
  };
  auto make_bins = [&](double s, int reach, Bins &B) {
    const double *hi = domain->h_inv;
    double len[3] = {sqrt(hi[0] * hi[0] + hi[5] * hi[5] + hi[4] * hi[4]),
                     sqrt(hi[1] * hi[1] + hi[3] * hi[3]), hi[2]};
    B.reach = reach;
    for (int d = 0; d < 3; d++)
      B.nb[d] = domain->periodicity[d] ? MAX(1, (int) floor(reach / (s * len[d]))) : 1;
    B.bin.assign(N + 1, 0);
    B.list.assign((size_t) B.nb[0] * B.nb[1] * B.nb[2], std::vector<tagint>());
    for (bigint t = 1; t <= N; t++) {
      double d0 = xref[3 * t] - domain->boxlo[0], d1 = xref[3 * t + 1] - domain->boxlo[1],
             d2 = xref[3 * t + 2] - domain->boxlo[2];
      double lam[3] = {hi[0] * d0 + hi[5] * d1 + hi[4] * d2, hi[1] * d1 + hi[3] * d2, hi[2] * d2};
      int c[3];
      for (int d = 0; d < 3; d++)
        c[d] = MIN(MAX((int) floor((lam[d] - floor(lam[d])) * B.nb[d]), 0), B.nb[d] - 1);
      int k = (c[2] * B.nb[1] + c[1]) * B.nb[0] + c[0];
      B.bin[t] = k;
      B.list[k].push_back((tagint) t);
    }
  };
  auto near_bins = [](const Bins &B, int k, std::vector<int> &out) {
    int c[3] = {k % B.nb[0], (k / B.nb[0]) % B.nb[1], k / (B.nb[0] * B.nb[1])};
    std::vector<int> ax[3];
    for (int d = 0; d < 3; d++) {
      if (2 * B.reach + 1 >= B.nb[d])
        for (int q = 0; q < B.nb[d]; q++) ax[d].push_back(q);
      else
        for (int o = -B.reach; o <= B.reach; o++)
          ax[d].push_back(((c[d] + o) % B.nb[d] + B.nb[d]) % B.nb[d]);
    }
    out.clear();
    for (int z : ax[2])
      for (int y : ax[1])
        for (int x : ax[0]) out.push_back((z * B.nb[1] + y) * B.nb[0] + x);
  };

  // atoms within cut of each owned atom
  std::vector<std::vector<tagint>> nearj;
  auto find_near = [&]() {
    nearj.assign(nlocal, std::vector<tagint>());
    Bins B;
    make_bins(cut, 1, B);
    std::vector<int> nbins;
    for (int j = 0; j < nlocal; j++) {
      near_bins(B, B.bin[tag[j]], nbins);
      for (int k : nbins)
        for (tagint t : B.list[k])
          if (dist2(tag[j], t) <= cut2) nearj[j].push_back(t);
    }
  };
  find_near();

  // displace each group along x, y, z by +-e; entries (row ID, column ID, b, -dF_row/dx_col,b).
  // With prof (groups of one atom): the largest block element of every owned atom, by distance
  // (bins of DR, [0] = beyond cut), for any distance
  const double DR = 0.25 * force->angstrom;
  const int NPROF = (int) ceil(range_full / DR) + 2;
  std::vector<double> fplus, fminus, loc;
  double t0 = platform::walltime();
  auto sweep = [&](const std::vector<std::vector<tagint>> &G, std::vector<double> &out, bool log,
                   std::vector<double> *prof) {
    std::vector<int> gid(N + 1, -1);
    for (size_t g = 0; g < G.size(); g++)
      for (tagint t : G[g]) gid[t] = (int) g;
    std::vector<std::vector<std::pair<int, tagint>>> pairs(G.size());
    for (int j = 0; j < nlocal; j++)
      for (tagint t : nearj[j])
        if (gid[t] >= 0) pairs[gid[t]].emplace_back(j, t);
    for (size_t g = 0; g < G.size(); g++) {
      for (int b = 0; b < 3; b++) {
        std::vector<std::pair<int, double>> own;
        for (tagint t : G[g]) {
          int it = atom->map(t);
          if ((it >= 0) && (it < nlocal)) own.emplace_back(it, x[it][b]);
        }
        for (int s = 0; s < 2; s++) {
          for (auto &o : own) x[o.first][b] = o.second + (s == 0 ? e : -e);
          host_forward_comm();
          evaluate(s == 0 ? fplus : fminus);
        }
        for (auto &o : own) x[o.first][b] = o.second;
        for (auto &pr : pairs[g]) {
          int j = pr.first;
          out.push_back((double) tag[j]);
          out.push_back((double) pr.second);
          out.push_back((double) b);
          for (int a = 0; a < 3; a++)
            out.push_back(-(fplus[3 * j + a] - fminus[3 * j + a]) / (2.0 * e));
        }
        if (prof) {
          tagint t = G[g][0];
          for (int j = 0; j < nlocal; j++) {
            if (tag[j] == t) continue;
            double r2 = dist2(tag[j], t), k = 0.0;
            for (int a = 0; a < 3; a++)
              k = MAX(k, fabs(fplus[3 * j + a] - fminus[3 * j + a]) / (2.0 * e));
            double r = sqrt(r2);
            int q = MIN(1 + (int) (r / DR), NPROF - 1);
            (*prof)[q] = MAX((*prof)[q], k);
            if (r2 > cut2) (*prof)[0] = MAX((*prof)[0], k);
          }
        }
      }
      if (log && (comm->me == 0) && (((g + 1) % MAX(1, G.size() / 10)) == 0))
        utils::logmesg(lmp, "  baoab/hrespa: {}/{} groups, {:.1f} s\n", g + 1, G.size(),
                       platform::walltime() - t0);
    }
  };

  // one atom of each type, displaced alone: exact columns and the response by distance
  std::vector<std::vector<tagint>> chk;
  {
    std::vector<int> tl(N + 1, 0), ty(N + 1, 0);
    for (int i = 0; i < nlocal; i++) tl[tag[i]] = atom->type[i];
    MPI_Allreduce(tl.data(), ty.data(), N + 1, MPI_INT, MPI_MAX, world);
    std::vector<int> seen(atom->ntypes + 1, 0);
    for (bigint t = 1; t <= N; t++)
      if (!seen[ty[t]]) {
        seen[ty[t]] = 1;
        chk.push_back({(tagint) t});
      }
  }
  std::vector<double> ref, profl(NPROF, 0.0), prof(NPROF);
  sweep(chk, ref, false, &profl);
  MPI_Allreduce(profl.data(), prof.data(), NPROF, MPI_DOUBLE, MPI_MAX, world);

  // Partitions (-partition) that all hold this same system share the build: each sweeps every
  // nw-th group and the columns are combined over all of them. The same system: positions within
  // 1e-6 Angstrom and the same measured response (within 1e-6 of its largest value; GPUs need not
  // agree to the last bit). They then all take the first partition's reference positions, forces
  // and response, so that every one makes the same groups. Partitions with different systems
  // (replica methods, other force fields) build alone.
  int nw = 1, iw = 0;
  if (universe->nworlds > 1) {
    int root = universe->root_proc[0];
    std::vector<double> x0(xref), p0(prof);
    double n0 = (double) N, sz[2] = {(double) x0.size(), (double) NPROF};
    MPI_Bcast(&n0, 1, MPI_DOUBLE, root, universe->uworld);
    MPI_Bcast(sz, 2, MPI_DOUBLE, root, universe->uworld);
    int same = ((n0 == (double) N) && (sz[0] == (double) x0.size()) && (sz[1] == (double) NPROF)) ? 1 : 0;
    int same_all;
    MPI_Allreduce(&same, &same_all, 1, MPI_INT, MPI_MIN, universe->uworld);
    if (same_all) {
      MPI_Bcast(x0.data(), (int) x0.size(), MPI_DOUBLE, root, universe->uworld);
      MPI_Bcast(p0.data(), NPROF, MPI_DOUBLE, root, universe->uworld);
      double dx = 0.0, dp = 0.0, pm = 0.0;
      for (size_t k = 0; k < x0.size(); k++) dx = MAX(dx, fabs(x0[k] - xref[k]));
      for (int q = 0; q < NPROF; q++) {
        dp = MAX(dp, fabs(p0[q] - prof[q]));
        pm = MAX(pm, fabs(p0[q]));
      }
      same = ((dx <= 1.0e-6 * force->angstrom) && (dp <= 1.0e-6 * pm)) ? 1 : 0;
      MPI_Allreduce(&same, &same_all, 1, MPI_INT, MPI_MIN, universe->uworld);
      if (same_all) {
        nw = universe->nworlds;
        iw = universe->iworld;
        xref.swap(x0);
        prof.swap(p0);
        std::vector<double> f0(fr);
        MPI_Bcast(f0.data(), (int) f0.size(), MPI_DOUBLE, root, universe->uworld);
        fr.swap(f0);
        find_near();
      }
    }
  }
  build_worlds = nw;

  double kmax = 0.0, kdrop = prof[0], rseen = 0.0;
  for (int q = 1; q < NPROF; q++) {
    kmax = MAX(kmax, prof[q]);
    if (prof[q] > 0.0) rseen = q * DR;
  }
  // R: the end of the last distance bin whose response exceeds 1% of the largest dropped block; the
  // full range if nothing is dropped or the response still exceeds that at the largest distance
  // the cell shows
  double range = range_full;
  if (kdrop > 1.0e-12 * kmax) {
    int qlast = 0;
    for (int q = 1; q < NPROF; q++)
      if (prof[q] > 0.01 * kdrop) qlast = q;
    double rr = qlast * DR;
    if (rr < rseen - DR) range = MIN(range_full, rr);
  }

  // greedy grouping in ID order (the same on every processor: xref is replicated)
  auto make_groups = [&](double sep, std::vector<std::vector<tagint>> &groups) {
    groups.clear();
    Bins B;
    make_bins(sep, 2, B);
    std::vector<int> color(N + 1, -1), nbins;
    std::vector<bigint> stamp;
    for (bigint t = 1; t <= N; t++) {
      near_bins(B, B.bin[t], nbins);
      for (int k : nbins)
        for (tagint u : B.list[k]) {
          if (u >= t) break;    // lists are in ID order: only atoms already grouped
          if (dist2((tagint) t, u) < sep * sep) stamp[color[u]] = t;
        }
      int c = 0;
      while (c < (int) groups.size() && stamp[c] == t) c++;
      if (c == (int) groups.size()) {
        groups.emplace_back();
        stamp.push_back(0);
      }
      color[t] = c;
      groups[c].push_back((tagint) t);
    }
  };

  // largest difference of the grouped columns from the exact ones of the atoms displaced alone,
  // and the largest block element of those
  auto compare = [&](const std::vector<double> &grouped, double *dg) {
    std::map<std::array<tagint, 3>, size_t> at;
    for (size_t k = 0; k < grouped.size(); k += 6)
      for (auto &c : chk)
        if ((tagint) grouped[k + 1] == c[0])
          at[{(tagint) grouped[k], (tagint) grouped[k + 1], (tagint) grouped[k + 2]}] = k;
    double dl[2] = {0.0, 0.0};
    for (size_t k = 0; k < ref.size(); k += 6) {
      auto it = at.find({(tagint) ref[k], (tagint) ref[k + 1], (tagint) ref[k + 2]});
      for (int a = 0; a < 3; a++) {
        dl[1] = MAX(dl[1], fabs(ref[k + 3 + a]));
        double v = (it == at.end()) ? 0.0 : grouped[it->second + 3 + a];
        dl[0] = MAX(dl[0], fabs(ref[k + 3 + a] - v));
      }
    }
    MPI_Allreduce(dl, dg, 2, MPI_DOUBLE, MPI_MAX, world);
  };

  auto sweep_groups = [&](const std::vector<std::vector<tagint>> &G, std::vector<double> &out) {
    if (nw == 1) {
      sweep(G, out, true, nullptr);
      return;
    }
    std::vector<std::vector<tagint>> sub;
    for (size_t g = iw; g < G.size(); g += nw) sub.push_back(G[g]);
    std::vector<double> part;
    sweep(sub, part, true, nullptr);
    int n = (int) part.size(), np = universe->nprocs;
    std::vector<int> cnt(np), dsp(np, 0);
    MPI_Allgather(&n, 1, MPI_INT, cnt.data(), 1, MPI_INT, universe->uworld);
    for (int q = 1; q < np; q++) dsp[q] = dsp[q - 1] + cnt[q - 1];
    out.resize((size_t) dsp[np - 1] + cnt[np - 1]);
    MPI_Allgatherv(part.data(), n, MPI_DOUBLE, out.data(), cnt.data(), dsp.data(), MPI_DOUBLE,
                   universe->uworld);
  };

  std::vector<std::vector<tagint>> groups;
  double sep = cut + range;
  make_groups(sep, groups);
  if (comm->me == 0) {
    if (range < range_full)
      utils::logmesg(lmp, "  baoab/hrespa: {} force response below 1% of the largest block beyond "
                     "cut ({:.3g}) at {:.2f} (full range {:.2f}): groups {:.2f} apart\n", who, kdrop,
                     range, range_full, sep);
    utils::logmesg(lmp, "  baoab/hrespa: building the {} harmonic model by finite differences ({} "
                   "force evaluations: {} atoms in {} groups displaced together, step {})\n",
                   who, 6 * groups.size(), N, groups.size(), e);
    if (nw > 1)
      utils::logmesg(lmp, "  baoab/hrespa: the groups are shared by {} partitions holding the same "
                     "system (this is partition {})\n", nw, iw + 1);
  }
  sweep_groups(groups, loc);

  if ((bigint) groups.size() < N) {
    double dg[2];
    compare(loc, dg);
    // a measured range is accepted if it disturbs the blocks by less than 10% of the largest one
    // dropped; the full range must be exact
    double tol = (range < range_full) ? 0.1 * kdrop : 1.0e-6 * dg[1];
    if (comm->me == 0)
      utils::logmesg(lmp, "  baoab/hrespa: check of {} atoms displaced alone: largest difference "
                     "{:.3g} of largest block element {:.3g}\n", chk.size(), dg[0], dg[1]);
    if ((dg[0] > tol) && (range < range_full)) {
      if (comm->me == 0)
        error->warning(FLERR, "Fix baoab/hrespa: atoms displaced together disturb each other's "
                       "columns of the {} model by more than 10% of the largest block beyond cut: "
                       "rebuilding it with the full force range {}", who, range_full);
      sep = cut + range_full;
      make_groups(sep, groups);
      loc.clear();
      sweep_groups(groups, loc);
      if ((bigint) groups.size() < N) {
        compare(loc, dg);
        tol = 1.0e-6 * dg[1];
      } else {
        dg[0] = 0.0;
      }
    }
    if (dg[0] > tol) {
      if (comm->me == 0)
        error->warning(FLERR, "Fix baoab/hrespa: atoms displaced together disturb each other's "
                       "columns of the {} model (force range beyond {}): rebuilding it one atom at "
                       "a time", who, sep - cut);
      std::vector<std::vector<tagint>> single;
      for (bigint t = 1; t <= N; t++) single.push_back({(tagint) t});
      loc.clear();
      sweep_groups(single, loc);
    }
  }
  if (moved)
    for (int i = 0; i < nlocal; i++)
      for (int a = 0; a < 3; a++) x[i][a] = xsave[3 * i + a];
  host_forward_comm();
  if (ntotal) memcpy(&f[0][0], fsave.data(), 3 * ntotal * sizeof(double));
  restore_charges(qsave);
  restore_accumulators(esave);

  // gather every rank's columns (shared builds have them all already)
  std::vector<double> all;
  if (nw > 1) {
    all.swap(loc);
  } else {
    int n = (int) loc.size(), np = comm->nprocs;
    std::vector<int> cnt(np), dsp(np, 0);
    MPI_Allgather(&n, 1, MPI_INT, cnt.data(), 1, MPI_INT, world);
    for (int q = 1; q < np; q++) dsp[q] = dsp[q - 1] + cnt[q - 1];
    all.resize((size_t) dsp[np - 1] + cnt[np - 1]);
    MPI_Allgatherv(loc.data(), n, MPI_DOUBLE, all.data(), cnt.data(), dsp.data(), MPI_DOUBLE, world);
  }

  std::map<std::pair<tagint, tagint>, std::array<double, 9>> B;
  for (size_t k = 0; k < all.size(); k += 6) {
    auto key = std::make_pair((tagint) all[k], (tagint) all[k + 1]);
    int b = (int) all[k + 2];
    auto it = B.find(key);
    if (it == B.end()) it = B.emplace(key, std::array<double, 9>{}).first;
    for (int a = 0; a < 3; a++) it->second[3 * a + b] = all[k + 3 + a];
  }
  rows.clear();
  cols.clear();
  vals.clear();
  for (auto &kv : B) {
    rows.push_back(kv.first.first);
    cols.push_back(kv.first.second);
    vals.insert(vals.end(), kv.second.begin(), kv.second.end());
  }
}

// symmetrize, cut, restore the acoustic sum rule, store as CSR rows by atom ID
void FixBAOABHRespa::finish_model(std::vector<tagint> &rows, std::vector<tagint> &cols,
                                  std::vector<double> &vals, HModel &m)
{
  bigint N = natoms_ref;
  double cut2 = cut * cut;
  std::map<std::pair<tagint, tagint>, std::array<double, 9>> B;
  for (size_t k = 0; k < rows.size(); k++) {
    tagint i = rows[k], j = cols[k];
    if (i == j) continue;    // diagonal blocks come from the sum rule
    double d[3];
    for (int a = 0; a < 3; a++) d[a] = xref[3 * i + a] - xref[3 * j + a];
    domain->minimum_image(FLERR, d);
    if (d[0] * d[0] + d[1] * d[1] + d[2] * d[2] > cut2) continue;
    std::array<double, 9> blk;
    for (int q = 0; q < 9; q++) blk[q] = vals[9 * k + q];
    B[std::make_pair(i, j)] = blk;
  }
  // K_ij = (K_ij + K_ji^T) / 2 (a block missing on one side counts as zero)
  std::map<std::pair<tagint, tagint>, std::array<double, 9>> S;
  for (auto &kv : B) {
    tagint i = kv.first.first, j = kv.first.second;
    if (S.count(kv.first)) continue;
    std::array<double, 9> kij = kv.second, kji{};
    auto it = B.find(std::make_pair(j, i));
    if (it != B.end()) kji = it->second;
    std::array<double, 9> s, st;
    for (int a = 0; a < 3; a++)
      for (int b = 0; b < 3; b++) {
        s[3 * a + b] = 0.5 * (kij[3 * a + b] + kji[3 * b + a]);
        st[3 * b + a] = s[3 * a + b];
      }
    S[kv.first] = s;
    S[std::make_pair(j, i)] = st;
  }
  // After the cut, the sum of the off-diagonal blocks of a row is not a symmetric 3x3 matrix, so
  // no symmetric diagonal block can satisfy the sum rule exactly. Add to each K_ij the
  // antisymmetric block a_ij = phi_i - phi_j (a_ji = a_ij^T, so K stays symmetric), with phi
  // chosen to cancel the antisymmetric part A_i of every row sum: L phi = -A, L the Laplacian of
  // the coupling graph, by conjugate gradients (three components: the 01, 02 and 12 elements).
  {
    std::vector<double> A(3 * (N + 1), 0.0), phi(3 * (N + 1), 0.0);
    for (auto &kv : S) {
      const std::array<double, 9> &s = kv.second;
      double *a = &A[3 * kv.first.first];
      a[0] += 0.5 * (s[1] - s[3]);
      a[1] += 0.5 * (s[2] - s[6]);
      a[2] += 0.5 * (s[5] - s[7]);
    }
    // Stop at 1e-12 of the largest block element per component (absolute): a model that already
    // obeys the sum rule (one read from a file this fix wrote) leaves only roundoff in A, which a
    // relative tolerance would chase until the iteration diverges
    double kscale = 0.0;
    for (auto &kv : S)
      for (int q = 0; q < 9; q++) kscale = MAX(kscale, fabs(kv.second[q]));
    double tol2 = 1.0e-24 * kscale * kscale * (double) A.size();
    std::vector<double> r(A.size()), p(A.size()), q(A.size());
    double rr = 0.0;
    for (size_t n = 0; n < A.size(); n++) {
      r[n] = p[n] = -A[n];
      rr += r[n] * r[n];
    }
    for (int it = 0; it < 5000 && rr > tol2; it++) {
      std::fill(q.begin(), q.end(), 0.0);
      for (auto &kv : S) {
        tagint i = kv.first.first, j = kv.first.second;
        for (int c = 0; c < 3; c++) q[3 * i + c] += p[3 * i + c] - p[3 * j + c];
      }
      double pq = 0.0;
      for (size_t n = 0; n < A.size(); n++) pq += p[n] * q[n];
      if (pq <= 0.0) break;
      double alpha = rr / pq, rrn = 0.0;
      for (size_t n = 0; n < A.size(); n++) {
        phi[n] += alpha * p[n];
        r[n] -= alpha * q[n];
        rrn += r[n] * r[n];
      }
      for (size_t n = 0; n < A.size(); n++) p[n] = r[n] + (rrn / rr) * p[n];
      rr = rrn;
    }
    for (auto &kv : S) {
      tagint i = kv.first.first, j = kv.first.second;
      std::array<double, 9> &s = kv.second;
      double t0 = phi[3 * i] - phi[3 * j], t1 = phi[3 * i + 1] - phi[3 * j + 1],
             t2 = phi[3 * i + 2] - phi[3 * j + 2];
      s[1] += t0;
      s[3] -= t0;
      s[2] += t1;
      s[6] -= t1;
      s[5] += t2;
      s[7] -= t2;
    }
  }
  // diagonal: -(sum_j K_ij), symmetric up to roundoff after the correction above
  std::vector<std::array<double, 9>> D(N + 1, std::array<double, 9>{});
  for (auto &kv : S)
    for (int q = 0; q < 9; q++) D[kv.first.first][q] -= kv.second[q];
  for (bigint i = 1; i <= N; i++) {
    std::array<double, 9> d = D[i];
    for (int a = 0; a < 3; a++)
      for (int b = 0; b < 3; b++) D[i][3 * a + b] = 0.5 * (d[3 * a + b] + d[3 * b + a]);
    S[std::make_pair((tagint) i, (tagint) i)] = D[i];
  }
  m.rowptr.assign(N + 2, 0);
  m.col.clear();
  m.K.clear();
  for (auto &kv : S) {    // ordered by (row, column)
    m.rowptr[kv.first.first + 1]++;
    m.col.push_back(kv.first.second);
    m.K.insert(m.K.end(), kv.second.begin(), kv.second.end());
  }
  for (bigint i = 1; i <= N + 1; i++) m.rowptr[i] += m.rowptr[i - 1];
}

// fastest frequency of a harmonic model (power iteration on M^-1/2 K M^-1/2, identical on every
// rank)
double FixBAOABHRespa::fastest_frequency(const HModel &m) const
{
  bigint N = natoms_ref;
  std::vector<double> z(3 * (N + 1), 0.0), y(3 * (N + 1), 0.0);
  for (bigint t = 1; t <= N; t++)
    for (int a = 0; a < 3; a++) z[3 * t + a] = ((t * 7 + a * 3) % 11) - 5.0 + 0.1 * a;
  double lam = 0.0;
  for (int it = 0; it < 300; it++) {
    double nz = 0.0;
    for (auto zi : z) nz += zi * zi;
    nz = sqrt(nz);
    for (auto &zi : z) zi /= nz;
    for (bigint i = 1; i <= N; i++) {
      double yi[3] = {0.0, 0.0, 0.0};
      for (bigint k = m.rowptr[i]; k < m.rowptr[i + 1]; k++) {
        tagint t = m.col[k];
        const double *Kb = &m.K[9 * k];
        double st = 1.0 / sqrt(mass_id[t]);
        for (int a = 0; a < 3; a++)
          for (int b = 0; b < 3; b++) yi[a] += Kb[3 * a + b] * st * z[3 * t + b];
      }
      for (int a = 0; a < 3; a++) y[3 * i + a] = yi[a] / sqrt(mass_id[i]);
    }
    lam = 0.0;
    for (size_t k = 0; k < z.size(); k++) lam += z[k] * y[k];
    z.swap(y);
  }
  return sqrt(fabs(lam) * force->ftm2v);
}

// file format (text): comment lines start with '#'; then "N nblocks"; N lines
// "ID x y z fx fy fz" (the reference); nblocks lines "I J K_xx K_xy ... K_zz" (row atom I,
// column atom J, row-major). Blocks are re-cut, symmetrized and sum-ruled on reading.
void FixBAOABHRespa::write_model(const char *file) const
{
  // a build shared by partitions: the first one writes
  if ((comm->me != 0) || ((build_worlds > 1) && (universe->iworld != 0))) return;
  SafeFilePtr fp = fopen(file, "w");
  if (!fp) error->one(FLERR, "Fix baoab/hrespa write: cannot open file {}: {}", file,
                      utils::getsyserror());
  bigint N = natoms_ref;
  utils::print(fp, "# fix baoab/hrespa harmonic model: F(x) = f_ref - K (x - x_ref)\n");
  utils::print(fp, "{} {}\n", N, hm.K.size() / 9);
  for (bigint t = 1; t <= N; t++)
    utils::print(fp, "{} {:.17g} {:.17g} {:.17g} {:.17g} {:.17g} {:.17g}\n", t, xref[3 * t],
               xref[3 * t + 1], xref[3 * t + 2], fref[3 * t], fref[3 * t + 1],
               fref[3 * t + 2]);
  for (bigint i = 1; i <= N; i++)
    for (bigint k = hm.rowptr[i]; k < hm.rowptr[i + 1]; k++) {
      utils::print(fp, "{} {}", i, hm.col[k]);
      for (int q = 0; q < 9; q++) utils::print(fp, " {:.17g}", hm.K[9 * k + q]);
      utils::print(fp, "\n");
    }
  fp = nullptr;
  utils::logmesg(lmp, "  baoab/hrespa: harmonic model written to {}\n", file);
}

void FixBAOABHRespa::read_model(const char *file, std::vector<tagint> &rows,
                                std::vector<tagint> &cols, std::vector<double> &vals)
{
  bigint N = natoms_ref;
  std::vector<double> xf(6 * (N + 1), 0.0);
  rows.clear();
  cols.clear();
  vals.clear();
  bigint nb = 0;
  if (comm->me == 0) {
    try {
      TextFileReader reader(file, "hrespa harmonic model");
      auto v = reader.next_values(2);
      bigint nf = v.next_bigint();
      nb = v.next_bigint();
      if (nf != N)
        error->one(FLERR, "Fix baoab/hrespa read: file {} has {} atoms, the system {}", file,
                   nf, N);
      for (bigint t = 0; t < N; t++) {
        auto w = reader.next_values(7);
        tagint id = w.next_tagint();
        if (id < 1 || id > N) error->one(FLERR, "Fix baoab/hrespa read: bad atom ID {}", id);
        for (int q = 0; q < 6; q++) xf[6 * id + q] = w.next_double();
      }
      for (bigint k = 0; k < nb; k++) {
        auto w = reader.next_values(11);
        rows.push_back(w.next_tagint());
        cols.push_back(w.next_tagint());
        for (int q = 0; q < 9; q++) vals.push_back(w.next_double());
      }
    } catch (std::exception &ex) {
      error->one(FLERR, "Fix baoab/hrespa read: error reading {}: {}", file, ex.what());
    }
  }
  MPI_Bcast(xf.data(), 6 * (N + 1), MPI_DOUBLE, 0, world);
  MPI_Bcast(&nb, 1, MPI_LMP_BIGINT, 0, world);
  rows.resize(nb);
  cols.resize(nb);
  vals.resize(9 * nb);
  MPI_Bcast(rows.data(), nb, MPI_LMP_TAGINT, 0, world);
  MPI_Bcast(cols.data(), nb, MPI_LMP_TAGINT, 0, world);
  MPI_Bcast(vals.data(), 9 * nb, MPI_DOUBLE, 0, world);
  xref.assign(3 * (N + 1), 0.0);
  fref.assign(3 * (N + 1), 0.0);
  for (bigint t = 1; t <= N; t++)
    for (int a = 0; a < 3; a++) {
      xref[3 * t + a] = xf[6 * t + a];
      fref[3 * t + a] = xf[6 * t + 3 + a];
    }
  if (comm->me == 0) utils::logmesg(lmp, "  baoab/hrespa: harmonic model read from {}\n", file);
}

// harmonic model m with reference forces fr (by atom ID) at the current positions, on the owned
// atoms (ghosts must be current): out = fr - K (x - x_ref), from displacement differences
void FixBAOABHRespa::harmonic_eval(const HModel &m, const std::vector<double> &fr,
                                   std::vector<double> &out) const
{
  double **x = atom->x;
  tagint *tag = atom->tag;
  int nlocal = atom->nlocal;
  out.resize(3 * nlocal);
  for (int i = 0; i < nlocal; i++) {
    tagint ti = tag[i];
    double fi[3] = {fr[3 * ti], fr[3 * ti + 1], fr[3 * ti + 2]};
    for (bigint k = m.rowptr[ti]; k < m.rowptr[ti + 1]; k++) {
      tagint t = m.col[k];
      int j = atom->map(t);
      if (j < 0)
        error->one(FLERR, "Fix baoab/hrespa: atom {} (coupled to atom {}) is not a local or "
                   "ghost atom: either the run became unstable (atoms moved far from their "
                   "reference positions) or the ghost-atom cutoff is too small (comm_modify "
                   "cutoff)", t, ti);
      // displacement of atom t relative to that of atom ti: the rows of K sum to zero, so
      // sum_j K_ij d_j = sum_j K_ij (d_j - d_i), and the differences stay small when the whole
      // system drifts (e.g. under a Langevin thermostat), where x - x_ref itself would pass
      // half a box length and break the minimum image
      double d[3] = {(x[j][0] - x[i][0]) - (xref[3 * t] - xref[3 * ti]),
                     (x[j][1] - x[i][1]) - (xref[3 * t + 1] - xref[3 * ti + 1]),
                     (x[j][2] - x[i][2]) - (xref[3 * t + 2] - xref[3 * ti + 2])};
      domain->minimum_image(FLERR, d);
      const double *Kb = &m.K[9 * k];
      for (int a = 0; a < 3; a++) fi[a] -= Kb[3 * a] * d[0] + Kb[3 * a + 1] * d[1] + Kb[3 * a + 2] * d[2];
    }
    for (int a = 0; a < 3; a++) out[3 * i + a] = fi[a];
  }
}

// student force on the owned atoms at the current positions (ghosts must be current)
void FixBAOABHRespa::student_force()
{
  // the atoms have not moved since a build that happened after the last save (builds are followed
  // by the force call and final_integrate, and atoms move again only in the next initial_integrate)
  int nlocal = atom->nlocal;
  if ((neighbor->lastcall != nb_build) || (nb_x.size() != 3 * (size_t) nlocal)) {
    nb_save();
  } else {
    double **x = atom->x;
    double a1 = 0.0, a2 = 0.0;    // the two largest squared distances
    for (int i = 0; i < nlocal; i++) {
      double dx = x[i][0] - nb_x[3 * i], dy = x[i][1] - nb_x[3 * i + 1], dz = x[i][2] - nb_x[3 * i + 2];
      double d2 = dx * dx + dy * dy + dz * dz;
      if (d2 > a1) {
        a2 = a1;
        a1 = d2;
      } else if (d2 > a2) {
        a2 = d2;
      }
    }
    nb_dmax = MAX(nb_dmax, sqrt(a1));
    nb_pair = MAX(nb_pair, sqrt(a1) + sqrt(a2));
  }
  if (nb_xs.size() == 3 * (size_t) nlocal) {
    double **x = atom->x;
    double e2 = 0.0;
    for (int i = 0; i < nlocal; i++) {
      double dx = x[i][0] - nb_xs[3 * i], dy = x[i][1] - nb_xs[3 * i + 1], dz = x[i][2] - nb_xs[3 * i + 2];
      e2 = MAX(e2, dx * dx + dy * dy + dz * dz);
    }
    nb_e = MAX(nb_e, sqrt(e2));
  }
  aux_pair_force(student, fs);
  n_student_calls++;
}

// inner force on every owned atom at the current positions (ghosts must be current): the
// harmonic model, the student, or the graft (harmonic difference model + student); with
// middle > 0 the teacher's harmonic model alone
void FixBAOABHRespa::inner_force()
{
  if (inner_kind == STUDENT) {
    student_force();
    fin = fs;
    return;
  }
  if ((inner_kind == GRAFT) && (middle == 0)) student_force();
  harmonic_eval(hm, fref, fin);
  if ((inner_kind == GRAFT) && (middle == 0))
    for (size_t k = 0; k < fin.size(); k++) fin[k] += fs[k];
}

// middle force (middle > 0): the student's anharmonic part F_s - F_hs
void FixBAOABHRespa::middle_force()
{
  student_force();
  harmonic_eval(hs, fsref, fmid);
  for (size_t k = 0; k < fmid.size(); k++) fmid[k] = fs[k] - fmid[k];
}

// outer half kick with F - (fast force), then the middle steps (middle > 0, each with half kicks
// by the middle force around inner substeps) or the inner substeps directly. Inner substeps are
// velocity Verlet under the inner force. The O step is applied once per step, in the middle.
// The closing outer half kick is in final_integrate().
void FixBAOABHRespa::initial_integrate(int /*vflag*/)
{
  compute_target();
  if (student) {
    if (neighbor->lastcall != nb_build) nb_save();
    nb_xs.resize(3 * (size_t) atom->nlocal);
    for (int i = 0; i < atom->nlocal; i++)
      for (int a = 0; a < 3; a++) nb_xs[3 * i + a] = atom->x[i][a];
    nb_e = 0.0;
  }
  double **x = atom->x;
  double **v = atom->v;
  double **f = atom->f;
  double *mass = atom->mass;
  double *rmass = atom->rmass;
  int *type = atom->type;
  int nlocal = atom->nlocal;
  double dt = update->dt;
  double kT = force->boltz * t_target / force->mvv2e;
  double c1o = exp(-gamma * dt), s1o = sqrt(kT * (-std::expm1(-2.0 * gamma * dt)));

  int nmid = MAX(1, middle);
  int ns = MAX(1, nin);
  double dm = dt / nmid;
  double h = dm / ns, hk = 0.5 * h * force->ftm2v, hkm = 0.5 * dm * force->ftm2v;
  int omid = ns / 2;
  // the O step: between middle steps nmid/2 - 1 and nmid/2 for an even number of them, else in
  // the middle of the substeps of middle step nmid/2
  int kO = nmid / 2;
  bool o_between = (middle > 0) && (nmid % 2 == 0);

  // the O step; its kinetic-energy change goes to the reservoir energy (the fix's scalar, ecouple)
  auto ostep = [&]() {
    if (gamma <= 0.0) return;
    double de = 0.0;
    for (int i = 0; i < nlocal; i++) {
      double mi = rmass ? rmass[i] : mass[type[i]];
      double sv = s1o / sqrt(mi);
      double v2 = v[i][0] * v[i][0] + v[i][1] * v[i][1] + v[i][2] * v[i][2];
      for (int a = 0; a < 3; a++) v[i][a] = c1o * v[i][a] + sv * random->gaussian();
      de += mi * (v2 - (v[i][0] * v[i][0] + v[i][1] * v[i][1] + v[i][2] * v[i][2]));
    }
    energy += 0.5 * force->mvv2e * de;
  };

  // the fast forces at these positions were computed at the end of the previous step (nothing
  // moves or reorders atoms in between)
  if ((fin_step != update->ntimestep - 1) || ((int) fin.size() != 3 * nlocal)) {
    inner_force();
    if (middle > 0) middle_force();
  }
  for (int i = 0; i < nlocal; i++) {
    double mi = rmass ? rmass[i] : mass[type[i]];
    if (middle > 0)
      for (int a = 0; a < 3; a++) v[i][a] += dtf * (f[i][a] - fin[3 * i + a] - fmid[3 * i + a]) / mi;
    else
      for (int a = 0; a < 3; a++) v[i][a] += dtf * (f[i][a] - fin[3 * i + a]) / mi;
  }
  for (int k = 0; k < nmid; k++) {
    if (middle > 0)
      for (int i = 0; i < nlocal; i++) {
        double mi = rmass ? rmass[i] : mass[type[i]];
        for (int a = 0; a < 3; a++) v[i][a] += hkm * fmid[3 * i + a] / mi;
      }
    for (int s = 0; s < ns; s++) {
      for (int i = 0; i < nlocal; i++) {
        double mi = rmass ? rmass[i] : mass[type[i]];
        for (int a = 0; a < 3; a++) {
          v[i][a] += hk * fin[3 * i + a] / mi;
          x[i][a] += h * v[i][a];
        }
      }
      host_forward_comm();
      inner_force();
      for (int i = 0; i < nlocal; i++) {
        double mi = rmass ? rmass[i] : mass[type[i]];
        for (int a = 0; a < 3; a++) v[i][a] += hk * fin[3 * i + a] / mi;
      }
      if (!o_between && (k == kO % nmid) && ((s == omid - 1) || (ns == 1))) ostep();
    }
    if (middle > 0) {
      middle_force();
      for (int i = 0; i < nlocal; i++) {
        double mi = rmass ? rmass[i] : mass[type[i]];
        for (int a = 0; a < 3; a++) v[i][a] += hkm * fmid[3 * i + a] / mi;
      }
      if (o_between && (k == kO - 1)) ostep();
    }
  }
  fin_step = -2;    // fin (and fmid) are at the positions at the end of the substeps

  // the neighbor lists are checked right after this (at the end-of-step positions) and then used by
  // the student during the next step's substeps, while the atoms move up to about one step's
  // motion further: rebuild now if that could carry an atom past half the skin (the check of the
  // neighbor command alone allows half the skin at the step's start). The next step's motion is taken
  // as 1.5 times the largest of any step so far, so a step that moves somewhat further than the
  // earlier ones does not overshoot
  if (student) {
    double loc[2] = {0.0, nb_e}, glob[2];
    if ((nb_x.size() == 3 * (size_t) nlocal) && (neighbor->lastcall == nb_build))
      for (int i = 0; i < nlocal; i++) {
        double dx = x[i][0] - nb_x[3 * i], dy = x[i][1] - nb_x[3 * i + 1], dz = x[i][2] - nb_x[3 * i + 2];
        loc[0] = MAX(loc[0], dx * dx + dy * dy + dz * dz);
      }
    loc[0] = sqrt(loc[0]);
    MPI_Allreduce(loc, glob, 2, MPI_DOUBLE, MPI_MAX, world);
    nb_emax = MAX(nb_emax, glob[1]);
    if (glob[0] + 1.5 * nb_emax > 0.5 * neighbor->skin) next_reneighbor = update->ntimestep;
  }
}

void FixBAOABHRespa::final_integrate()
{
  double **v = atom->v;
  double **f = atom->f;
  double *mass = atom->mass;
  double *rmass = atom->rmass;
  int *type = atom->type;
  int nlocal = atom->nlocal;

  // unless the atoms were reneighbored (which may reorder them), the fast forces from the end of
  // the substeps are at the current positions
  bool fresh = (fin_x_step == update->ntimestep) && ((int) fin.size() == 3 * nlocal);
  if (!fresh && ((fin_step != -2) || (neighbor->ago == 0) || ((int) fin.size() != 3 * nlocal))) {
    inner_force();
    if (middle > 0) middle_force();
  }
  fin_step = update->ntimestep;
  for (int i = 0; i < nlocal; i++) {
    double mi = rmass ? rmass[i] : mass[type[i]];
    double r[3];
    if (middle > 0)
      for (int a = 0; a < 3; a++) r[a] = f[i][a] - fin[3 * i + a] - fmid[3 * i + a];
    else
      for (int a = 0; a < 3; a++) r[a] = f[i][a] - fin[3 * i + a];
    for (int a = 0; a < 3; a++) v[i][a] += dtf * r[a] / mi;
    int t = type[i];
    rem2[t] += r[0] * r[0] + r[1] * r[1] + r[2] * r[2];
    if (middle > 0)
      mid2[t] += fmid[3 * i] * fmid[3 * i] + fmid[3 * i + 1] * fmid[3 * i + 1] +
          fmid[3 * i + 2] * fmid[3 * i + 2];
    remn[t]++;
  }
}

/* ----------------------------------------------------------------------
   mollify (MOLLY; Izaguirre, Reich and Skeel, J. Chem. Phys. 110, 9853 (1999), with the per-atom
   filter of the inner model's on-site blocks): the outer force is A'(x)^T (F - F_in)(A(x)) with
     A(x) = x + D F_in(x),   D_i = dt^2 h(dt^2 Omega_i^2) / m_i,   h(z) = (1 - sinc(sqrt z)) / z,
   Omega_i^2 = K_ii / m_i (eigenvalues clipped at 0; h(0) = 1/6). For a single harmonic atom with
   F_in = -K_ii (x - c) this is A = c + sinc(dt Omega_i) (x - c), the averaging filter of the
   impulse method; in general it needs no center. A' = I - D H_in(x), so A'^T g = g - H_in D g,
   the product taken by central differences of F_in (exact for a harmonic inner model). The
   force is the gradient of V_in(x) + V_slow(A(x)): the dynamics stay Hamiltonian.
------------------------------------------------------------------------- */

void FixBAOABHRespa::moll_setup(const HModel &m)
{
  bigint N = natoms_ref;
  double dt = update->dt, conv = force->ftm2v;
  mdblk.assign(9 * (N + 1), 0.0);
  double zmax = 0.0;
  for (bigint i = 1; i <= N; i++) {
    double K[3][3] = {{0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}};
    for (bigint k = m.rowptr[i]; k < m.rowptr[i + 1]; k++)
      if (m.col[k] == (tagint) i)
        for (int a = 0; a < 3; a++)
          for (int b = 0; b < 3; b++) K[a][b] = 0.5 * (m.K[9 * k + 3 * a + b] + m.K[9 * k + 3 * b + a]);
    double ev[3], V[3][3];
    MathEigen::jacobi3(K, ev, V);
    double mi = mass_id[i], hz[3];
    for (int e = 0; e < 3; e++) {
      double z = MAX(ev[e], 0.0) * conv / mi * dt * dt;
      zmax = MAX(zmax, z);
      double r = sqrt(z);
      hz[e] = (z < 1.0e-4) ? (1.0 / 6.0 - z / 120.0) : (1.0 - sin(r) / r) / z;
    }
    // V holds the eigenvectors in its columns
    for (int a = 0; a < 3; a++)
      for (int b = 0; b < 3; b++) {
        double t = 0.0;
        for (int e = 0; e < 3; e++) t += V[a][e] * hz[e] * V[b][e];
        mdblk[9 * i + 3 * a + b] = t * dt * dt * conv / mi;
      }
  }
  if (comm->me == 0)
    utils::logmesg(lmp, "  baoab/hrespa: mollify, per-atom filter from the inner model's on-site "
                   "blocks, largest dt * Omega {:.3f} (sinc {:.3f})\n", sqrt(zmax),
                   zmax > 0.0 ? sin(sqrt(zmax)) / sqrt(zmax) : 1.0);
}

int FixBAOABHRespa::setmask()
{
  int mask = FixBAOAB::setmask();
  if (moll) mask |= PRE_FORCE | POST_FORCE;
  return mask;
}

// owned atoms to mxsave + s * d (d: 3 per owned atom; nullptr: back to mxsave), ghosts updated
void FixBAOABHRespa::moll_place(const std::vector<double> *d, double s)
{
  double **x = atom->x;
  int nlocal = atom->nlocal;
  for (int i = 0; i < nlocal; i++)
    for (int a = 0; a < 3; a++) x[i][a] = mxsave[3 * i + a] + (d ? s * (*d)[3 * i + a] : 0.0);
  host_forward_comm();
}

// before the force call: fin = F_in(x) (kept for final_integrate), the atoms moved to A(x)
void FixBAOABHRespa::pre_force(int /*vflag*/)
{
  moll_active = false;
  if (!moll || mdblk.empty()) return;
  double **x = atom->x;
  tagint *tag = atom->tag;
  int nlocal = atom->nlocal, nall = nlocal + atom->nghost;
  if ((fin_step != -2) || (neighbor->ago == 0) || ((int) fin.size() != 3 * nlocal)) inner_force();
  mfx = fin;
  mxsave.resize(3 * (size_t) nall);
  for (int i = 0; i < nall; i++)
    for (int a = 0; a < 3; a++) mxsave[3 * i + a] = x[i][a];
  mda.resize(3 * (size_t) nlocal);
  for (int i = 0; i < nlocal; i++) {
    const double *D = &mdblk[9 * tag[i]];
    for (int a = 0; a < 3; a++)
      mda[3 * i + a] = D[3 * a] * mfx[3 * i] + D[3 * a + 1] * mfx[3 * i + 1] + D[3 * a + 2] * mfx[3 * i + 2];
  }
  moll_place(&mda, 1.0);
  moll_active = true;
}

// after the force call (f = F at A(x)): f becomes A'^T (F - F_in)(A) + F_in(x), so that the outer
// kicks (f - fin) apply the mollified slow force; x is restored
void FixBAOABHRespa::post_force(int /*vflag*/)
{
  if (!moll_active) return;
  moll_active = false;
  double **f = atom->f;
  tagint *tag = atom->tag;
  int nlocal = atom->nlocal;
  // slow force at A
  inner_force();
  std::vector<double> fa = fin, g(3 * (size_t) nlocal), u(3 * (size_t) nlocal), fp;
  for (int k = 0; k < 3 * nlocal; k++) g[k] = f[k / 3][k % 3] - fin[k];
  for (int i = 0; i < nlocal; i++) {
    const double *D = &mdblk[9 * tag[i]];
    for (int a = 0; a < 3; a++)
      u[3 * i + a] = D[3 * a] * g[3 * i] + D[3 * a + 1] * g[3 * i + 1] + D[3 * a + 2] * g[3 * i + 2];
  }
  // -H_in(x) u = (F_in(x + e u) - F_in(x - e u)) / (2 e); u is of the size of A - x, a small
  // fraction of it keeps the difference in the harmonic range of the inner force
  const double e = 0.01;
  moll_place(&u, e);
  inner_force();
  fp = fin;
  moll_place(&u, -e);
  inner_force();
  for (int k = 0; k < 3 * nlocal; k++) f[k / 3][k % 3] = g[k] + (fp[k] - fin[k]) / (2.0 * e) + mfx[k];
  // V_in(x) - V_in(A) by Simpson's rule along A -> x (exact for a cubic inner potential), for f_ID[1]
  moll_place(&mda, 0.5);
  inner_force();
  double ec = 0.0;
  for (int k = 0; k < 3 * nlocal; k++) ec += (fa[k] + 4.0 * fin[k] + mfx[k]) * mda[k] / 6.0;
  MPI_Allreduce(&ec, &moll_ec, 1, MPI_DOUBLE, MPI_SUM, world);
  moll_place(nullptr, 0.0);
  fin = mfx;
  fin_x_step = update->ntimestep;
}

// f_ID[1]: V_in(x) - V_in(A(x)) at the positions of the last force call, computed in post_force (no
// communication here: thermo output runs outside the fix hooks, where KOKKOS does not keep the host and
// device copies of x and f in step); 0 before the first step of a run. etotal + f_ID[1] is the energy
// conserved without a thermostat
double FixBAOABHRespa::compute_vector(int n)
{
  if ((n != 0) || !moll) return 0.0;
  return moll_ec;
}
