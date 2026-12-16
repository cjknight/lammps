/* -*- c++ -*- ----------------------------------------------------------
   LAMMPS - Large-scale Atomic/Molecular Massively Parallel Simulator
   https://www.lammps.org/, Sandia National Laboratories

   Copyright (2003) Sandia Corporation.  Under the terms of Contract
   DE-AC04-94AL85000 with Sandia Corporation, the U.S. Government retains
   certain rights in this software.  This software is distributed under
   the GNU General Public License.

   See the README file in the top-level LAMMPS directory.
------------------------------------------------------------------------- */

#ifdef FIX_CLASS
// clang-format off
FixStyle(baoab/hrespa,FixBAOABHRespa);
// clang-format on
#else

#ifndef LMP_FIX_BAOAB_HRESPA_H
#define LMP_FIX_BAOAB_HRESPA_H

#include "fix_baoab_tether_base.h"

#include <vector>

namespace LAMMPS_NS {

// Hessian-built RESPA for systems without a molecular split (crystals, glasses, ...).
// Inner level = the harmonic model F_h(x) = f_ref - K (x - x_ref) of the whole force field,
// with K cut at "cut" and the acoustic sum rule restored; it is integrated with velocity
// Verlet substeps (one forward_comm each, no force-field calls). Outer level = the full force
// minus F_h, applied as half kicks at the ends of the step. The Langevin O step (gamma = 1/damp)
// is applied once per step, mid-loop.
// Phase 1 layout: the reference (x_ref, f_ref, K as CSR rows by atom ID) is replicated on every
// rank, built once by finite differences of whole-system recomputes (6N) or read from a file.
// Optional student (a second, cheap pair style, keywords student_style/student_coeff): the inner
// force is then either the student itself (inner_force student) or the "graft" (default with a
// student) F_h + F_s - F_hs, where F_hs is the student's own harmonic model at the same
// reference: the teacher's curvature plus only the student's anharmonicity. The graft is stored
// as one harmonic model with K - K_s and f_ref - f_s,ref. With "middle M" (graft only) there are
// three levels, as the Python prototype's graft3: F_h on the inner substeps, the student's
// anharmonic part F_s - F_hs as M middle steps per timestep, the teacher's remainder outermost.
// "mollify yes" (MOLLY, not with middle): the outer force is evaluated at mollified positions
// A(x) = x + D F_in(x), D = per-atom (1 - sinc(dt Omega_i)) / (m_i Omega_i^2), Omega_i^2 from the
// inner model's on-site block K_ii at the reference, and applied as A'(x)^T (F - F_in)(A(x)),
// A' = I - D H_in(x) (Hessian-vector product of the inner force by central differences): the
// dynamics of the potential V_in(x) + V_slow(A(x)), so still Hamiltonian, with the fast motion
// filtered out of the outer impulses. f_ID[1] = V_in(x) - V_in(A), add it to etotal for NVE checks.

class FixBAOABHRespa : public FixBAOABTetherBase {
 public:
  FixBAOABHRespa(class LAMMPS *, int, char **);
  ~FixBAOABHRespa() override;

  void init() override;
  void post_run() override;
  void setup_pre_force(int) override;
  void setup(int) override;
  void initial_integrate(int) override;
  void final_integrate() override;
  int setmask() override;
  void pre_force(int) override;
  void post_force(int) override;
  double compute_vector(int) override;
  double memory_usage() override;

 private:
  enum { HARMONIC, STUDENT, GRAFT };
  int inner_user, nin, inner_kind, middle;
  double cut, wmax, eps;
  char *file_in, *file_out;
  bool ready;
  bigint natoms_ref;
  std::vector<double> xref, fref, mass_id;   // 3 (or 1) per atom ID, index = ID
  struct HModel {
    std::vector<bigint> rowptr;              // CSR rows by atom ID (size natoms + 2)
    std::vector<tagint> col;                 // column atom ID of each 3x3 block
    std::vector<double> K;                   // 9 per block, (a, b) row-major: K_{ia, jb}
  };
  HModel hm;                                 // the harmonic part of the inner force
  HModel hs;                                 // middle > 0: the student's harmonic model
  std::vector<double> fsref;                 // middle > 0: the student's force at x_ref (by ID)
  std::vector<double> fin, fs, fmid;         // inner, student, middle force (owned atoms, 3 each)
  bigint fin_step;                           // step at whose end fin was computed (-1 = none)
  // outer remainder (force - fast force) and middle force: sums of squares and counts by type
  std::vector<double> rem2, mid2;
  std::vector<bigint> remn;

  // mollify
  int moll;
  std::vector<double> mdblk;                 // D by atom ID, 9 each (symmetric 3x3)
  std::vector<double> mxsave, mfx, mda;      // x (owned + ghost), F_in(x), A(x) - x (owned)
  bigint fin_x_step;                         // step whose pre_force left fin at the current x
  bool moll_active;                          // pre_force moved the atoms to A(x)
  double moll_ec;                            // V_in(x) - V_in(A(x)) from the last post_force
  void moll_setup(const HModel &);
  void moll_place(const std::vector<double> *, double);

  // student
  std::string student_name;
  int student_suffix;    // accelerator suffix setting at the fix command
  std::vector<std::string> student_settings, student_coeff;
  class Pair *student;
  bigint n_student_calls, n_student_calls_run0;
  // the student's neighbor list is built with the system's: positions at that build (nb_x) and its
  // step; positions at the start of this step (nb_xs); the largest distance any atom has moved from
  // nb_x at a student evaluation during this run (nb_dmax), the largest sum of the two largest such
  // distances on this processor (nb_pair), from nb_xs during this step (nb_e) and during any step of
  // this run (nb_emax)
  std::vector<double> nb_x, nb_xs;
  bigint nb_build;
  double nb_dmax, nb_pair, nb_e, nb_emax;
  void nb_save();

  // restart files carry the model (reference, forces, K; the student's harmonic model with middle),
  // so a restarted run neither rebuilds it at the current configuration nor needs the model file
  void restart_payload(std::vector<double> &) const override;
  void restart_apply(const double *, bigint) override;
  bool restored;                             // the model came from a restart file, not yet set up

  void setup_model();
  int build_worlds;    // partitions that shared the last model build (1: none)
  void build_model_fd(class Pair *, std::vector<double> &, std::vector<tagint> &,
                      std::vector<tagint> &, std::vector<double> &);
  void read_model(const char *, std::vector<tagint> &, std::vector<tagint> &,
                  std::vector<double> &);
  void write_model(const char *) const;
  void finish_model(std::vector<tagint> &, std::vector<tagint> &, std::vector<double> &, HModel &);
  double fastest_frequency(const HModel &) const;
  void harmonic_eval(const HModel &, const std::vector<double> &, std::vector<double> &) const;
  void student_force();
  void inner_force();
  void middle_force();
};

}    // namespace LAMMPS_NS

#endif
#endif
