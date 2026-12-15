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
FixStyle(baoab/molblock,FixBAOABMolblock);
// clang-format on
#else

#ifndef LMP_FIX_BAOAB_MOLBLOCK_H
#define LMP_FIX_BAOAB_MOLBLOCK_H

#include "fix_baoab_tether_base.h"

#include <vector>

namespace LAMMPS_NS {

// Hessian-built auto-RESPA for small stiff molecules (water, ...): the bonds and angles of each
// molecule get a fast harmonic force field in internal coordinates, built from finite-difference
// curvature probes (probe_atom()) and integrated with inner substeps; everything else is the
// slow force. Formerly "fix baoab/tether ... molblock yes".

class FixBAOABMolblock : public FixBAOABTetherBase {
 public:
  FixBAOABMolblock(class LAMMPS *, int, char **);
  ~FixBAOABMolblock() override;

  int setmask() override;
  void init() override;
  void initial_integrate(int) override;
  void pre_force(int) override;
  void setup_pre_force(int) override;
  void setup(int) override;
  void post_force(int) override;
  void final_integrate() override;
  double memory_usage() override;
  double compute_vector(int) override;
  void grow_arrays(int) override;
  void copy_arrays(int, int, int) override;
  int pack_exchange(int, double *) override;
  int unpack_exchange(int, double *) override;
  int pack_forward_comm(int, int *, double *, int, int *) override;
  void unpack_forward_comm(int, int, double *) override;
  int pack_border(int, int *, double *) override;
  int unpack_border(int, int, double *) override;
  int pack_restart(int, double *) override;
  void unpack_restart(int, int) override;
  int size_restart(int) override;
  int maxsize_restart() override;

 private:
  // restart files: the per-atom molecule state (as pack_exchange) and the global state the fix
  // changes while it runs (one record per processor, see restart_payload())
  void restart_payload(std::vector<double> &) const override;
  void restart_apply(const double *, bigint) override;
  double theta;          // a molecule is stiff if a fast mode has omega*dt > theta
  int refresh_every;     // steps between force-constant refreshes
  int heff_samples;      // > 0: refresh by trajectory estimate (EMA time constant, refreshes)
  double gamma_soft;     // thermostat friction (default 1/damp)
  int gamma_soft_was_set;
  // anharmonic keyword: fast potential of a bond coordinate d = r - r0 gets c3 d^3 + c4 d^4 on top of
  // the harmonic F (the measured F stays the curvature at r0)
  double anh_c3, anh_c4;
  double anh_c0;    // center of the anharmonic terms: mean bond length over all molecules, first step
  // EXPERIMENT inner_pair_style / inner_pair_coeff: a cheap pair style (e.g. coul/dsf) added to the inner
  // model; its forces between molecules act at every substep (all atoms advance in lockstep, ghost
  // positions communicated per substep) and are subtracted from the force at a(x). Requires mollify
  std::string ip_name;
  int ip_suffix;    // accelerator suffix setting at the fix command
  int ip_project;    // 1: the inner pair force only along the molecules' bonds and angles
  std::vector<double> ip_fall;    // inner pair force on owned + ghost atoms (projection)
  void ip_project_force(std::vector<double> &fo);
  std::vector<std::string> ip_settings, ip_coeff;
  class Pair *ip_pair;
  std::vector<double> ip_f;    // inner pair force on the owned atoms
  void mb_inner_lockstep();
  void ip_add_fast(std::vector<double> &fin);
  void ip_force(std::vector<double> &fo);
  void ip_intra_add(std::vector<double> &fo, double sign);
  int ip_intra;    // 1: the inner pair style counted the pairs within a molecule, take them out
  bool anh_cset;
  int mb_anh;
  int mb_anchor_every;    // anchor: 0 once, 1 every step, 2 local (per-bond local stiffness)
  // student: the fast force is an anharmonic potential instead of the harmonic model:
  // Morse D [1 - exp(-a (r - r0))]^2 per bond, K (theta - theta0)^2 per angle (theta0 in rad).
  // mb_student 1: the same given parameters for all bonds and angles; 2 ("student fit"): fitted in
  // the run per bond class (pair of atom types) and angle class (vertex type, end types) to the
  // force on the coordinates, phi, of every step (samples binned around the class mean); 3 ("student
  // fit_curv", TEST): 2 plus a harmonic correction that gives the fast model the force constants F
  int mb_student;
  // mollify: the slow force is evaluated with every molecule's internal coordinates s replaced by
  // s0 + Phi (s - s0), Phi = sinc(dt Omega) over the molecule's fast modes (Omega from F and G), and
  // applied through the chain rule (mollified impulse method)
  int mb_moll;
  bool mb_moll_have;                      // mb_xa / mb_fa hold last step's mollified sample
  std::vector<double> mb_xsave, mb_xa, mb_fa, mb_phi;
  double st_D, st_a, st_r0, st_K, st_th0;
  static constexpr int ST_NB = 160;       // bins per class
  int st_ncls, st_nfit, st_since;         // classes, fits done, steps since the last fit
  std::vector<int> st_map;                // class code -> class (-1 unused); bonds, then angles
  std::vector<int> st_ang;                // per class: 0 bond, 1 angle
  std::vector<double> st_ref, st_wid;     // per class: bin center, bin width
  std::vector<double> st_bin;             // per class ST_NB x 3: count, sum (s - ref), sum phi
  std::vector<double> st_par;             // per class 3: bond D a r0, angle K theta0 -
  void st_setup();
  void st_fit();
  std::vector<double> st_fpool;           // fit_curv: per pair of classes (and q == r or not), mean F
  void st_pool();

  // probe data per atom (owned atoms measured, ghosts filled by forward comm at a refresh)
  std::vector<double> mb_Hown;    // nall x 9: raw symmetrized own block H_ii
  std::vector<double> mb_X;       // nall x MOLPART x 9: dF_partner/dx_i (row = partner force comp)
  std::vector<tagint> mb_tag;     // nall x MOLPART: partner tags
  std::vector<int> mb_n;          // nall: number of partners
  std::vector<tagint> mb_btop;    // nall x mb_bpa: bond partner tags (own bond list)
  std::vector<tagint> mb_atop;    // nall x 3 mb_apa: angle atom tags (own angle list)
  std::vector<int> mb_nbt, mb_nat;    // nall: number of bonds / angles listed

  // molblock (auto-RESPA, see mb_refresh()): Hessian-built fast force field for the bonds and
  // angles of small stiff molecules, integrated with inner substeps
  static constexpr int MBA = 5;           // max atoms per molecule (atom + 4 bond/angle partners)
  static constexpr int MBN = 3 * MBA;     // max Cartesian dimension of a molecule
  struct MBMol {
    int n = 0;                            // atoms in the molecule
    int nm = 0;                           // fast modes (= nic, or 0 if the molecule is not stiff)
    bool valid = false;                   // all atoms local this step
    tagint tag[MBA];
    double m[MBA];
    double xref[MBA][3];                  // geometry (rel. to COM) at refresh
    double w[MBN];                        // GF angular frequencies of the fast set (1/time)
    double Dref[MBN][MBN];                // mass-weighted Hessian at refresh
    int nic = 0;                          // fast internal coordinates (bonds, angles)
    // 0 = bond (a,b), 1 = angle (a,b,c) with vertex b, 2..7 = linear bend (a,b,c): component
    // (type-2)%2 of b's displacement from line a-c, frame from lab axis (type-2)/2 (mb_lin_frame)
    int ic_type[MBN], ic_at[MBN][3];
    double Fic[MBN][MBN];                 // internal-coordinate force constants
    double sig0[MBN];                     // reference internal coordinates (anchored once)
    bool have_s0 = false;
    double Fold[MBN][MBN];                // force constants still in use until the next step
    bool pending = false;                 // Fold valid, switch to Fic at the next step start
    // trajectory estimate of F: sums of ds ds^T and dphi ds^T over consecutive steps since the
    // last update (phi = raw internal-coordinate force), and the previous step's s and phi
    int nd = 0;
    bool hprev = false;
    double sprev[MBN], pprev[MBN], dss[MBN][MBN], dps[MBN][MBN];
    // mollify: the previous step's first differences; the samples are second differences
    bool hd = false;
    double dsp[MBN], dpp[MBN];
    // anharmonic terms: expanded about each bond's running mean length (true positions)
    bool hca = false;
    double ca[MBN] = {};
    bool has_mom = false;                 // averaged moments (finite-difference F as prior)
    double Sss[MBN][MBN], Sps[MBN][MBN];
    double kl[MBN], bl[MBN];              // anchor local: bond stiffness at the step start, its slope
    double rs[MBN][5];                    // anchor local: decaying sums of the stiffness fit
  };
  double mb_local_g(const MBMol &, int, double) const;
  void mb_moll_filter(const MBMol &, const double (*)[3], double (*)[MBN]) const;
  int st_class(const MBMol &, int) const;
  int mb_verbose;
  int mb_inner_user, mb_nin;              // user substeps (0 = auto), current substeps
  double mb_wmax;                         // fastest refreshed frequency (1/time)
  double mb_local_mem;                    // anchor local: fit memory (fs)
  int mb_local_max;                       // anchor local: coordinate types fitted (0 bonds, 1 + angles)
  double mb_wloc;                         // anchor local: largest bond stiffness / F_qq this step
  void mb_fast_force(const MBMol &, const double (*)[3], double (*)[3], bool = false) const;
  void mb_ic_eval(const MBMol &, const double (*)[3], double *, double (*)[MBN]) const;
  int mb_stiff_modes(const MBMol &, const double (*)[3]) const;
  void mb_gf_forceconst(MBMol &, const double (*)[3], const double (*)[3]);
  void mb_gf_freqs(MBMol &, const double (*)[3]);
  void mb_ic_force(const MBMol &, const double (*)[3], const int *, double *, double *,
                   const double * = nullptr) const;
  void mb_reestimate();
  double mb_anh_d1(const MBMol &M, int q, double d) const
  {
    return (mb_anh && (M.ic_type[q] == 0)) ? d * d * (3.0 * anh_c3 + 4.0 * anh_c4 * d) : 0.0;
  }
  double mb_anh_d2(const MBMol &M, int q, double d) const
  {
    return (mb_anh && (M.ic_type[q] == 0)) ? d * (6.0 * anh_c3 + 12.0 * anh_c4 * d) : 0.0;
  }
  void mb_lin_sym(MBMol &, double (*)[MBN]) const;
  void mb_lin_reframe(MBMol &, const double (*)[3]) const;
  bigint mb_last_refresh;
  bigint mb_step;                         // step whose positions/forces mb_prepare() processes
  // parallel layout: every rank integrates its own copy of each molecule with an owned atom
  // (ghosts for the rest), so the inner loop needs no communication. A molecule's persistent
  // state lives on its anchor (lowest-ID) atom, travels with it (exchange) and to ghost copies
  // (borders); between reneighborings each copy evolves it identically.
  std::vector<MBMol> mbmols;              // this rank's molecule copies (rebuilt each call)
  std::vector<int> mb_aidx;               // local or ghost index of each copy's anchor atom
  std::vector<int> mb_member;
  // bond topology in use: from the data file, or detected from the probes ("bonds detect")
  static constexpr int MBDB = 6, MBDA = 24;    // detected bonds, angles per atom at most
  static constexpr double MB_UNSET = 1.0e300;  // reference value of a term not yet set
  int mb_detect, mb_tw, mb_sized;     // detect bonds, row length of mb_topo, state sized after detection
  tagint **mb_topo;                   // per atom: [0] large molecule, [1] bonds, [2] angles, then their atom IDs
  std::vector<double> mb_K;           // nall x MOLPART: stretch stiffness of each partner pair (detection)
  void mb_candidates(int, const double (*)[3], int, const int *, const std::vector<double> &, int,
                     const std::vector<tagint> &, const std::vector<double> &);
  void mb_detect_topology();
  void mb_classify();
  // molecules of more than MBA atoms (see mb_big_refresh()): one harmonic term per bond and per
  // angle, constants fitted to the measured Hessian, stored with every atom of the term
  int mb_ts, mb_anybig, mb_anchored;  // row length of mb_term, any such molecule, s0 set
  double mb_wbig;                     // fastest term frequency (1/time)
  double **mb_term;                   // per atom: [0] = 1 if s0 set, then (F, s0) per bond, per angle
  std::vector<double> mb_dx, mb_ft;   // substep displacement (nall x 3), term force (nlocal x 3)
  bool mb_isbig(int) const;
  bool mb_term_atoms(int, int, int, int *) const;
  void mb_big_refresh();
  void mb_big_anchor();
  void mb_big_guard();
  double *mb_ke;                      // per atom: corrected kinetic energy (see mb_final_integrate())
  int mb_average;                     // EXPERIMENT: average the probed second derivatives over all probes
  bigint mb_ngroup;                   // atoms in the fix group
  bigint mb_ndrop;                    // terms dropped by mb_big_guard() since the last refresh
  void mb_big_force();
  int mb_nicmax, mb_ss, mb_bpa, mb_apa, mb_commflag, mb_probe_size, mb_nmax;
  double **mb_state;                      // per atom: [0] = 1 if anchor holding state, then MBMol
  tagint *mb_anc;                         // per atom: anchor tag of its molecule (0 = none)
  bool mb_locate(const MBMol &, int *, double (*)[3]) const;
  void mb_rel(const MBMol &, const double (*)[3], double (*)[3]) const;
  int mb_pack(const MBMol &, double *) const;
  void mb_unpack(MBMol &, const double *) const;
  void mb_gather();
  void mb_scatter();
  double mb_gauss(tagint, int) const;
  void mb_refresh();
  void mb_prepare();
  void mb_initial_integrate();
  void mb_final_integrate();
};

}    // namespace LAMMPS_NS

#endif
#endif
