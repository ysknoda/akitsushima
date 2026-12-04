---
status: accepted (index of future work; each item gets its own ADR; reviewed 2026-12-04)
---

# Future work: MLIP with explicit electrostatics under ESM, and open items

Recorded 2026-09-27; the user decides when each item starts.  Done since:
item 2 (ADR-0036), item 7 (ADR-0033), A4 (`min_feature_std`, ADR-0023);
A1 see below.  Order of the open items: "Review 2026-12-04" at the end.
Each item below needs its own ADR (or an update of this one) before
implementation, starting with the open questions listed under it.

## 1. MLIP + ESM through a fixed-charge Delta-learned MLIP (Q19-Q21, agreed)

*Done as ADR-0075 (0.4.0a25): fixed Gaussian charges, sigma_q auto =
r_cut / 6, 3D Ewald training data; open parts listed there.*

### Why MLIP + ESM is refused today

`_build_from_yaml_mlip` (fitting/registry.py) refuses `coulomb_method`,
`charges` and `esm` with `type: MLIP` (ADR-0008):

1. **Double counting.**  The MLIP is trained on total DFT energies (forces,
   stress), which already contain the ionic electrostatics; adding an ESM
   Coulomb term counts it twice.
2. **Locality.**  An atom-centred MLIP sees only its cutoff sphere; the
   long-range 1/r interaction, electrode image charges and an applied
   field -- exactly what ESM describes -- are invisible to it.
3. **Boundary conditions.**  Whatever electrostatics the model absorbed was
   learned under the training data's (usually 3D periodic) boundary
   conditions and cannot be converted to vacuum / electrode slabs.

### It is not physically impossible

Split long and short range:

    E_MLIP(train) = E_DFT - E_Coul(q; boundary conditions of the DFT data)
    E(use)        = E_MLIP + E_Coul(q; ewald | pppm | esm)

The MLIP learns only the short-range remainder (repulsion, covalency,
in-cutoff polarisation); the explicit Coulomb term carries the long range
under whichever boundary conditions the run uses.  Double counting is
excluded by construction, and each Coulomb term matches its own boundary
conditions -- the structure of Buckingham + Ewald, with the MLIP as the
short-range part.

**Physical limits that stay:** fixed charges cannot describe charge
transfer or the electronic response to a field or an electrode (constant-
potential behaviour); that needs environment-dependent charges (item 1b).
Transferability of the short-range part to surfaces depends on surface
configurations in the training data.

### Decisions (2026-09-27)

- **Q19 -- scope (C):** first (a) the fixed-charge Delta-learned MLIP,
  built from the existing atom-centred MLIP and ESMCoulomb; (b)
  environment-dependent charges (charges predicted by the model,
  charge equilibration solved under the ESM boundary conditions) later,
  in a separate ADR.
- **Q20 -- target and data:** ionic oxide slabs, MgO first.  First
  verification as in ADR-0007: train on synthetic data from Buckingham +
  Ewald and check the MLIP + ESM results against Buckingham + ESM through
  the same solvers; real DFT data afterwards.
- **Q21 -- total-energy MLIPs:** an MLIP trained on total energies stays
  refused with ESM (and any coulomb_method).  The error message will
  point to the Delta-learned model.  The model file records the charges
  and the boundary conditions of the Coulomb baseline it was trained
  against, so a solver can tell mechanically whether a Coulomb term may be
  added.

### Open questions (next grilling round, before implementation)

- Charge source: user-given formal charges, charges from a classical fit,
  or charges fitted jointly with the MLIP.
- Baseline form: point charges, or Gaussian charges of width sigma_q (finite
  at r -> 0, so the MLIP need not learn a divergent attraction between
  opposite charges; ESM already works with Gaussian charges internally).
  A fixed short-range repulsive core as part of the baseline?
- Baseline boundary conditions per training structure (3D Ewald for
  periodic DFT, ESM for QE-ESM slab data) and how they are stored.
- Which solvers and which verification tolerances (sized by the model's
  force error, as in ADR-0007).

## 2. In-plane barostat (NPT with ESM)

*Done as ADR-0036 (0.2.0a26): `cell_dof: xy` (independent) and `xy_iso`
(scaled together), both at P = 0 with ESM.*

ADR-0008 refuses NPT with ESM because the only barostat is isotropic and
would move the ESM boundaries (Lz).  Needed: a barostat acting on a_x and
b_y only (rectangular in-plane cell, Lz and shear fixed), i.e. the
"in-plane only" row of the agreed ADR-0008 table.  Open: isotropic in-plane
(a_x = b_y scaled together) vs independent a_x, b_y; target stress
(in-plane components of the pressure tensor only).

## 3. Multi-species CFCMC

ADR-0009 builds CFCMC for a single exchanged species (the old
multi-species `species_params` / `SpeciesParams` interface was removed
with OSMMCSimulation).  Needed for e.g. Li2O or salt insertion: one
fractional atom per species (or a species choice per lambda cycle), with
per-species mu, bias w(lambda) and estimators; for ionic species, charge-
neutral insertion (ion pairs as one fractional unit) or bc2 / bc3 ESM,
whose electrode takes the net charge.  Open: per-species fractional atoms
vs fractional neutral groups; verification (ideal mixture, NIST mixtures
if available, gcmc per species).

## 4. Constant-potential ESM

The present ESM (bc2 / bc3) is constant-charge: the electrode takes the
image charge of the slab's net charge for a fixed electron count.
Constant potential (fixed electrode potential / chemical potential of the
electrons, mu_e) needs the electrode charge (or the ions' charges) to
adjust -- a grand-canonical treatment of the electrons, related to item
1b.  Open: formulation for fixed point charges (electrode charge as a
dynamical or optimised variable) and its verification.

## 4b. Dielectric medium and electrolyte (ADR-0068, recorded 2026-12-03)

Otani & Sugino (2006) give a fourth boundary condition, bc(iv) solvent |
vacuum | solvent: semi-infinite media of relative permittivity eps_r
(78.4 for water) at |z| >= z1, Green function eq. (16), images weighted
by ((eps_r - 1)/(eps_r + 1))^n, eq. (17).  A finite eps_r needs a
neutralising charge for a charged slab; the paper supplies it with the
modified Poisson-Boltzmann (MPB) electrolyte of its Appendix A (ion
densities solved self-consistently with V, a Stern layer, an exclusion
volume), on a z grid several times longer than the slab's.  Neither is
implemented: the paper keeps the nuclei in eps_r = 1 regions, and no
classical-force-field use of a dielectric continuum is in sight yet.
The Green function itself would be one more kernel for `_esm_apply`
(the image series is geometric, as for bc2); MPB would make the G|| = 0
solve self-consistent.  Also not adopted: a cell boundary z0 separate
from the medium at z1 (Quantum ESPRESSO's esm_w) -- with no wave
functions, z1 = Lz/2 places the medium through Lz alone.

## Appendix: MLIPs that separate short- and long-range energies (literature, 2026-09-27)

Surveyed for item 1 (and items 1b, 4).  Only what was read in the source
(paper text via arXiv / ar5iv, or official documentation) is stated; items
marked UNVERIFIED were seen only in abstracts or secondary summaries.

| method | energy split | charges | short-range trained on | source read |
|---|---|---|---|---|
| **DPLR** (Deep Potential Long-Range) | E = E_DP + E_ele | Gaussian charges on ions (fixed, e.g. O 6, H 1) and on Wannier centroids (fixed charge, position predicted by a Deep Wannier network) | E* - E_ele (electrostatics subtracted from the labels) | DeePMD-kit documentation (DPLR page) |
| **4G-HDNNP** | E_total(R, Q) = E_elec(R, Q) + E_short(R, Q), E_short = sum of atomic energies | global charge equilibration: E_Qeq = E_elec + sum(chi_i Q_i + J_i Q_i^2 / 2), chi_i from atomic NNs, element hardness J_i, Gaussian widths sigma_i from covalent radii, total charge by a Lagrange multiplier; chi_i trained to reference (Hirshfeld) charges | E_ref - E_elec; the charges are also extra inputs to the short-range NNs | arXiv:2009.06484 (ar5iv text) |
| **3G-HDNNP** | E = E_elec + E_short | charges predicted directly by atomic NNs from the local environment (no equilibration, so no non-local charge transfer) | UNVERIFIED (the 2011 paper was not read; the description of its charges is from the 4G paper) | 4G paper's comparison |
| **LES** (latent Ewald summation) | E = E_sr + E_lr | latent charges q_i = Q(B_i) from the local descriptors, learned from energies and forces only (no charge labels), not constrained to neutrality or physical magnitude | jointly trained (no subtraction); E_lr = (1/V) sum_{0<k<kc} exp(-sigma^2 k^2 / 2) / k^2 abs(S(k))^2, k = 0 omitted, sigma ~ 1 A | arXiv:2408.15165 (ar5iv text) |
| **ec-MLP** (electrochemical MLP) | long-range electrostatics from the charge distribution + short-range MLP residual | electrolyte: Deep Wannier centroids (atomic dipoles); electrode: polarisable electrode, induced charge under applied bias; run with LAMMPS in constant-potential mode | the residual (details UNVERIFIED: from search-result summaries of Ai2-Kit, arXiv:2607.00613) | search summary only |

**What this means for item 1 (fixed-charge Delta-learned MLIP):**

- The plan "E_MLIP = E_DFT - E_Coul(q), then E_MLIP + E_Coul(q; esm)" is the
  DPLR / 4G-HDNNP pattern with fixed charges on the ions only -- DPLR
  without Wannier centroids.  It needs no new theory, only the baseline
  subtraction in training and bookkeeping in the model file.
- **Gaussian charges are the norm.**  DPLR and 4G-HDNNP both use Gaussian
  charge densities, which keeps E_ele finite at short range; in DPLR the
  width (beta, LAMMPS `gewald`) must be the same in training and in use.
  This favours the Gaussian option of the open question "baseline form",
  and ESM already works with Gaussian charges internally (ESMCoulomb adds
  the erfc complement only to reach point charges; a Gaussian baseline
  would skip it).  The width must then be stored in the model file.
- **Charge source:** DPLR uses fixed formal-like charges; 4G fits
  electronegativities to Hirshfeld charges; LES learns unconstrained
  latent charges from energies and forces.  With ESM, unconstrained latent
  charges are unsafe: bc1 needs a neutral cell and the electrode of
  bc2 / bc3 responds to the physical net charge, so charges used with ESM
  must be physical and sum to the true total charge (as in 4G's
  constraint).
- **Item 1b** (environment-dependent charges) is the 4G-HDNNP scheme; under
  ESM the charge equilibration would use the ESM Green's function instead
  of Ewald for E_elec.  **Item 4** (constant potential) is what ec-MLP
  does with a polarisable electrode on top of the short-range residual.

**Sources**
- DeePMD-kit documentation, "Deep potential long-range (DPLR)":
  https://docs.deepmodeling.com/projects/deepmd/en/r2/model/dplr.html ;
  L. Zhang, H. Wang, M. C. Muniz, A. Z. Panagiotopoulos, R. Car, W. E,
  J. Chem. Phys. 156, 124107 (2022) (bibliographic data from the journal
  page; paper text not read).
- T. W. Ko, J. A. Finkler, S. Goedecker, J. Behler, Nat. Commun. 12, 398
  (2021), DOI 10.1038/s41467-020-20427-2; text read as arXiv:2009.06484.
- N. Artrith, T. Morawietz, J. Behler, Phys. Rev. B 83, 153101 (2011)
  (3G-HDNNP; bibliographic data only).
- B. Cheng, npj Comput. Mater. 11, 80 (2025), DOI
  10.1038/s41524-025-01577-7; text read as arXiv:2408.15165.
- D. M. Anstine, O. Isayev, J. Phys. Chem. A 127, 2417 (2023) (review of
  MLIPs and long-range physics; bibliographic data only).
- ec-MLP: Ai2-Kit, arXiv:2607.00613 (search summary only, UNVERIFIED);
  related: J.-X. Zhu, J. Cheng, arXiv:2407.17740 (hybrid dielectric
  response at metal / electrolyte interfaces; abstract only).

## 5. Atom-centred linear and quadratic MLIP (Q29, Q31 agreed 2026-09-28)

*Done as ADR-0076 (0.4.0a26); the quadratic terms use the top k <= 140
whitened directions instead of the 10 000-term refusal.*

The linear model exists only in the tabular form, so gcmc, osmc and kappa
(which need per-atom energies, ADR-0007) have no light model.  Planned:

    eps_s(G_i) = w_s . G_i + b_s  (+ G_i^T Q_s G_i with quadratic: true)
    E = sum_i eps_s(G_i)

- Solver: ridge only, reg chosen on the structure-grouped validation split
  (the atom-centred ELM machinery).  Other linear methods (lasso, PLS,
  Bayesian ridge, ...) only if a need appears.
- Quadratic terms off by default (`quadratic: true`); D(D+1)/2 features per
  species (Si D = 90: 4095; GeSn D = 218: 23 871), printed at start-up and
  refused above 10 000 per species.  The idea matches the quadratic SNAP
  extension (recalled as Wood & Thompson, J. Chem. Phys. 148, 241721
  (2018) -- UNVERIFIED).
- CLI: `mlip: {model: linear, form: atom_centred, quadratic: false}`.
- Verification: finite-difference forces and stress, invariances, other
  cell sizes, save / load, CLI, use in gcmc; the ADR-0005 comparison (Si,
  GeSn, ACSF) re-run for the new models only, rows added to its tables.
- The SW data already sit at the noise floor with the linear model, so
  any gain can only show on harder (real DFT) data.

## 6. Sparse Gaussian-process MLIP (GAP type) (Q29, deferred 2026-09-28)

ACSF per atom, squared-exponential kernel, a sparse set of representative
environments, closed-form solve (Bartok et al., Phys. Rev. Lett. 104,
136403 (2010) -- recalled, not re-checked in this session).  Moderate effort; its main value is the predictive
variance, for active learning (choosing structures to add to training).
Decide when real DFT data are at hand.  Note the ELM already offers
random Fourier features (`activation: rff`), a random-feature
approximation of the same Gaussian kernel, without the variance.

## 7. Ensemble ELM (Q36, agreed 2026-09-28)

*Implemented as ADR-0033 (0.2.0a23): mean as the force field, spread as
the uncertainty; 5 members by default; one npz; sigF_max in md and
relax logs.*

Several ELMs that differ only in the random seed (W, b), trained on the
same data; the spread of their predictions estimates the model
uncertainty.  Cheap (one linear solve per member, no retraining of a
network), and useful for active learning: pick the structures with the
largest spread for the next DFT batch.  Open: number of members; whether
the engine reports the spread (per atom / per structure) in md and relax
logs; storage (one file with all members).

## 8. Online sequential ELM (OS-ELM) (Q36, agreed 2026-09-28)

Update beta when new structures are added, without re-solving from
scratch (recursive least squares on the normal equations).  Pairs with
item 7 in an active-learning loop.  Open: how the weighting rule and reg
selection (which uses a validation split) carry over to incremental
updates; the atom-centred solver.

Multilayer / hierarchical ELMs (stacked ELM auto-encoders) are not
planned: the chain-rule forces grow costly with every layer and no
evidence of a gain for force fields was found.  Reconsider only if a
hard data set shows that a single hidden layer is not enough (ADR-0013).

## 9. External / user-chosen descriptors for the MLIP (formerly FW-1)

Moved here from docs/future-work.md (recorded 2026-09-25, ADR-0004 /
ADR-0005 discussion).

**Priority (user, 2026-10-14): lowered.**  The atom-centred ACSF MLIPs
are accurate enough on the GeSn data (ADR-0021), so driving the solvers
with an external-descriptor model is not needed for now, although
ver2.1.0 + ridge has the lowest test F error of all models.

**Goal.**  Let the MLIP models use descriptors chosen outside akitsushima --
in particular those of the user's own script `atomic_descriptor_ver2.0.0.py`
(`/Users/yusuke/Claude_Code/atomic_descriptor/`, under development) -- both
for training and when the model drives the solvers as a force field.

**Two candidate routes (to be decided when picked up).**

1. *Plug-in interface.*  A descriptor protocol (per-atom descriptor matrix
   X_i, its Jacobians dX_i/dr_j and cell derivative, and a serialisable
   config stored in the model file, ADR-0004 Q10); an adapter wraps the
   external script's kernels.
2. *Absorb the script.*  Port `atomic_descriptor_ver2.0.0.py` (RDF / ADF /
   ODF, optional CN / composition / dihedral, numba kernels, YAML config,
   superset remapping) into the package next to ACSF.

**Facts established (2026-09-25).**

- The script writes *structure-level* descriptors: the E row is the
  per-atom-averaged descriptor, the F rows its exact per-atom gradients
  (`F_{i,a} = -dD/dr_{i,a}`), the S rows its cell derivative; the CSV is the
  `target,label,weight,...` layout of `load_mlip_csv` (weights E -> N_atoms,
  F -> 1, S -> V).
- Training on that CSV already works (chain rule, ADR-0004 decision 1);
  what is missing is computing the descriptor at inference so that such a
  model can drive relax / md.  The atom-centred model would also need the
  per-atom descriptors and per-pair Jacobians, which the script computes
  internally but does not write out.
- The script validates its gradients against finite differences and checks
  translation invariance; those tests should come along.
- Element ordering must follow the package convention (atomic number).
- Dependencies (numpy, scipy, numba, mpi4py, pyyaml) are already used by
  akitsushima.

## 10. Further linear methods for the tabular MLIP (formerly FW-3)

Moved here from docs/future-work.md (recorded 2026-09-25, ADR-0004).

- **Group LASSO**: keep or drop whole descriptor blocks (RDF_A-B, ADF, ...),
  showing which element pairs / angle types matter.
- **Principal-component regression**: PLS's counterpart that picks
  components without looking at the targets.
- **Huber regression** (iteratively reweighted): robust to outlying
  structures in real DFT data (e.g. poorly converged SCF); its benefit
  cannot show on noise-free labels, so it waits for real data.
  (2026-10-14: that precondition is met.  The GeSn data of ADR-0021 were
  computed with a loose EDIFF of 0.064 eV and unconverged relaxations.
  Whether to start waits for the A1 data below.)

docs/future-work.md is removed.  Its FW-2 (additive per-atom LightGBM
energy model) and FW-4 (force / stress row subsampling for LightGBM) were
dropped with LightGBM (ADR-0012).

## 11. Second-derivative data and constraints (C, recorded 2026-09-28)

Loss terms on second derivatives of the energy, studied at the user's
request.

**What they add, and what is already automatic.**

- **Hessian / force constants** Phi_{ia,jb} = d2E / dr_ia dr_jb (DFT
  finite displacements, phonons).  This is new information per
  structure: the curvature, not only the slope.
  - ELM / QELM: every Hessian element is linear in the output weights
    (beta, gamma), so the closed-form solve remains.  It needs second
    derivatives of the ACSF (d2G / dr dr) and h''(z), neither of which
    is implemented.
  - NN: double back-propagation (create_graph through the force); costly
    but standard.
- **Elastic tensor** C_abcd = (1/V) d2E / d eps_ab d eps_cd.
  - The clamped-ion part is linear in the ELM weights, like the Hessian.
  - The relaxed-ion tensor C - Lambda Phi^+ Lambda^T (the internal
    relaxation term) is not linear in them.  For the ELM it would need an
    iterative (Gauss-Newton) outer loop.
- **Constraints that hold by construction.**  The acoustic sum rule
  (sum_j Phi_{ia,jb} = 0), Hessian symmetry (Phi_{ia,jb} = Phi_{jb,ia}),
  stress symmetry and the rotational (Born-Huang) invariance conditions
  hold exactly for every model here:
  - E depends only on relative positions (ASR).
  - Phi is the second derivative of one scalar (symmetry, by Schwarz).
  - The descriptor is rotation invariant (rotational conditions; at a
    non-equilibrium geometry they involve the forces / stress, which the
    model also supplies consistently).
  As losses they would be zero.  They matter as checks and as filters on
  reference data: DFT finite-difference force constants violate ASR and
  symmetry through numerical noise.  Symmetrising those labels is the
  right place.  They would need losses only for a model that predicts
  the Hessian with a separate head, which none does.

**Open questions:** ACSF second derivatives (cost, memory: N x 3 x N x 3
per structure); which data (phonon Hessians, elastic constants from
DFT); weights of Hessian rows in the ADR-0004 rule.

## Open findings (2026-10-14)

Collected in a review of the backlog with the user (Q1-Q18, 2026-10-14).
Unlike items 1-11, these come from running the package on real data
(ADR-0021, ADR-0022).  Full test suite at the time: 735 passed.

**A1. MLIP collapse under extrapolation (top priority).**
- relax (fixed FIRE, 10 test structures): SW 10/10; atom-centred ELM
  variants 8/10; QELM 7/10; NN 5/10.  The structures that fail most
  are 00010 and 00009.  Their DFT reference frames still carry |P| of
  16-30 kB, so the reference volume itself is off.
- anneal (ADR-0022): atom-centred ELM with `isolated_atom_energy`
  collapses even in 300 K MD; basin hopping drifts to a spurious minimum
  just above the floor.  The training data hold near-equilibrium vacancy
  cells only.
- Plan, in order:
  - (a) Re-run the anneal demo with `isolated_atom_energy` combined with
    a ZBL or Born-Mayer baseline.  The two were never combined.
  - (b) One round of extra training data: rattled, strained and MD
    snapshots of existing cells.  The user computes them with the
    training data's VASP 6.4.2.
  - (c) Ensemble-ELM active learning (item 7), only if (b) is not
    enough.
- Solved when all three hold:
  - relax: >= 9/10 within 5 % of rebuilt DFT volumes.  00006, 00009 and
    00010 are re-relaxed with EDIFFG -0.01 eV/A and |P| < 1 kB.
  - anneal: md_quench 800 -> 300 K with 6 quenches on all 10 test
    structures runs without collapse.  No quench falls below the relax
    energy - 0.05 eV/atom.
  - DFT check: 3 anneal minima are within 10 meV/atom of a VASP single
    point.
  - These thresholds are judgement calls (UNCERTAIN).
- The label noise of the loose EDIFF is measured first:
  - Five training frames are recomputed at EDIFF 1e-6.
  - One frame is also run at 1e-4 and 1e-5.
  - These diagnostic runs use a local VASP 6.6.1.

**A2. External descriptors at inference** -- item 9, priority lowered.

**A3. Tabular NN on the ver2.1.0 tables** -- known limitation
(ADR-0021); not pursued.

**A4. Near-constant descriptor columns.**  *Done: `min_feature_std`
(ADR-0023).*  The z-score floor of 1e-12
lets near-constant columns blow up ELM / QELM / NN; the workaround was
the external reduce_tables.py (std > 1e-4).  To add: a
`min_feature_std` option (default 1e-12, results unchanged) shared by
the linear, ELM / QELM, NN and atom-centred models.  Columns below it
are masked, the mask is stored in the model file and applied to the
gradients.

**A5. Tersoff GeSn** -- Sn parameters are placeholders (Ge lengths
scaled, chi = 1).  The result is a diagonal stress offset of about
-2 GPa and a volume shrinkage of 3-8 %.  Recorded only, since the
GeSn tests did not aim at accuracy.

**A6. Training data quality** -- the GeSn relaxations are unconverged
(no EDIFFG, POTIM 0.01) and use EDIFF 0.064 eV.  This is measured under
A1 before any relabelling is considered.
- Measured (2026-10-15).  Five training frames were recomputed locally
  with VASP 6.6.1 at EDIFF 1e-6 and compared with the old 6.4.2 /
  EDIFF 0.064 labels:
  - Energy: within 0.32 meV/atom.
  - Forces: RMS <= 0.008 eV/A, maximum 0.0225 eV/A.  The maximum is
    just above the 0.02 set beforehand.  The user accepted the old force
    labels as they are (Q22), since the noise is far below the models'
    test F RMSE of 0.06-0.23 eV/A.
  - Stress: the first frames of a relaxation differ by about -0.12 GPa
    on the diagonal.  The last frames differ by up to 0.28 GPa off the
    diagonal and, for run 00013, by +0.54 GPa on it.  The suspected cause
    (UNVERIFIED) is the plane-wave basis, which stays fixed at the
    starting cell during an ISIF 3 relaxation.  This is recorded only,
    until the single-point round-0 data can test it (Q23).
  - EDIFF 1e-4 is the loosest value within 0.01 eV/A of 1e-6 (0.0006
    eV/A), so it is used for the round-0 single points.
- A1 (b), round 0: 120 single points are requested from the user's
  cluster (VASP 6.4.2).  They come from the 40 training runs' last
  frames: rattled (sigma 0.1 A), strained (dV -6 to +6 %, shear 2 %), and
  MLIP 800 K MD frames just before the collapse.  A1 (a) did not help:
  iso, iso + ZBL and iso + BM all passed anneal 0/10, with identical
  numbers.  The collapse happens at Ge-Ge distances of 2.0-2.3 A,
  outside both baselines (r_outer 2.0 A).
- The reference re-relaxations of 00006 / 00009 / 00010 (about 90 h
  locally) also go to the user's cluster (Q24).
- Round 0 results (2026-10-16/17).
  - Data: 120 single points (VASP 6.4.3 on the cluster; 6.4.2 was used
    for the original data).  Reference re-relaxations converged with
    |P| <= 0.13 kB.
  - Rebuilt reference volumes moved by -0.05 % (00006), -4.9 % (00009)
    and -6.8 % (00010).  The old references of 00009 and 00010 were
    wrong.
  - The old model on the round-0 cells: the pre-collapse MD frames are
    off by -181 meV/atom and 2.05 eV/A.  Rattled cells are off by
    5 meV/atom and 0.78 eV/A.
  - Retrained model (443 structures): test E 0.96 meV/atom, F 0.072 eV/A.
  - Q11 relax: 10/10 (the old model 9/10 on the new references).
  - Q11 anneal: 10/10 (old model, + ZBL, + BM: 0/10).
  - Q11 DFT check: FAILED.  At three anneal minima the model is 23-35
    meV/atom too deep, and DFT forces of up to 1.8 eV/A remain there.
    In DFT the same cells are still 23-29 meV/atom below the original
    final frames.  At the DFT-relaxed references the model is off by
    -4 to -10 meV/atom.  The original data lack near-equilibrium cells,
    because their VASP relaxations stopped early.
  - Q25 / Q26 (user): no relaxing of the criterion.  Round 1 asks for 80
    more single points from the 40 training runs:
    - the relax-only minimum (anneal cycle 0) of the round-0 model;
    - its lowest anneal minimum.
    Test-derived cells are never trained on.  Q11 is then judged again
    with new anneal minima.
- Round 1 results (2026-10-17).
  - 80 single points: VASP 6.4.3, all complete.
  - The round-0 model on these cells: anneal minima off by -27
    meV/atom, relaxed cells off by -14 meV/atom.
  - Retrained model (523 structures): test E 0.82 meV/atom, F 0.079
    eV/A.
  - Q11 relax: 10/10.  Q11 anneal: 10/10.  The deepest quench below
    the relax-only minimum fell from 34 to 19 meV/atom.
  - Q11 DFT check: 2/3.
    - The three minima are off by -11.4, -6.9 and -8.1 meV/atom.
    - DFT max forces there are 0.42-0.48 eV/A.
    - In DFT the minima lie 34-39 meV/atom below the original final
      frames.
  - At the DFT-relaxed references the model is now off by +0.7 to
    +4.6 meV/atom.
  - Q27 (user): no relaxing of the criterion.  Round 2 asks for 40
    single points: the lowest anneal minimum of the round-1 model per
    training run.  Q11 is then judged again.
- Round 2 results (2026-10-18/19): **A1 SOLVED** (with `ac_elm_iso_r2`;
  the later rounds 3-5 of ADR-0027 did not re-pass the DFT check, which
  turned out to be ELM seed noise; A1 is closed there, ADR-0027
  "Results").
  - Data: 40 single points (VASP 6.4.3).
  - The round-1 model on these cells: off by -3.5 meV/atom on average
    (worst -11.4).
  - Model ac_elm_iso_r2 (563 structures; atom-centred ELM, isolated
    atom energy, the settings of runs/mlip/ac_elm_iso_r2): test E 1.01
    meV/atom, F 0.078 eV/A.
  - Q11 relax: 10/10 (volume ratio 0.964-1.010).
  - Q11 anneal: 10/10.
  - Q11 DFT check: 3/3.  The model is off by -2.2, +1.0 and -3.0
    meV/atom at the minima of 00022 / 00038 / 00046.  DFT max forces
    there are 0.27-0.39 eV/A, and in DFT the minima lie 32-38 meV/atom
    below the original final frames.
  - The round-1 check cells are now off by -0.4 to -2.6 meV/atom, and
    the DFT-relaxed references by +1.4 to +3.6.
  - Use ac_elm_iso_r2 for GeSn vacancy cells.  Its domain is the 63-atom
    vacancy cells near equilibrium, up to the 800 K anneal of this
    test.
  - Was open: the A6 stress question (Q23).  It can now be tested
    against the 240 round-0..2 single points.
- **A6 / Q23 checked (2026-12-04, review Q6 (a) + (b); scripts and logs
  in `example/GeSn/a6_stress/`).  The fixed-basis hypothesis holds:** the
  original ISIF 3 frames carry an isotropic pressure offset that grows
  with the relaxation's volume change from its first frame,
  roughly p_orig - p_fresh ~ +5 GPa x (V - V_first) / V_first, on top of
  a constant ~ -0.12 GPa (EDIFF 0.064 / VASP version, seen on first
  frames).
  - Same geometry, fresh basis, EDIFF 1e-6 (5 frames): first frames
    -0.12 / -0.12 GPa; last frames with dV/V0 +0.0095, +0.014, +0.111:
    +0.01, -0.10, +0.54 GPa; all three diagonal components alike.
  - (a) Same cell, no model: the last frame of each of the 40 training
    runs against its round-0 rattled single point (sigma 0.1 A, fresh
    basis): slope +4.7 +- 0.9 GPa per unit dV/V0, r = +0.62 (intercept
    -2.0 GPa: the rattle's own pressure).  Against the MD-snapshot
    single points the scatter is too large (slope +1.5 +- 2.1).
  - (b) An ELM trained on the 240 fresh-basis single points only (test
    S RMSE 0.44 GPa) on all 405 frames of the 50 runs: the residual
    relative to each run's first frame has slope +8.3 +- 1.3 GPa (last
    frames, n 50, r = +0.67); runs that expanded by 6-20 %: +0.80 GPa
    on average.  A model compressibility error would also give a
    slope, so (b) supports but does not size the effect; (a) does.
  - Size: dV/V0 in the data spans -0.07 to +0.23, so late frames of the
    strongly expanding runs are off by up to ~1 GPa, above the models'
    test S RMSE (0.18 GPa).  No new DFT was needed (review Q6 (c) not
    run).  Any change to the training data (dropping or down-weighting
    the stress rows of late frames, or relabelling) is a separate ADR
    and the user's decision.  Done as ADR-0074 (0.4.0a24): `dataset.stress_frames`, default
    0.02.

**B1. atomic_descriptor test** -- the test
`test_test_suite_numba_cache_is_isolated_from_project_pycache` fails
whenever a plain run has written a numba cache.  It is to check only
that NUMBA_CACHE_DIR is isolated.

**Unchanged:** items 1-8, 10, 11 and the deferred property-CLI work
stay deferred until the user decides.  The property-CLI work is:
- directional E / G / nu
- a BORN reader
- shell model / QEq
- 3rd-order IFC / BTE
- eps(omega)
- target pressure in relax
- in-plane NEMD + ESM
- multi-length NEMD
- md / kappa checkpoints
Also unchanged: GPU (ADR-0016), the dispersion baseline (ADR-0014) and
Tersoff Si kappa (ADR-0003).

## Review 2026-12-04 (grilling with the user, Q1-Q8)

Order of the open items (ranked by what the user's work needs now, then by
cost; no system named, so the fallback order was agreed):

1. ADR-0027 results and the A1 close-out: done the same day (ADR-0027
   "Results": A1 not re-judged, the round-5 ensemble recommended).
2. **A6** stress question (Q23), done the same day (A6 above: the
   hypothesis holds).  Plan was: first from existing data only -- (a)
   the first- / last-frame differences against each relaxation's volume
   change, (b) a model trained on the fresh-basis single points of
   rounds 0-2 against all original frames; new DFT (same geometry, EDIFF
   0.064, fresh basis) only if (a) and (b) are inconclusive, and only on
   the user's word.  Results go into A6 above; a change to the training
   data (stress-row weights) would be its own ADR.
3. Item 1 (MLIP + ESM).
4. Item 5 (atom-centred linear / quadratic MLIP).
5. Items 3, 4, 10, 11 stay in tier C (ADR-0028).

Out of the ranking, kept as records: B1 (belongs to atomic_descriptor),
4b (no classical-force-field use of a dielectric continuum in sight),
items 6, 8, 9 (tier C by ADR-0028).

