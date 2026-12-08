---
status: proposed (2026-12-07, 0.4.0a26)
---

# Category-theory plans evaluated: a law suite over every registered potential, symmetry-derived basis counts and declared laws per fit; akitsushima hosts the shared symmetry core

Nine AI-written documents (three each from ChatGPT, Claude and Gemini,
kept outside the repository) propose applying category theory to
atomistic simulation: groupoids for crystal symmetry, functors for
physical quantities, sheaves for divide-and-conquer, monoids for
structural edits.  This record rates every proposal that touches
akitsushima, says which are taken up, and records why the rest are not,
so that they are not re-proposed.  Grilling 2026-12-07, Q1-Q19, all as
recommended.  The same session wrote amaterasu ADR-0023, mizuho
ADR-0052, yamato ADR-0005, ashihara ADR-0019 and tamanoya ADR-0021.
Implementation timing is the user's and is not decided here.

## Premise (Q1)

- **Rewriting a space group adds nothing by itself.**  Writing the
  space group G as a one-object category BG, or a structure as the
  action groupoid G x X (objects = sites, morphisms = operations), gives
  no new information about an ideal crystal and saves no computation:
  Wyckoff orbits (the connected components), site-symmetry groups (the
  isotropy groups) and multiplicities are crystallography already.
- **What can pay** is four levers: L1 local symmetry that survives when
  the global group drops to P1; L2 relations between structures
  (subgroups, orbit splitting, transformation paths); L3 laws used as
  tests and constraints; L4 the method hierarchy (DFT -> tight binding
  -> force field / MLIP) with an explicit statement of what each step
  preserves.
- **Not claimed**: no speed-up of finite-temperature MD (thermal motion
  removes local symmetry); no exact reduction on relaxed or thermally
  disordered structures (equivalence within a tolerance is not
  transitive, so it is not a groupoid).
- **Novelty.**  A literature survey of 2026-12-07 found no published
  application of category theory to the core of DFT, MD or MLIP.  There
  is room; there is also no evidence that it pays.

## Sources

| Code | Document |
|---|---|
| Cl-A | Claude: category theory for atomistic simulation (MLIP, DFT) |
| Cl-F | Claude: category theory for force fields and tight binding |
| Cl-X | Claude: crystal structures as categories |
| Gp-M | ChatGPT: categorical atomistic simulation methodology |
| Gp-P | ChatGPT: research proposal |
| Gm-A | Gemini: design document for a categorical simulation platform |
| Gm-T | Gemini: categorical force field and TB/DFTB design |
| Gm-X | Gemini: representative crystal structures |

Sections are cited as Cl-F C2, Gp-M App. B and so on.

## How the ratings were made (Q2, Q6)

- **Seven axes, three levels (L/M/H)**, as in amaterasu ADR-0012:
  difficulty (Dif), expected effect (Eff), academic impact (Imp),
  novelty (Nov), risk (Rsk), verifiability (Ver), reuse of existing code
  (Reu).  Dif and Rsk: H is bad.  Ver here means: checkable against an
  analytic potential (pair, SW) or by finite differences.
- **No weighted sum.**  Conflicts with an ADR -> verifiable? ->
  (Eff + Imp) / Dif -> risk breaks ties.
- **Groups**: A = already decided (rated for comparison, not
  re-decided); B = practical track; C = research track; rejected, each
  with a re-evaluation trigger.
- **Every adopted item states five things**: the morphisms or laws it
  uses, a baseline, a numeric metric, an ablation (the same run without
  the categorical part) and a stop criterion.
- Novelty is judged from the survey above; (U) marks a judgement under
  90 % confidence.

## Ratings

### A -- already decided

| ID | Idea (source) | Dif | Eff | Imp | Nov | Rsk | Ver | Reu | Verdict |
|---|---|---|---|---|---|---|---|---|---|
| A1 | Site-symmetry groups and orbits to cut phonon displacements and strains (Cl-A A1, Gp-M §3.2) | M | M | L | L | L | H | H | decided, ADR-0040 |
| A2 | Delta learning on a physical baseline as one step of the method hierarchy (Cl-A A2, Gm-A §3.3) | M | M | L | L | L | H | H | decided, ADR-0014 / ADR-0075 |
| A3 | Transition states and rates (the rate half of Cl-F C4) | M | M | L | L | L | H | H | decided, ADR-0062..0067 |

### B -- practical track

| ID | Idea (source) | Dif | Eff | Imp | Nov | Rsk | Ver | Reu | Verdict |
|---|---|---|---|---|---|---|---|---|---|
| a1 | Law suite over every registered potential; detailed balance for GCMC and anneal (Gp-M App. B, Cl-F §3.2, the additivity test of Cl-F C3) | L-M | M | L | L | L | H | H | **adopt, P1** |
| a2 | Basis-function counts derived by orbit counting and checked against the implementation (Cl-F C2) | M | L-M | L | L-M (U) | L | H | M | **adopt, P2** |
| a3 | Each fit declares which laws hold exactly and which approximately (Cl-F §6 hierarchy, Cl-A §3.2) | L | L-M | L | L | L | H | H | **adopt, P3** |

### C -- research track

| ID | Idea (source) | Dif | Eff | Imp | Nov | Rsk | Ver | Reu | Verdict |
|---|---|---|---|---|---|---|---|---|---|
| a4 | Active learning skips candidates whose local-environment classes the training set already has (Cl-A A1 local-symmetry classes, Gp-M §4) | M | M (U) | M | M (U) | M | H | M | **adopt, research first** |
| R4 | Sheaf-structured MLIP for long-range interactions and charge equilibration (Cl-A A3) | H | M | M | M (U) | H | M | L | hold |
| R7 | Atom-type refinement poset with Kan extension for parameter inheritance (Cl-F C1) | M | M (U) | M | M (U) | M | H | M | hold |
| R8 | Design space of many-body aggregation by commutative monoids (Cl-F C5) | M | L | L | L | M | H | M | hold |
| R5 | Bond-order potentials derived from the path category and moment expansion (Cl-F P1) | H | M | H | M (U) | H | M | L | hold: needs amaterasu's tight-binding theory |
| SQE | Extensivity as a strong monoidal functor; split-charge equilibration (Cl-F C3) | -- | -- | -- | -- | -- | -- | -- | hold: no charge-equilibration model here; the additivity test itself joins a1 |

### Rejected

| ID | Idea (source) | Reason |
|---|---|---|
| X-cocycle | 1-cocycle condition for Delta learning, Delta(x->y) + Delta(y->z) = Delta(x->z) (Cl-A A2) | Holds automatically for every model that predicts absolute energies, which all of akitsushima's Delta models do (ADR-0014, ADR-0075); a test of it checks nothing |
| X-proj | Hard projection of forces onto the fixed subspace of the site-symmetry group (Cl-A A1) | For an exactly invariant potential on an exactly symmetric structure the forces are already in that subspace; on an approximately symmetric one, projecting removes real forces and changes the physics |
| X-catmlip | An MLIP built from morphism features, evaluated on representative atoms only (Gp-P §4 CAS-P, Gm-A §3.1) | Equivariant message passing in categorical words; it adds no computational content beyond the invariance existing architectures already enforce, and representative-only evaluation is X2 |
| X2 | Exact quotient reduction (Gm-A §3.1, §6) | Exact only on reference structures; on relaxed ones the equivalence has a tolerance and is not transitive |
| X3 | An in-house reverse-derivative category (Cl-A §2.5) | Analytic derivatives checked by finite differences, and torch autograd, already exist |
| X4 | Displacements and strains as natural transformations (Gm-A §3.1, Gm-T §3.1(2)) | They are coordinates of a symmetry-invariant subspace, not natural transformations; no commutative diagram is defined |
| X6 | Force-field / tight-binding coupling as a pushout that "guarantees" consistency (Gm-T §4) | No computational content beyond subtractive ONIOM |
| X-kmc | Event catalogue for kinetic Monte Carlo from a reaction category (the catalogue half of Cl-F C4) | akitsushima has no KMC engine |
| X-cg | Coarse-graining monoid and commuting coarse-grained force fields (Cl-A A5, Cl-F C6) | akitsushima has no coarse-grained model |

## Decisions

1. **P1 -- a1, the law suite (K4).**
   - *Laws.*  For every potential in `fitting/registry.py`: energy
     invariant and forces equivariant under translation, rotation,
     permutation of like atoms, re-wrapping of periodic images and a
     unimodular change of the cell basis -- each as identity, inverse
     and composition of two operations; stress transforms as a rank-2
     tensor; forces and stress equal finite-difference derivatives of
     the energy; energy and forces continuous at the cutoff; two
     fragments farther apart than the cutoff give
     E(A + B) = E(A) + E(B) (long-range Coulomb and ESM terms are
     exempt and are checked against their analytic interaction
     instead).  For the Metropolis moves of GCMC (`solvers/gcmc.py`)
     and anneal (`solvers/global_opt.py`): detailed balance,
     pi(x) P(x->y) = pi(y) P(y->x), evaluated exactly on a small
     discrete system.
   - *Baseline.*  The existing per-potential tests.  A keyword count
     over `tests/` on 2026-12-07 found finite differences in 32 files,
     translation in 18, rotation in 15, permutation in 10, additivity in
     7, continuity at the cutoff in 1 and detailed balance in none (a
     guide, not an audit).
   - *Metric.*  Violations found, per law and per potential; wall time
     added to the full suite (1613 tests, 31 min on 2026-12-04).
   - *Ablation.*  The existing tests alone: what a1 finds that they do
     not.
   - *Stop.*  If a1 adds more than 10 % to the full suite's wall time,
     the expensive laws move behind a pytest marker rather than being
     dropped.
2. **P2 -- a2, basis counts (K5).**
   - *Laws.*  The number of linearly independent basis functions of the
     linear and quadratic atom-centred models (ADR-0076) and of MTP
     (ADR-0038) equals the number of orbits of the species-labelled
     neighbour patterns under the model's symmetry (permutation of like
     species, rotation); equivalently, the numerical rank of the
     descriptor matrix on generic configurations.
   - *Baseline.*  The feature count each model declares.
   - *Metric.*  Counted orbits, numerical rank and declared count agree.
   - *Ablation.*  Counting without the species permutation shows which
     equalities come from symmetry.
   - *Stop.*  A model whose count cannot be derived (random ELM
     features) is excluded and says so; no count is guessed.
3. **P3 -- a3, declared laws per fit (K8).**
   - *Laws.*  Every fit report lists each a1 law as exact,
     approximate or not applicable, next to a1's result; for Delta
     models it also names which interaction sits in the baseline and
     which in the learned part.
   - *Baseline.*  Today's fit reports, which declare nothing.
   - *Metric.*  Laws declared exact that a1 finds violated: must be 0.
   - *Ablation.*  A report without declarations, where a failing exact
     law cannot be told from an expected approximate one.
   - *Stop.*  If the declarations cannot be generated from the model's
     own metadata and would have to be written by hand per fit, the
     item stops at a per-model table in the documentation.
4. **Research -- a4, local-environment classes in active learning
   (K3).**
   - *Morphisms.*  Atomic environments are clustered by descriptor
     within a tolerance into local-symmetry classes; each class has a
     representative, and morphisms run only between a member and its
     representative, because equivalence within a tolerance is not
     transitive.  A candidate whose multiset of classes the training set
     already covers is not sent for labelling.
   - *Baseline.*  ADR-0037's loop: ensemble-uncertainty selection and
     random selection, with the SW potential as the synthetic oracle.
   - *Metric.*  Oracle calls needed to reach the same validation force
     error.
   - *Ablation.*  The same loop without the class filter.
   - *Stop.*  No reduction beyond the spread over five seeds.
5. **akitsushima hosts the shared symmetry core (Q10).**  The reference
   implementation of K1 (structures as G-sets: Wyckoff orbits,
   site-symmetry groups, multiplicities, identity keys), K2 (the
   subgroup category: t- and k-subgroups, index, orbit splitting by
   double cosets, transformation paths as spans), K3 (local-symmetry
   classes), K4 (the law suite of decision 1) and K5 (pattern counts of
   decision 2) lives here, behind the `symmetry` extra (spglib, as in
   ADR-0040).  Other packages copy it and prove the copy with the
   conformance fixtures, as amaterasu already does for the solver port
   (amaterasu ADR-0013).  A shared package is considered only if three
   or more copies start to diverge.
   - spglib gives operations, not group-subgroup relations, so K2 is
     written here: t-subgroups by enumerating subgroups of the factor
     group G/T (order at most 48), k-subgroups by enumerating
     superlattices; the double-coset count |H\G/G_x| is taken in the
     finite factor group G/T_H.
   - K3 clusters first and keeps morphisms to representatives only
     (decision 4).
6. **Conformance fixtures (Q11).**  Generated here, written as JSON to
   `tests/data/` with the spglib version, and copied by every package
   that ports the core.  All values below were computed with spglib
   2.7.0 on 2026-12-07.
   - *K1*: ten structures -- SC 221, FCC 225, BCC 229 (one orbit each,
     site symmetry m-3m, 1 atom in the primitive cell); HCP 194 (2c,
     -6m2, 2 atoms); diamond 227 (8a, -43m, 2); zinc blende 216 (4a and
     4c, -43m, 2); wurtzite 186 (two 2b orbits, 3m., 4); graphite 194
     (2b and 2c, both -6m2, 4); lonsdaleite 194 (4f, 3m., 4); AA
     graphene 191 (2c, -6m2, 2).  The lattice parameters are
     placeholders chosen to avoid accidental symmetry; the results do
     not depend on them.
   - *K2*: diamond 227 -> zinc blende 216, a t-subgroup of index 2 (48
     -> 24 operations in the primitive cell); AlB2-type 191 ->
     ZrBeSi-type 194 with c doubled, a k-subgroup of index 2 (in the
     doubled cell the child's 24 operations are a subset of the
     parent's 48); the Bain path, a body-centred tetragonal cell giving
     229 at c/a = 1, 139 at 1.2 and 225 at sqrt(2).
   - *K3*: a Si 2x2x2 conventional cell (64 atoms) with one atom
     removed -- P-43m (215), nine orbits of sizes 1, 3, 3, 4, 4, 12, 12,
     12, 12 (63 atoms), site symmetries -43m, -42.m, .3m and ..m.
   - *K1/K5*: decorations of a tetrahedral cluster.  The regular fcc
     tetrahedron (vertex group of order 24): 16 binary decorations in 5
     orbits, 81 ternary in 15.  The irregular bcc tetrahedron (four
     edges sqrt(3) a / 2, two edges a; vertex group of order 8): 6
     binary orbits, the 2:2 composition splitting into orbits of size 2
     and 4, and 21 ternary orbits.
7. **Dependencies (Q18).**  a1 and a3 depend on nothing outside this
   package.  The core of decision 5, its fixtures and a2 come next; the
   packages that copy the core (tamanoya, yamato, mizuho) wait for them.
   a4 waits for K3.

## Stage 1: symmetry core, fixtures and a2 (2026-12-07)

Decisions 5, 6 and 2 implemented; decisions 1, 3 and 4 not started.

- **Where.**  `akitsushima/symmetry/`, one module per part so that a
  package can copy only what it needs: `gset.py` (K1), `subgroups.py`
  (K2), `local.py` (K3), `patterns.py` (K5), `basis_counts.py` (a2),
  `fixtures.py` (decision 6).  It builds on `solvers/symmetry.py`
  (`require_spglib`, the atom mapping of ADR-0040/0041).  Only K1, the
  spglib-facing helpers of K2 (`space_group_of_ops`,
  `transformation_span`) and the fixture generator need spglib; the
  package imports without it (tested).
- **K1.**  The operations of G / T_cell, the atom permutations, the
  orbits as connected components, |G_x| as the stabiliser's size.  Laws:
  orbits partition the atoms; size x |G_x| = n_ops in any cell; and
  n_o x |G_x| = |P| in the primitive cell.  A cell whose lattice does
  not carry the whole point group (fcc as a bct cell: 32 of 96
  operations) is flagged `complete = False`.  Two keys:
  `wyckoff_key` (number, (species, letter)) is setting dependent;
  `identity_key` (number, (species, n_o, |G_x|)) is not -- an origin
  shift of zinc blende exchanges the letters a / c but keeps it.
- **K2.**  `FactorGroup` (operations modulo a lattice, closure checked,
  multiplication table).  t-subgroups: every subgroup of G / T by joins
  of cyclic subgroups (98 for m-3m).  k-subgroups: Hermite normal forms
  of determinant n (counts 1, 7, 13, 35, 31, 91, 57, 155 for n = 1..8,
  the number of sublattices of Z^3), those invariant under the point
  group, and the complements of T / T' in G / T' (one translation coset
  chosen per generator, then closed).  Wyckoff splitting from the
  permutations of H, checked against |H\G/G_x| counted in the finite
  factor group.  Space-group types of subgroups come from spglib and
  need the lattice (without it spglib misnamed some k-subgroups of
  Im-3m).  Checks against International Tables: maximal t-subgroups of
  Fd-3m are 203, 210, 216, 3 x 141, 4 x 166; of P6_3mc, 173, 156, 159,
  3 x 36; the index-2 k-subgroups of Im-3m are 221-224, of P6/mmm with
  c doubled 191-194 (two each), of Pm-3m with the F sublattice 225, 226.
- **K3.**  Leader clustering in atom order: a descriptor screen, then an
  explicit isometry (frame of two neighbours, both handednesses,
  Procrustes refinement) to the representative only.  The morphism is
  stored; members are never compared with each other.  Laws tested on
  the Si vacancy cell: every Wyckoff orbit lies in one class; classes
  refine as the radius grows (2, 3, 4, 6, 7, 9 classes at 2.5, 4, 5,
  6, 7, 8 A);
  from 8 A on, at tol 1e-4..1e-9 A, the classes are the nine orbits;
  composed morphisms Q_j^T Q_i map member onto member on this ideal
  structure; the local automorphism group's order is a multiple of
  |G_x| and does not grow with the radius.  A copy rattled by 1e-3 A is
  P1 for spglib at symprec 1e-5, and its classes at tol 2e-2 A are the
  nine ideal orbits (the L1 recovery the framework hoped for, on one
  case).
- **Fixtures** (`tests/data/symmetry_conformance/`, six JSON files,
  spglib 2.7.0).  Every value of decision 6 is reproduced; the files add
  the operations of the K2 cases (so a copy can test its group algebra
  without spglib), the k-subgroup census of index 2-4, the Bain span in
  the primitive cell (48 / 16 / 48, both legs index 3), the K3 classes
  per radius and the tamanoya t1 descriptors.  The tests check the files
  against the numbers of decision 6 typed in by hand, and that
  `python -m akitsushima.symmetry.fixtures` regenerates them byte for
  byte.
- **a2 (decision 2).**  Orbit count (S per radial function; S (S + 1) / 2
  species pairs per independent angular function, Burnside on the swap
  of the two neighbours; the angular functions of one (eta, G4-or-G5)
  group counted as the exact rank of (1 + lambda x)^zeta over the
  monomials x^n) against the declared width and the numerical rank on
  30 random cells of 12 atoms (columns normalised; the singular values
  drop from >= 3e-6 to <= 1e-16 at the cut):

  | grid | declared | orbit count | rank | ablation (no swap) |
  |---|---|---|---|---|
  | Si SW template (9 G2, G5 zeta 1, 2, 4) | 21 | 19 | 19 | 19 |
  | GeSn template (8 G2, same G5) | 52 | 46 | 46 per species | 56 |
  | test grid (Al, N; G5 zeta 1, 2) | 16 | 13 | 13 | 16 |
  | Al, Ga, N; G4 and G5 with zeta 1.5 | 96 | 84 | 84 | 120 |

  The orbit count equals the rank in every case; the declared width does
  not.  **Finding:** zeta {1, 2, 4} x lambda +-1 spans only the
  polynomials of degree <= 4 in cos theta, so each (eta, species pair)
  block of the templates' G5 has one exact linear dependency (6 of the
  GeSn template's 52 columns per atom).  The moment kernel of ADR-0038
  already computes exactly the 5 independent contractions D_0..D_4; it
  is the grid that declares 6.  Whitening keeps the dependent
  directions with eps (ADR-0013), so fits are unaffected; changing the
  template grid would change every model file and is left to the user.
  Moment tensors: the stored components of rank n are the orbits of
  {x, y, z}^n under S_n, (n + 1)(n + 2) / 2, and each weight is its
  orbit size (checked to rank 8; ablation 3^n).  Quadratic model: the
  k (k + 1) / 2 squared projections have that rank (k = 7: 28; ablation
  49).  The ELM's random units are excluded (stop condition).

## a2 addendum: the G5 template grid (2026-12-07)

Grilling Q1-Q12 (2026-12-07) on the a2 finding:

- **Q1** The redundancy is in the parameter grid, not in Behler's G5:
  with integer zeta the functions (1 + lambda cos)^zeta of one eta span
  at most max(zeta) + 1 dimensions, and zeta 1 and 2 with both lambdas
  always give G(1,+) - G(1,-) = G(2,+) - G(2,-) (= 2 D_1).  No angular
  information is missing.  The same holds for G4.
- **Q2 / Q4 / Q11** Decide by measurement: three arms per eta, zeta
  {1, 2, 4} x +-1, the same minus (1, -1) (5 columns, built from the
  explicit term list), zeta {1, 3, 5} x +-1 (6 columns, rank 6); SW Si
  (the Si template, 60 / 20 structures) and GeSn (ADR-0076 settings,
  563 / 82); linear, quadratic, ELM 400 (seeds 42 / 1 / 2).  Adopt
  {1, 3, 5} if F is not worse (within the seed spread) and G5 time
  <= 1.3x.
- **Q3 / Q8** Only new configurations change: model files keep their
  descriptor; the tests keep their grids; numbers measured before are
  6-column {1, 2, 4} numbers.
- **Q5** `mlip` prints one note when a configured ACSF has exactly
  dependent angular columns (`ACSF.angular_rank`).
- **Q6 / Q7 / Q10** G4 too; the README G4 example zeta {1, 2} (rank 3 of
  4) becomes {1, 3} (4 of 4); templates zeta {1, 2, 4} become {1, 3, 5}.
  Rank of candidate grids (`angular_span_rank`): {1,2,4} 5, {1,3,4} 5,
  {1,2,5} 5, {1,3,5} 6, {1,4,6} 6, {2,4,6} 6 (of 6); {1,2} 3, {1,3} 4
  (of 4).

Test F RMSE [eV/A] (ELM: range over seeds; the others seed-free):

| data | model | {1,2,4} | minus (1,-1) | {1,3,5} |
|---|---|---|---|---|
| SW Si | linear | 0.00332 | 0.00332 | 0.00256 |
| | quadratic | 0.00164 | 0.00161 | 0.00129 |
| | ELM | 0.0034-0.0049 | 0.0025-0.0076 | 0.0033-0.0073 |
| GeSn | linear | 0.0890 | 0.0890 | 0.0902 |
| | quadratic | 0.0459 | 0.0460 | 0.0432 |
| | ELM | 0.0775-0.0779 | 0.0759-0.0795 | 0.0763-0.0780 |

GeSn E [meV/atom]: linear 2.82 / 2.82 / 2.37, quadratic 1.16 / 1.16 /
1.18, ELM 1.01-1.13 / 0.95-1.17 / 0.82-0.97.  Condition number of the
standardised training descriptors: SW Si 5.6e15 / 2.8e5 / 3.3e6, GeSn
1.7e16 / 8.9e4 / 4.7e5.  G5-only descriptor + Jacobian time over the
training set (median of 7 interleaved rounds): SW Si 0.061 / 0.064 /
0.068 s, GeSn 1.14 / 1.09 / 1.32 s ({1,3,5} 1.16x).

Reading: the dependent column does no harm (linear fits agree to 7
digits; ridge absorbs it).  {1, 3, 5} improves 4 of 6 (data, model)
cases, ties the ELMs and is 1.3 % worse in F for the GeSn linear model,
whose E improves 16 %.  The rule taken strictly fails on that one case;
the user adopted {1, 3, 5} anyway (2026-12-07).  Scripts (untracked):
`g5_arms.py` (fits) and `g5_time.py` (clean timing; the first timing
ran alongside a test run and was discarded); 0.4.0a27.

## Decision 1 implemented: the law suite (2026-12-07)

Grilling Q1-Q5 (2026-12-07), all as recommended:

- **Q1** Scope: every force field the solvers accept, not only the nine
  of `fitting/registry.py` -- also the Zhou EAM, Buckingham + Ewald /
  PPPM / ESM, the ZBL pair baseline and the MLIPs (atom-centred ELM,
  QELM, linear, quadratic, ensemble, NN; tabular ELM and linear).
- **Q2** Detailed balance for the GCMC and CFCMC exchange moves only.
  Anneal is not a sampler: `md_quench` has no Metropolis test and
  `basin_hopping` adapts its step to `target_acceptance`, which no
  detailed-balance chain does.
- **Q3** Tests only (`tests/test_laws.py`, `tests/test_laws_mc.py`);
  the parts decision 3 (a3) needs move into the package with a3.
- **Q4** A violation with a small fix is fixed here with its regression
  test; a larger one is recorded and marked xfail (strict).
- **Q5** Implemented right after the grilling.

Laws (`test_laws.py`, 22 force fields x 10 laws): translation,
rotation (F R^T, R S R^T), permutation, re-wrapping by lattice vectors,
a det +1 change of basis (the cells host the cutoff also sheared),
identity / inverse / composition as consecutive calls on one object,
forces and stress against fourth-order differences, continuity at the
cutoff (a jump that does not shrink with the gap), additivity of
fragments beyond the cutoff.  Not applicable (10 cases, each with its
reason): cutoff and additivity for Ewald / PPPM / ESM (checked against
the rock-salt Madelung energy, M = 1.747565, instead), additivity for
the tabular models (E = N f(mean descriptor)), the basis change and the
stress for ESM (z fixed by the electrodes).  Approximate laws, with
their own tolerances: PPPM and ESM (mesh; PPPM forces are mesh forces,
4e-5 eV/A from the derivative of the mesh energy), the NN (torch
float32: E(A + B) - E(A) - E(B) = 9.5e-7 eV, one float32 ulp of 46 eV).

Detailed balance (`test_laws_mc.py`): the random stream is replaced by
a stub that fixes each proposal, and the code's ln acc is read from its
Metropolis test; for each pair of reverse moves ln acc(x->y) -
ln acc(y->x) must equal ln [pi(y) q(y->x) / (pi(x) q(x->y))] (Frenkel &
Smit eq. 5.6.8; ADR-0009 for CFCMC) to 1e-9.  Cavity bias is checked by
the exact forward and reverse fluxes over all multisets of 10 (9
reverse) probes on 3 sites, alone and with the energy-biased deletion.
LJ Ar check of the fixed cavity bias (15 A box, 120 K, mu -0.09 eV, 150
cycles x 4 seeds): <N> 25.91 +- 0.99 uniform, 26.03 +- 0.19 cavity.

Violations found (none by the existing tests -- the ablation):

| # | law | force field / move | found | status |
|---|---|---|---|---|
| 1 | basis change | Ewald (also under Buckingham, MLIP Delta) | reciprocal shells counted as k_cut / \|b_i\|, short of k_cut \|a_i\| / 2 pi on non-orthogonal axes; sheared NaCl (64 ions) 8.7e-5 eV | fixed (`_auto_k_shells`) |
| 2 | rotation | ESM | a cell turned about z (still rectangular, accepted) computed as if a were along x: 1 deg 0.028 eV, 30 deg -0.61 eV (4 ions) | fixed (computed in the frame of a) |
| 3 | cutoff | EAM | with no pair inside r_cut the energy was 0, not sum F(0); Zhou 2004 Al F(0) = -1.7e-5 eV, so E jumped 3.4e-5 eV as a dimer separated | fixed |
| 4 | detailed balance | GCMC energy-biased deletion | deletion carried +ln w_k instead of -ln(n w_k), insertion carried nothing (it needs +ln(n w_new) of the reverse deletion) | fixed |
| 5 | detailed balance | GCMC cavity-biased insertion | lowest-energy probe taken but corrected as a w / Z draw, no reverse Rosenbluth weight: forward flux 27 % too high (3.18e-4 vs 2.50e-4) | fixed on request: Rosenbluth insertion (probe drawn with w / W, correction in logs) and deletion with + ln(n w_old / W_old) over n - 1 fresh probes |

Finding 1 on hexagonal cells (estimate, not measured): the shells reach
k_cut sin 60 deg, so the reciprocal residue was about accuracy^0.75 (1e-6
relative at the default 1e-8) for wurtzite cells.

Metric and stop: 224 law cases pass, 10 not applicable; the two files
take about 60 s (the cavity fluxes 40 s), under 4 % of the full suite
-- under the 10 %
that would move them behind a marker.  0.4.0a28.

## Decision 3 implemented: declared laws per fit (2026-12-07)

Grilling Q1-Q12 (2026-12-07), all as recommended:

- **Q1** Reports: `fit` (`fitted_potential.json`) and `mlip`
  (`mlip_summary.json`), each under a `laws` key and as a printed
  table.  Not `active`: its rounds train through the same model code,
  and a block per round would only repeat itself in the ledger.
- **Q2** Declarations come from metadata: a static `law_traits` per
  model class (`curved`: an MLIP, shorter difference steps; `float32`:
  the torch models; `extensive: False`: the tabular models), overridden
  by the run's Coulomb method (Ewald exact; PPPM and ESM approximate, a
  mesh) and an ELM's `use_float32`.  Not by measurement: a declaration
  read off the result could never be violated.
- **Q3** The fitted force field is checked at the end of the fit, on by
  default, off with `check_laws: false` / `--no-check-laws` (Q11).
- **Q4** The laws live in `akitsushima/symmetry/laws.py` (K4 of
  decision 5), numpy only: importing it needs no spglib (checked with
  `spglib` blocked in `sys.modules`).
- **Q5** A Delta model names its baseline (term types, r_inner /
  r_outer, fixed charges, sigma_q and the run's Coulomb method) and its
  learned part (descriptor, r_cut, species, width), from
  `physics_config` and `descriptor_config`.  No split by distance: the
  baseline and the learned part overlap, so "who owns r" has no answer.
- **Q6** A law declared exact that fails: WARNING, the model is saved,
  `violated_exact` lists it and the command exits with status 2.  An
  approximate law outside its tolerance is listed in
  `violated_approximate` with a WARNING only.
- **Q7** Each declaration carries its tolerance: exact laws the
  double-precision values of the a1 suite, approximate ones their own
  (mesh; float32 2e-6 eV per atom, the a1 measurement being 9.5e-7 eV
  on 46 eV).
- **Q8** The check runs on the training structure with the fewest atoms,
  repeated until it and its sheared copy (`SHEAR`) host the largest
  cutoff (`host_cell`: the sheared width along a2 grows only when a1
  and a2 are both repeated); forces by differences on 3 atoms chosen
  by a fixed seed, stress on all nine strain components; additivity on
  two 5-atom fragments cut from it; cutoff continuity for every species
  pair at every cutoff (descriptor r_cut and baseline r_outer).
- **Q9** Detailed balance is a law of the samplers, not of a force
  field: it stays in `tests/test_laws_mc.py`.
- **Q10** `tests/test_laws.py` calls `symmetry.laws`; its 212 law cases
  give the same results as before, plus 22 cases pinning what each
  force field declares (not applicable / approximate).
- **Q12** Implemented right after the grilling; 0.4.0a29.

Measured (`tests/test_laws_report.py`, -s):

| fit | atoms checked | time | result |
|---|---|---|---|
| `fit` LJ (fcc Al, 4 atoms, r_cut 10 A) | 980 | 6.9 s | all 10 exact, pass |
| `mlip` atom-centred QELM + ZBL (SW Si, 8 atoms, r_cut 3.771 A) | 144 | 0.2 s | all 10 exact, pass |

The first `host_cell` grew one axis at a time and repeated a2 for ever
on a cubic cell (the sheared width did not grow); a fit test that opts
out of the minimum-image guard (`small_cell_ok`) then showed exact laws
"violated" by 1e7 of their tolerance.  Fixed before release; the
guard itself refuses such cells in production runs.

Metric: laws declared exact and found violated -- 0 over the 22 force
fields of the a1 suite and the two fits above.  The declarations are
generated, so decision 3's stop criterion (hand-written per fit) did
not apply.  `fit` YAML templates do not list `check_laws` (it defaults
to true); the `mlip` template does.

## Decision 4 stopped: local-environment classes in active learning (2026-12-08)

Grilling Q1-Q12 (2026-12-08), all as recommended:

- Q1 "covered" is a *set* criterion: every atom's class appears somewhere
  in the training set (the multiset of the decision would never hold on
  thermal frames; deviation recorded here).
- Q2 equivalence is K3's isometry within tol, swept over thermal
  amplitudes; Q3 cluster radius = the descriptor's r_cut.
- Q4 an offline replay on the saved ADR-0037 validation frames comes
  first.  Stop if, at every tol, under 5 % of the frames sent to the
  oracle are covered; a tol covering over 95 % is too coarse.
- Q5 covered candidates are dropped without refill (fill-from-failed
  filtered too); Q6 the GeSn set-up of ADR-0037, with a pure-Si control
  in the replay.
- Q7 metric: oracle calls to reach the unfiltered arm's final F RMSE,
  paired over 6 seeds; Q8 `ClassLibrary` in `symmetry/local.py`; Q9 an
  opt-in `active.select.class_filter` only if the replay passes; Q10
  covers time at most 10 % of the round's exploration time; Q11 three
  arms x 6 seeds with current code; Q12 0.4.0a30 either way.

**Implemented.**  `ClassLibrary(radius, tol)`: `add`, `classify`,
`covers`, the leader rule of `local_symmetry_classes` across
structures, numpy only.  Laws (tests/test_symmetry_core.py): a library
built from one cell gives that cell's classes (2.5 and 4 A); the perfect
Si library does not cover the vacancy cell, the vacancy library covers
the perfect cell and a rotated, translated copy, not a relabelled one.
Replay: `benchmarks/a4_replay.py`.

**Replay, GeSn** (`benchmarks/a4_replay.jsonl`; 6 seeds x 5 rounds,
r 5.0 A, uncertainty arms of ADR-0037):

| tol [A] | classes (mean) | sent to oracle and covered | candidates covered | covers s / frame |
|---|---|---|---|---|
| 0.05 | 2231 | 4 / 278 (1.4 %) | 8 / 796 | 0.010 |
| 0.1 | 2219 | 4 / 278 (1.4 %) | 8 / 796 | 0.044 |
| 0.2 | 2119 | 2 / 278 (0.7 %) | 4 / 796 | 0.316 |
| 0.3 | 1215 | 3 / 278 (1.1 %) | 5 / 796 | 0.108 |
| 0.5 | 691 | 21 / 278 (7.6 %) | 28 / 796 | 0.098 |

At 0.5 A, 12 of the 21 are round-0 frames filled from the failed ones
(near the start structure); rounds 1-4 give 9 / 240 (3.8 %).  0.5 A is a
fifth of the Ge-Ge bond and no longer a local-symmetry tolerance.

**Replay, pure Si** (`benchmarks/a4_replay_si.jsonl`; SW Si, library of
20 frames at 300 K, 20 fresh frames per temperature, 64 atoms):

| tol [A] | classes | covered 300 K | 900 K | 1500 K |
|---|---|---|---|---|
| 0.05 | 1280 | 0 / 20 | 0 / 20 | 0 / 20 |
| 0.1 | 1273 | 0 / 20 | 0 / 20 | 0 / 20 |
| 0.2 | 44 | 13 / 20 | 0 / 20 | 0 / 20 |
| 0.3 | 2 | 19 / 20 | 0 / 20 | 0 / 20 |
| 0.5 | 1 | 20 / 20 | 10 / 20 | 0 / 20 |

Near the transition (0.1 A) the isometry search explodes: 1873 s to
build, up to 3077 s to test 20 frames.

**Outcome: stopped (Q4).**  On thermal frames the isometry classes are
either one per atom (nothing covered) or collapse to one or two classes
(only "diamond-like" left, hot frames still not covered); no tolerance
gives a useful in-between partition, and GeSn's random Sn never
collapses.  The live loop was not run and `class_filter` was not added.
`ClassLibrary` stays as part of K3.  Re-evaluate if a descriptor-space
(not isometry) class notion is proposed, or active learning moves to
relaxed / ideal structures where K3's classes are exact.

## Consequences

- akitsushima becomes the package whose symmetry code other packages
  copy, so a change to K1-K5 here is a change to their fixtures.
  Regenerating the fixtures is a deliberate act, recorded in the commit
  that does it.
- The `symmetry` extra stays optional: the law suite of decision 1
  needs no spglib; only K1-K3 and the fixtures do.

## Re-evaluation triggers

- X-cocycle: a model that predicts energy *differences* directly (for
  example between a structure and its edited version).
- SQE: a charge-equilibration model (QEq or similar) being added.
- R5: amaterasu's tight-binding theory existing (amaterasu ADR-0015).
- R4: a4 or the fixed-charge electrostatics MLIP (ADR-0075) showing
  that short-range locality is the limiting error.
- R7: a multi-species classical fit (ADR-0015) failing for lack of
  data on rare type combinations.
- X-kmc, X-cg: a KMC engine or a coarse-grained model being added.
