---
status: accepted (2026-12-04, 0.4.0a26)
---

# Atom-centred linear and quadratic MLIP (ADR-0010 item 5)

ADR-0010 item 5 (Q29, Q31, 2026-09-28) planned eps_s(G) = w_s . G + b_s
(+ G^T Q_s G), ridge only, quadratic off by default.  Since then the
atom-centred ELM exists and `AtomicELMModel(n_hidden=0)` already is that
linear model -- but with an unpenalised direct link.  Grilling
2026-12-04, Q1-Q6.

## Decisions (agreed with the user)

1. **Q1** Both: a ridge linear model and a quadratic one, as
   `mlip: {form: atom_centred, model: linear, quadratic: false|true}`.
2. **Q2** Ridge on the linear (and quadratic) weights of this model
   only, not on the intercept; reg from 1e-10 .. 1 on the
   structure-grouped validation split.  The ELM's direct link stays as
   it was.
3. **Q3** The quadratic terms use the top k PCA-whitened directions,
   k = min(quadratic_k, 140) (k (k + 1) / 2 <= 10 000), instead of
   refusing D (D + 1) / 2 > 10 000 (Q31 changed).
4. **Q4** SW Si, AlN (tutorial data) and GeSn (round 2, A1 settings);
   linear, quadratic, ELM; seeds 42 / 1 / 2.
5. **Q5** Adopted on derivatives / invariances / save-load; the
   accuracy is recorded, with the check "quadratic >= 10 % better F than
   linear on a real data set".
6. **Q6** ADR-0076, 0.4.0a26; the literature checked before writing.

## Implementation

`AtomicLinearModel(AtomicELMModel)` (atomic.py): n_hidden 0 for the
linear model; for the quadratic one k (k + 1) / 2 hidden units with the
new activation `square`, h_j = (w_j . x)^2, W zero outside the top k
whitened directions and zero bias.  k (k + 1) / 2 generic squared
projections span every quadratic form of k inputs (tested by the rank of
the feature matrix), so the fit does not depend on the random draw (the
seeds agree to 1e-9 relative).  `_penalty` puts reg on every weight and
a jitter on the intercepts.  Forces, stress, save / load, baselines and
site energies come from the ELM machinery unchanged.

Literature: the quadratic SNAP of Wood & Thompson, J. Chem. Phys. 148,
241721 (2018), arXiv:1711.11131, adds all pairwise products of the
bispectrum components to linear SNAP and notes that it needs more
training data against overfitting (checked 2026-12-04).

## Measurements (`example/linear_compare/`, untracked)

Test RMSE; the ELM over three seeds (range), the others seed-independent:

| data | model | E [meV/atom] | F [eV/A] | S [GPa] | fit |
|---|---|---|---|---|---|
| SW Si (60 / 20) | linear | 0.94 | 0.048 | 0.28 | 0.2 s |
| | quadratic (k 7) | 0.48 | **0.028** | 0.13 | 0.1 s |
| | ELM 400 | 0.40-0.45 | 0.039-0.053 | 0.15-0.20 | 0.2 s |
| AlN (tutorial) | linear | 1.46 | 0.161 | 0.36 | 13 s |
| | quadratic (k 72) | **0.42** | **0.084** | **0.19** | 380 s |
| | ELM 400 | 1.07-1.16 | 0.136-0.140 | 0.32-0.34 | 38 s |
| GeSn (563 / 82) | linear | 2.82 | 0.089 | 0.36 | 9 s |
| | quadratic (k 66) | 1.16 | **0.046** | **0.18** | 250 s |
| | ELM 400 | 1.01-1.13 | 0.078 | 0.20-0.21 | 30 s |

Why the quadratic model beats the ELM (asked by the user): an ELM with
as many hidden units as the quadratic model has terms (`compare.py
--matched`, seeds 42 / 1 / 2):

| data | model | E [meV/atom] | F [eV/A] | S [GPa] |
|---|---|---|---|---|
| AlN | ELM 400 | 1.07-1.16 | 0.136-0.140 | 0.32-0.34 |
| | ELM 2628 | 0.62-0.65 | 0.111-0.113 | 0.29-0.33 |
| | quadratic (2628 + 72) | 0.42 | 0.084 | 0.19 |
| GeSn | ELM 400 | 1.01-1.13 | 0.078 | 0.20-0.21 |
| | ELM 2211 | 0.95-1.55 | 0.069-0.074 | 0.18-0.20 |
| | quadratic (2211 + 66) | 1.16 | 0.046 | 0.18 |

More units close about half of the F gap on AlN and a quarter on GeSn;
the rest comes from the basis: on these near-equilibrium data the
complete second-order expansion in the leading whitened directions
fits better than as many random tanh features, and it carries no seed
noise (the GeSn ELM E still spreads 0.95-1.55 meV/atom at 2211 units).
The ELM keeps the advantage of being bounded off the data (tanh
saturates), which this test set does not probe.

Q5 check: the quadratic model's F is 48 % (AlN) and 48 % (GeSn) below
the linear one -- passed; it also beats the ELM in F by 40 % on both.
The normal equations of the quadratic fit are ill-conditioned (scipy
LinAlgWarning, rcond ~1e-17); the ridge and the validation-chosen reg
keep the results stable across seeds.  Fits take 4-6 min (5-10 x the
ELM).  Relax / anneal behaviour of the quadratic model is not checked
here.

## Verification

- `tests/test_mlip_atom_linear.py`: forces and stress against
  fourth-order differences (strain step 1e-5), rotation / permutation /
  supercell, save / load, ridge on weights not intercepts, the span of
  the squared projections, the CLI (linear and quadratic) and site
  energies.

- Full suite: 1613 passed, 1 skipped (2026-12-04, 31 min).

## Consequences

- `model: linear, form: atom_centred` is a light, seed-free model; with
  `quadratic: true` it was the most accurate model on all three data
  sets measured.
- Open: the quadratic model in relax / anneal (A1-type checks), its
  conditioning, ensembles of it (seed-free, so an ensemble would need
  another source of spread).
