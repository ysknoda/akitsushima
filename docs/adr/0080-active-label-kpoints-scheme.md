---
status: accepted (2026-12-12, 0.4.0a32)
---

# active label: Monkhorst-Pack KPOINTS

ADR-0037 has `active`'s `vasp_inputs` label stage write a Gamma-centred
KPOINTS with `k_i = ceil(K / L_i)` (`L_i` the lattice-vector lengths,
`kpoint_density: K`).  The labels it produces are added to an existing
training set and fitted together with it, so they must be computed with
exactly the VASP settings of that set.  The GeSn training set
(PBEsol, ENCUT 500, PAW_PBE Ge 05Jan2001 / Sn 08Apr2002) uses
Monkhorst-Pack meshes: 4 x 4 x 4 for the ~11.5-11.8 A cubic 64-atom
cells and 4 x 8 x 8 for the 11.86 x 6.03 x 5.98 A 16-atom cells.  An even
Monkhorst-Pack mesh does not contain Gamma, so a Gamma-centred mesh of
the same size samples different k-points, and the energies of the new
labels would carry a k-sampling offset the old data do not have -- an
error that the fit cannot tell from a physical energy difference.

## Decisions

1. **One mapping, `active.label.kpoints: {scheme, density}`.**
   `scheme: gamma | monkhorst_pack` (case and `-` / `_` ignored),
   `density: K` in A.  No other keys (an explicit `shift` or mesh is not
   offered: the training set is unshifted and the rule below reproduces
   its meshes).
2. **Default unchanged.**  `scheme` defaults to `gamma`.  The older
   `kpoint_density: K` still works and means `{scheme: gamma, density:
   K}`; giving both is an error.  The gamma file is byte-identical to
   0.4.0a31 (the density printed as written, `44.0` or `45`); a test pins
   the literal text and the output was compared with the 0.4.0a31 code
   for 4 densities x 3 cells (KPOINTS, POSCAR, INCAR, make_potcar.sh).
3. **Same mesh rule.**  `k_i = ceil(K / L_i)` for both schemes.  K = 45 A
   gives 4 4 4 for a = 11.5-11.8 A (45 / 11.8 = 3.81, 45 / 11.5 = 3.91;
   a cube below 11.25 A would get 5) and 4 8 8 for 11.86 x 6.03 x 5.98 A
   (3.79, 7.46, 7.53) -- the meshes of the training set (tests).
4. **The training set's file format.**  `monkhorst_pack` writes the 5
   lines of the existing VASP runs:

   ```
   automatic mesh
   0
   Monkhorst-Pack
    4  4  4
    0  0  0
   ```

5. **Recorded.**  Every `label_item` row of the ledger in `vasp_inputs`
   mode carries `kpoints: {scheme, density, mesh}`; `active_config.json`
   holds the normalised `label.kpoints`.

## Not changed (checked)

The rest of the `vasp_inputs` directory is what a plain VASP run gets:
POSCAR (VASP 5, Direct, species in order of first appearance), the INCAR
template copied verbatim, and `make_potcar.sh` that `cat`s the given
POTCAR paths in the POSCAR's species order.  Nothing checks that the
INCAR or the POTCARs are those of the training set (ADR-0026: no settings
check); the user's INCAR and POTCAR paths decide that.  The label is the
last ionic step of `vasprun.xml`, so the INCAR should be a single point
(NSW = 0) for the selected geometry to be the one labelled.
