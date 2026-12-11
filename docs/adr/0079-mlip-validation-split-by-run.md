---
status: accepted (2026-12-12, 0.4.0a31)
---

# mlip validation split by run

ADR-0021 decision 4 noted that `mlip`'s `val_fraction` splits by frame
(one ionic step = one structure), so on trajectory data its validation
score is optimistic.  It also steers the fit: the ELM / QELM
`reg_search` and `w_init_scale_search` pick on it, and the NN stops
early on it.  On the GeSn data (3,135 VASP runs, 49,847 frames;
`dataset` held 627 runs out as the test set) the frames of one
relaxation or MD run sat on both sides of the train / validation split.

## Decisions

1. **Opt-in, default unchanged.**  `mlip.val_group: run` holds out
   whole runs; absent (or `structure`), the structure-grouped split of
   F17 runs exactly as before (same structures for the same
   `val_fraction` / `val_seed`; a test pins them).
2. **Runs from the `dataset` manifest.**  `mlip.val_manifest` names the
   `manifest.csv` written by `akitsushima dataset`.  Each training
   structure (`struct_idx` = its POSCAR directory) is matched to the row
   with `split == train` and that `struct_idx`; the row's `natoms` must
   equal the structure's.  A missing manifest, a missing column, a
   structure without a row or an atom-count mismatch is an error
   (`attach_runs`, `akitsushima.io`).
3. **Same draw as the test split.**  `val_fraction` is the fraction of
   runs (`max(1, round(n_runs * val_fraction))`, at least one), drawn by
   `csv_io.draw_runs`, the draw `dataset` uses for the test split (moved
   there unchanged; a test compares it with the 0.4.0a30 code).
   `val_stratify: composition` (default) sorts the runs by composition
   and draws one per consecutive group; `none` draws uniformly.  Seeded
   by `val_seed`.  A split leaving no training run (one run, or
   `val_fraction` claiming them all) is an error, not the structure
   split's warn-and-train-on-everything.
4. **Composition over the descriptor's species.**  A run's composition
   is the fraction of each descriptor species (atomic-number order) in
   its structures; structures of one run must agree.  `dataset` instead
   uses the run's own species only, so there pure Ge and pure Sn runs
   both read `(1.0,)` and sort together.  Left as is: changing it would
   move existing test splits.
5. **Atom-centred models only.**  ELM, QELM, NN and the ELM ensemble all
   go through `atomic._prepare`, which takes `val_group` /
   `val_stratify`.  The tabular form (rows, not structure dicts) is
   refused with a clear error; nobody trains it on run data.
6. **`train_only` structures** (active learning, ADR-0037 decision 12)
   need no run, always train, and the run split is drawn over the other
   structures alone, as for the structure split.
7. **Reported.**  The mlip log prints the split (runs and structures on
   each side); `mlip_summary.json` gets `val_split` with the same counts
   (also for the default split of an atom-centred model).

## Usage

```yaml
mlip:
  form:         atom_centred
  val_fraction: 0.2
  val_seed:     0
  val_group:    run
  val_manifest: ../training_set/manifest.csv
  # val_stratify: composition   # composition | none
```

## Not done

* `akitsushima active` keeps the structure split (its added structures
  have no manifest row).
* Validation scores before and after on the GeSn models: the user
  retrains on the supercomputer.
