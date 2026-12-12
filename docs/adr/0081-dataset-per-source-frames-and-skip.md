---
status: accepted (2026-12-12, 0.4.0a33)
---

# dataset: per-source frames and skip

`dataset.frames` (ADR-0021) is one setting for every run.  The GeSn
training set is going to mix the existing relaxation runs, which keep
every ionic step (`frames: all`), with VASP AIMD runs (64 atoms, NVT,
750 steps of 2 fs) of which only every 10th step after a 0.5 ps (250
step) equilibration should enter: consecutive AIMD steps are nearly
duplicates, and the first steps still carry the start structure.  A
global setting cannot do both, and there was no way to drop the start
of a run.

## Decisions

1. **A source entry may be a mapping.**  `dataset.sources` entries are a
   path (as before) or `{path, frames, skip}`; no other keys.  A plain
   path, and a mapping with only `path`, use the global `frames` and skip
   0: the same runs, structures, split and files as 0.4.0a32 (a test
   compares the two spellings byte for byte; the outputs were also
   compared with the 0.4.0a32 code for four frames / split settings,
   82 files).
2. **`skip` first, then `frames`.**  `skip: N` (integer >= 0, default 0)
   drops the first N ionic steps of each run of that source; `frames`
   (all | last | first_last | stride, the source's own or the global one)
   is applied to the rest, so a stride counts from step N + 1 and keeps
   the run's last step, as the global stride always did.  750 steps with
   `skip: 250, frames: 10` keep steps 251, 261, ..., 741 and 750: 51
   frames.  A skip that leaves no step is an error naming the run.
3. **Step numbers stay true.**  manifest.csv's `step` is the ionic step
   of the run (252nd step = 252), not the position among kept frames.
4. **`stress_frames` measures from the run's first step.**  V_first is
   the volume of step 1 even when it is skipped: VASP fixes the
   plane-wave basis at the run's first cell, so the Pulay offset of
   ADR-0074 grows with the volume change from that cell, kept or not.
   For fixed-cell (NVT) AIMD there is no change and nothing is dropped.
5. **`cross_check` compares every step.**  vasprun.xml and OUTCAR are
   compared over the whole run before any frame is selected, as before.
6. **One run is one run.**  Runs are still found per source (a source
   holding the output file is one run; else each immediate
   sub-directory that holds it), so one AIMD directory is one run of the
   run-level test split and of `mlip val_group: run` (ADR-0079): none of
   its frames can be on both sides.  Discovery is one level deep, so a
   parent of group directories that hold run directories is listed group
   by group.
