---
status: accepted (2026-12-02, 0.4.0a16); S4 of ADR-0062
---

# NEB checkpoint and restart, STOP file and max_walltime

Stage S4 of ADR-0062 (decision 23), following ADR-0031's conventions.
yamatsumi counterparts: `--resume` with the optimiser state restored
(yamatsumi ADR 0012), the `STOP` file and `--max-walltime`.  Not ported,
as agreed (ADR-0062 decision 1): the run manifest that lets `--resume`
inherit flags (yamatsumi ADR 0011) and the per-iteration snapshots.

## Decisions

1. **API.**  `NEBOptimiser.run(checkpoint=None, checkpoint_every=10,
   checkpoint_meta=None)`, as `GeometryOptimiser.run` (ADR-0031 decision
   7); `max_walltime` (hours) is a constructor argument.  The CLI keys
   are `checkpoint` (default `<output_dir>/neb_checkpoint.npz`),
   `checkpoint_every` (10), `restart` (true) and `max_walltime`; the CLI
   goes through `_checkpoint_setup` like `relax`, so `restart: false`
   deletes the checkpoint and an existing one is continued.
2. **Exact state.**  Unlike `relax` (ADR-0031 decision 1), the optimiser
   state is restored exactly: the unwrapped images (endpoints included),
   the `fire_global` velocity, dt, alpha and counter, every per-image
   velocity, dt, alpha and counter, the previous climbing image, whether
   the image climbs at the next step, the images that used the bisection
   tangent, the next step and the byte length of `neb.log`.  No random
   numbers are drawn during the loop (the perturbation is applied when
   the chain is built), so no RNG state is stored.  The neighbour lists
   are rebuilt (their candidate order is canonical, ADR-0031 decision 11).
3. **When it is written.**  At the step boundary after the optimiser move
   and the climbing-image reset: every `checkpoint_every` steps, on the
   last step, and when the run stops; on convergence with the converged
   step as the next step and the log length before that step's row, so a
   restart of a converged run re-checks the same path, stops at once and
   rewrites its outputs.  `max_steps` bounds the total; raising it
   continues a run that ran out of steps.
4. **Stop.**  At each step boundary rank 0 checks for `output_dir/STOP`
   (removed when seen) and for `max_walltime`: elapsed time plus the
   longest step so far beyond the limit (yamatsumi's rule); the decision
   is shared over MPI.  On the last step the wall time is not checked but
   a STOP file is consumed, so it cannot stop the continued run.  The
   run ends unconverged with `stop_reason` `stop_file` or `max_walltime`,
   exit code 2, `POSCAR_CI` and the result files.
5. **Settings a restart must match** (refused otherwise, with the list of
   differences): atom types, `n_images`, a hash of the lattice, both
   endpoints and `fix_atoms`, a hash of the **initial path** as built
   (interpolation, perturbation, seed or explicit images), `optimizer`,
   `k_spring`, `climbing`, and in the CLI the potential hash.  The
   initial-path hash was added during the stage: without it, running the
   same output directory again with another `interpolation` or
   `perturb_images` silently continued the old path.
6. **Behaviour change.**  Running the same `neb` input twice in one
   output directory now continues the first run (a converged one is
   re-checked and rewritten without new steps), as `relax`, `md` and
   `nemd` do; `restart: false` starts afresh.

## Result (2026-12-02, 0.4.0a16)

`tests/test_neb_resume.py`, 7 tests:

- An interruption (an exception in the 23rd force evaluation, checkpoints
  every 4 steps) continued from the checkpoint gives the uninterrupted
  run's images and energies with `np.array_equal`, the same step count
  and a byte-identical `neb.log`, for `fire_global`, `fire` and
  `quickmin`, on the two-barrier line whose climbing image changes (so
  the restored reset state matters).
- A STOP file stops after one step (`stop_file`, exit 2, file removed,
  `POSCAR_CI`); continuing gives the uninterrupted Muller-Brown run bit
  for bit, with `POSCAR_TS` replacing `POSCAR_CI`.
- `max_walltime` 1e-12 h stops after one step; `max_steps` 7 stops at
  7; raising `max_steps` continues to the uninterrupted result; a
  finished run continued again adds no step and gives the same result
  and log.
- Refusals: another `optimizer`, another initial path (perturbation),
  another potential hash; `max_walltime <= 0`.
- CLI: STOP (exit 2), continuation (exit 0), `restart: false` (same
  log as the continued run), another `k_spring` (exit 1, named).

Existing test changed: `test_cli_exit_codes_and_image_options`
(ADR-0064) runs three different inputs in one output directory and now
sets `restart: false`.

Found and fixed during the stage: a converged run's checkpoint first held
the log length after the converged step's row, so continuing a finished
run wrote that row twice; it now holds the length before the row.

Full test suite: 1527 passed, 1 skipped (18 min).
