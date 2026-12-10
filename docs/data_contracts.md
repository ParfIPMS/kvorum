# AL package — cross-module contracts

> Internal maintainer note. These are the data/-naming contracts every module in
> this package must agree on. They were pinned during the 2026-06 sync that
> brought the generalized `kvorum` package up to parity with the live
> HEB active-learning implementation. When you add a per-row column, config key,
> or selection field, update it **here and in every consumer** — the columns
> silently drop across the npt/strained merge otherwise.

## Generalization rules (this package is material-agnostic)

- **No hard-coded material names, element lists, or absolute paths in code.**
  Everything material-specific comes from config (`al_config.yaml`).
- wandb / run naming uses the `project_name` argument (default `'mlip'`), never a
  baked-in prefix.
- Directory layout stays parameterized via the existing `*_subdir` arguments
  (`train_subdir`, `built_subdir`, `npt_subdir`, `strained_subdir`, `dft_subdir`,
  `dataset_subdir`).
- The sampler keeps its `calculator_factory` and `assessor_class` injection hooks.
- The DFT phase keeps the generic name `DFT`; QE is one concrete `DFTRunnerBase`.
- **Backward compatible:** every new parameter on an existing public function is
  optional, with a default that reproduces the pre-sync behaviour.

## Per-row uncertainty-DB metadata

`MLPUncertainityAssessor.run` (in `kvorum.assessor`, already current)
writes the uncertainty metrics. The **sampler** then tags each row via
`db.update(row_id, ...)` with provenance the assessor does not know about:

| Column | Type | Written by | Meaning |
|--------|------|-----------|---------|
| `energy_std`, `forces_std`, `forces_max_std`, `forces_max_cv`, `forces_mean_cv` | float | assessor | energy/force uncertainty metrics |
| `stress_std`, `stress_max_std`, `stress_max_cv`, `stress_mean_cv` | float | assessor | stress uncertainty metrics |
| `volume_per_atom`, `is_uncertain` | float / bool | assessor | physicality + grading |
| `source_name` | str | sampler | structure entry `name` (e.g. material/compound label) |
| `ref_volume_per_atom` | float | sampler | equilibrium V/atom of *this* source (per-source physicality) |
| `kpts_str` | str | sampler | k-grid in supercell frame, space-joined e.g. `"4 4 4"` |
| `koffset_str` | str | sampler | grid shift, space-joined e.g. `"0 0 0"` |
| `ecutwfc` | float (opt) | sampler | per-structure plane-wave cutoff (Ry); omitted → global fallback |
| `dft_params` | str (opt) | sampler | JSON of the structure's `dft_params`; opaque to the core, handed to the DFT backend |
| `temperature`, `pressure` | float | sampler | sampling condition |
| `strain_type` | str (opt) | strained sampler | e.g. `"shear_xy_+0.005"`; absent for NPT rows |

CV metrics may be `None` on DBs produced before the assessor learned them — every
consumer must fall back to the absolute-std equivalent when a CV column is missing.

## `selected_ids.json` schema

`run_selection` writes a list of dicts (legacy plain-int lists are still read by
the DFT runner). Each dict:

```json
{"row_id": 17, "source": "npt", "db_path": ".../uncertainty.db",
 "source_name": "MaterialA", "kpts_str": "4 4 4", "koffset_str": "0 0 0",
 "ecutwfc": 110.0}
```

`source` ∈ {`npt`, `strained`}. `db_path` lets the DFT runner pull the atoms from
the right per-source DB. `kpts_str`/`koffset_str`/`ecutwfc` drive per-structure QE
grouping.

## Persistent train/val/test splits

`merger.run_merge` writes, into `dataset/{iter+1}/`:

- `train.xyz`, `val.xyz`, `test.xyz` — the persistent splits, **and**
- `dataset.xyz` — the concatenation, for backward-compatible analysis tooling.

A frame's split is fixed for life:

- `structure_hash(atoms)` — SHA-1 over Z + positions + cell, with atoms reordered
  by `np.lexsort((z, x, y, z))` and rounded to 6 decimals, so it is invariant to
  atom ordering and tiny numerical noise.
- `assign_split(hash, fractions)` — maps the first 8 hex chars to `[0, 1)` and
  buckets by cumulative `train`/`val`/`test` fractions.

The merger reads the previous iteration's `{train,val,test}.xyz` if present; if
only the legacy `dataset.xyz` exists it **bootstraps** by re-hashing every frame
into a split. Duplicate frames (same hash, already in any split) are skipped.

Split fractions come from `training.split` (`{train: .85, val: .10, test: .05}`
default). When `training.split` is absent the merger stays in legacy single-file
mode (only `dataset.xyz`) for full backward compatibility.

## Trainer: persistent splits + warm-start

- `generate_nequip_config`: when `{train,val,test}.xyz` exist, wire
  `train_file_path` / `val_file_path` / `test_file_path` and drop `split_dataset`;
  otherwise keep the legacy single-file `split_dataset.file_path`. Accepts
  `warm_start_ckpt` + `warm_start_lr_scale`: when a ckpt is given, build the model
  with NequIP's `ModelFromCheckpoint` (load weights, **fresh optimizer**, not
  `trainer.ckpt_path` which would resume the whole training state) and scale the
  template LR by `warm_start_lr_scale`.
- `run_training`: accepts `warm_start={'enabled', 'lr_scale'}`. For each seed,
  resolve the previous iteration's `best.ckpt` from
  `train_subdir/{iter-1}/seed{S}/...`; if missing for a seed, that seed cold-starts
  with a warning. wandb run name = `f"{project_name}-seed{S}-iter{N}"` (+`-warmstart`).

## DFT runner: per-structure k-grid grouping + optional CPU pinning

- `DFTRunnerBase.generate_inputs` gains optional
  `metadata: Optional[List[Dict]] = None` — one dict per structure with parsed
  `kpts` (tuple), `koffset` (tuple), `ecutwfc` (float|None).
- `QuantumEspressoRunner.generate_inputs` groups structures by
  `(ecutwfc, kpts, koffset)`, calls `rlx_multi_inp` once per group with that
  group's params (incl. `koffset`), round-robin-distributes groups across
  `parallel_runs`, and consolidates the per-group shells into `run{id}.sh`.
  Falls back to the global `ecutwfc`/`kpts`/`koffset` when `metadata` is None.
- `QuantumEspressoRunner.__init__` gains optional `koffset` and
  `cpu_pin_lists: Optional[List[str]]` (e.g. `['0-21', '22-43']`); when set, each
  `run{id}.sh` exports `I_MPI_PIN=1` + `I_MPI_PIN_PROCESSOR_LIST=<list[id]>`.
  Default `None` → no pinning (portable).
- `run_dft_calculations` builds `metadata` from the selection dicts
  (`kpts_str`/`koffset_str`/`ecutwfc`) and forwards it to `generate_inputs`.
