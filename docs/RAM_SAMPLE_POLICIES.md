# Resident sample workspace policies

Python experiment JSON selects the RAM policy with
`rsrs.ram_workspace_policy`. Native Rust configuration uses
`sampling.ram_workspace_policy`. The default is `compact`.

| Policy | Allocated DOF columns | Rows updated by each batch | Growing prefix |
|---|---|---|---|
| `compact` | Physically discard inactive columns at level boundaries | All loaded rows | Already transformed |
| `full_width` | Keep original-width allocations | All loaded rows | Already transformed |
| `legacy` | Keep original-width allocations | Active prefix only | Replay completed factors onto the newly activated suffix |

Every policy excludes eliminated DOFs logically. These are storage/execution
choices, not changes to the active DOF sets or the native sample-budget rules.
In `legacy`, row replay follows level/batch order and applies ID updates before
LU updates just as in normal execution. Previously transformed prefix rows are
not modified by activation. A failed replay invalidates its mutable suffix;
restart that factorisation attempt from the immutable cache.

Use `execution.sample_handoff="sketches"` for resident workspaces. Stored
sketches are loaded into RAM and deterministic test matrices regenerate in
Rust. The policy leaves the immutable raw cache unchanged. HDF5/LRU mutable
workspaces use their existing storage/activation policy independently.

For timing runs, `execution.factorization_only=true` stops after writing the
factorisation reports and does not assemble the target FMM or run GMRES/error
diagnostics. `execution.profile_memory=true` enables native RSS observations
even when `execution.checkpoint_directory` is null. Repeated benchmarks can
omit final snapshots; a separate baseline can save one with
`checkpoint_frequency="final"`. A final-only snapshot supports resuming after
factorisation, not resuming a partially completed RAM workspace.

The suite writes `level_timing_report.json`, `level_timing.csv`, native
`factorization_report.json`, and legacy-compatible `time_stats.json`.
Planning, raw-cache reads, native-call wall time and final snapshot saving are
separate Python timers. Native reports separate disk I/O, RAM compaction,
prefix activation bookkeeping and mathematical replay. Replay is included in
numerical work; it must not be added to that wall time again. Worker sums can
overlap in parallel and must not be added to wall timers. Per-level RSS is the
observed before/after value; `peak_resident_memory_bytes` is the cumulative
process high-water mark through that level.

Rust callers constructing `SampledFactorizationOptions` explicitly must set
`ram_workspace_policy`; existing Python/native JSON defaults remain compatible.
