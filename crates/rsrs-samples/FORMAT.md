# RSRS sample cache format

The canonical schema is versioned by `rsrs_samples::FORMAT_VERSION`. New
sketch-only caches use one `samples.h5` file. The legacy multipart cache remains
readable through the Python and native legacy adapters.

## Root attributes

- `cache_kind = "rsrs_sketch_cache"`
- `format_version` (version 2 for new caches; version 1 remains readable)
- `digest_algorithm = "sha256"`
- `committed_rows`
- `metadata_json`

`metadata_json` records the scalar kind, operator dimension and fingerprint,
Y/Z generator versions and seeds, distributions, row capacity, and whether Z
means transpose or adjoint sampling.

## Datasets

Sketches are appendable, row-oriented datasets:

- `/sketches/y/real`, optionally `/sketches/y/imag`
- `/sketches/z/real`, optionally `/sketches/z/imag`; the entire Z family is
  absent for symmetric or Hermitian Y-only caches

Dense test matrices are deliberately absent. They are regenerated in bounded
row blocks by the canonical Rust generator, which is also exposed to Python.
Recipes may select real Gaussian, unit-variance circular complex Gaussian,
sparse real JL, sparse four-phase complex JL, or SRHT tests. Sparse recipes
record the reciprocal nonzero density. Generator version 1 retains the legacy
independent Bernoulli occupancy exactly. Generator version 2 selects exactly
one nonzero per global column in every complete reciprocal-density row window;
this keeps sampling appendable while preventing empty columns in a window.
Indexed regeneration accepts arbitrary global DOF columns, so it does not
materialize intervening test entries. The default remains real Gaussian for
real operators and circular complex Gaussian `(x + i y) / sqrt(2)` for complex
operators. All recipes are counter based and invariant under batching; SRHT
uses distinct rows of the next-power-of-two padded Hadamard transform.

Append manifests live at:

- `/manifests/first_row`
- `/manifests/rows`
- `/manifests/sha256` with shape `(batches, 4, 32)`

The four digest slots are Y recipe, Y sketch bytes, Z recipe, and Z sketch
bytes. Y-only caches retain the fixed manifest shape and store zero digests in
the two Z slots.
Recipe digests are independent of floating-point `libm` details. Sketch digests
cover canonical little-endian row-major bytes.

## Transaction and validation rules

An append writes and flushes sketch data, appends and flushes its manifest, and
only then advances `committed_rows`. Readers ignore any tail beyond that value.
Quick validation checks metadata and the first and last committed manifests;
full validation checks every manifest. Numerical operator consistency remains
a separate tolerance-based check of `A Omega_y = Y` and the configured
transpose/adjoint relation for Z.

## Mutable factorization workspaces

The raw cache above is immutable and may be shared by multiple experiments.
An out-of-core factorization creates a separate per-run workspace consisting
of a dirty-block overlay and self-contained level checkpoints. Blocks are
identified as Y-test, Y-sketch, Z-test, or Z-sketch together with
tree-independent global column ranges. A
byte-bounded LRU writes dirty evictions only to the overlay. At a level
boundary it flushes the overlay, writes a compact checkpoint containing only
active global columns, atomically publishes that checkpoint, and clears RAM.
The following level reads the transformed checkpoint rather than the raw
cache. The raw cache is never modified.

Production factorization gathers only the columns required by the current
joint batch. By default every batch constructs one immutable compact snapshot.
Setting `sampling.snapshot_tile_columns` partitions independent cycles into
narrower read-only snapshots. The partitioner prefers cycles that touch the
same physical workspace blocks, reducing HDF5/LRU reloads and duplicated
block traffic. The bound is soft: one cycle is never split. All ID tiles are
computed before any ID delta is committed, and all near/LU tiles are computed
before any LU delta is committed, so tiling preserves the historical
joint-batch mathematics. Deltas are scattered in deterministic cycle order
through the LRU.

`sampling.tile_scheduling_policy` selects how those tiles execute.
`parallelism_first` is the default: it materializes and executes as many tiles
in one wave as `sampling.maximum_batch_workspace_gib` permits, exposing all
of their box tasks together to Rayon. `memory_first` keeps one snapshot tile
resident at a time. When the byte ceiling is absent, `parallelism_first`
executes all tiles in one wave. The factorization report records tile counts,
wave counts, maximum concurrent tiles, estimated concurrent snapshot bytes,
and the maximum materialized snapshot width for every batch.

A normal user configuration therefore needs no column count or byte
conversion:

```json
{
  "sampling": {
    "maximum_batch_workspace_gib": 32,
    "tile_scheduling_policy": "parallelism_first"
  }
}
```

If the job size varies between machines or Slurm allocations, use a fraction
instead of a fixed GiB value. The fraction is applied to the memory limit
visible to the process (including a Linux cgroup/Slurm limit), so the same JSON
can be reused on different nodes:

```json
{
  "sampling": {
    "maximum_batch_workspace_fraction": 0.60,
    "tile_scheduling_policy": "parallelism_first"
  }
}
```

This means that up to roughly 60% of the job's available memory may be used by
concurrent snapshot tiles; the remainder is left for factors, BLAS, HDF5, and
the Python process. The fraction must lie in `[0, 1]`. The precedence is
`maximum_batch_workspace_bytes`, then `maximum_batch_workspace_gib`, then
`maximum_batch_workspace_fraction`; if none is set, `parallelism_first` uses
all tiles in one wave (maximum parallelism, with no safety cap).

`snapshot_tile_columns` and `maximum_batch_workspace_bytes` remain advanced
legacy overrides. If the raw-byte and GiB fields are both set, the raw-byte
value takes precedence.

A completed level forms a transaction boundary: dirty blocks are flushed,
the active-column checkpoint is published, and resident blocks are released.
Several factorizations may safely share one raw cache when each uses a distinct
working directory.

The Python native API exposes this path as:

```python
factors = session.factorize_hdf5(
    cache_path,
    quick_validate=True,
    working_directory=run_workspace,
)
```

The default workspace budget and block width come from
`sampling.workspace_memory_bytes` and `sampling.workspace_block_columns` in
the normal RSRS configuration. The Python call accepts
`memory_budget_bytes=` and `block_columns=` overrides. If
`working_directory` is omitted, a temporary workspace is removed after a
successful factorization; an explicit directory preserves the level
checkpoints for inspection.

`memory_budget_bytes` bounds resident cached sample blocks. Temporary compact
batch snapshots and numerical workspaces remain visible in the ordinary
process-memory report. `sampling.reuse_worker_workspaces=true` retains dense
panels in each Rayon worker and is the faster default. Set it to `false` when
lower retained per-thread scratch memory is more important than avoiding
repeated allocations. A raw adjoint-Z cache is conjugated exactly once as its
blocks enter the internal working representation; checkpoints already contain
transpose-form Z state and are not conjugated again.
