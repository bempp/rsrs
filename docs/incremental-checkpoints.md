# Incremental factor checkpoints

JSON remains the default factor snapshot format. Opt in to immutable binary
segments with `RSRS_CHECKPOINT_FORMAT=segments`. The Python suite exposes the
same option as `execution.factor_snapshot_format: "segments"`; its native
extension must advertise this through `factor_snapshot_formats()`.

At each completed level, only newly completed cycles and diagonal blocks are
serialized. Each payload is fixed-width, little-endian bincode version 1, with
column-major scalar arrays. A content-addressed filename and SHA-256 checksum
identify the immutable payload. The small versioned JSON manifest records the
scalar type, dimension, active indices, segment order and counts. The mutable
sample workspace remains a separate checkpoint generation. Raw sketch caches
and deterministic test-vector recipes are unchanged.

Payload files are flushed and synced before publication. The manifest is
written to a temporary file, synced and atomically renamed; the parent
directory is synced. The existing control checkpoint is published afterward.
An interrupted publication may leave an unreferenced segment. Readers ignore
unreferenced files and reject missing, truncated, incompatible or corrupt
referenced segments. Previous committed manifests remain readable. Temporary
and orphan cleanup is intentionally separate from publication.

Keep the manifest and its sibling `factor-segments` directory together when
moving an experiment. Exporting a factor to another directory writes a complete
portable set there. Exporting into its existing checkpoint directory reuses the
completed segments. Existing JSON snapshots are still automatically recognized;
changing the export format, tile size or memory budget does not change the
mathematical factorization identity. Original JSON factors have no checksums and
retain their established reader behavior.

Snapshots preserve scalar payload bits. As with the existing JSON snapshots,
restoring an LU block uses stored explicit matrices and inverses; applications
can therefore differ from the original packed-LU application by rounding.
Compare equivalent restored paths exactly, and original versus restored
applications to numerical tolerance.

For factor application, `RSRS_EXPERIMENT_APPLY_COMMIT=serial|planned|auto`
selects the serial reference (default) or stable destination-owned commits.
The Python suite exposes this as `execution.apply_commit_policy`. `auto` uses
the planned path for at least 32,768 scalar additions and multiple workers.
Plans are cached on the immutable factor, not in its serialized representation.
All deltas are computed from the common input before committing any writes;
overlapping additions retain their factor order. Small updates retain the
serial path. The factor's dedicated Rayon pool owns the parallel work.

Checkpoint timing includes serialization, checksum computation, file writes and
durability operations. It is not pure device-wait time. Report checkpoint
footprint separately from bytes physically written, and report sample-source
reads separately from mutable workspace I/O. Benchmark both resident and tiled
workspaces and forward/inverse actions with 1, 6 and 30 RHS before changing
defaults or concurrency thresholds.
