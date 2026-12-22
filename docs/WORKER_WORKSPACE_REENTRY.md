# Worker scratch storage and nested Rayon work

Factorisation can retain least-squares scratch space per outer Rayon worker
when `reuse_worker_workspaces` is enabled. Nested parallel dense work may
allow Rayon to re-enter another box task on that same worker before the
outer task releases its scratch panel. A blocking mutex then waits for the
suspended outer task and can stall the entire factorisation.

`with_worker_workspace` now tries the cached workspace without blocking. A
contended slot uses a separate temporary workspace for that operation.
Poisoned slots remain errors. This preserves numerical storage and the
allocation-reuse fast path, while allowing nested execution to progress.
The regression test `reused_worker_workspace_allows_nested_entry` exercises
re-entry while the outer workspace is still borrowed.

Older native builds should disable `reuse_worker_workspaces` when using
nested Rayon/dense scheduling. This does not change per-level budgets,
compaction, tiling, raw cache identity or the declared symmetry.

The Python runner must request both Y and Z for general RSRS even if the
underlying operator is algebraically symmetric. Symmetric/Hermitian modes
can use their corresponding single-family convention. This convention is
independent of the FMM backend and of adaptive sample-count selection.
