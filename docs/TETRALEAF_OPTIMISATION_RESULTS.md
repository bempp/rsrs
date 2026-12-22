# RSRS implementation and measured results, 22 December 2026

This implements selected ideas from `RSRS-TETRALEAF-OPTIMISATION.md` in the isolated candidate `target/native/rsrs-tetraleaf-next` (`perf/tetraleaf-inspired`). Existing installations, independent jobs and raw caches are preserved. The production Irene F16wt run has not been upgraded or restarted.

## Changes

- Completed factor levels are optionally written once as immutable typed binary segments. SHA-256/size/layout/type checks precede loading; a durable atomic manifest publishes ordered segments. JSON remains the default and readable. Tests cover corruption, failed publication, legacy snapshots and all four JSON/segments resume combinations while reducing workspace memory.
- Factor applications cache immutable batch boundaries and destination contribution plans. Larger commits can partition contiguous destination storage across the existing application Rayon pool, preserving the original addition order for overlaps. Immutable reads finish before any commits. No unsafe aliasing is used.
- Streamed sketch updates resolve source-column offsets once per update group, outside row tiles. These mappings are scoped to the current compaction generation and are rebuilt afterward. Existing row-window limits, complex conventions, worker least-squares scratch and adaptive dense/backend policies remain.
- The native build is reconciled with the published RLST pin: the unavailable discard-triangle Gram entry point is replaced by its supported triangle-preserving counterpart. The comparison baseline has the identical compatibility adjustment. The selected Gram triangle and numerical operation are unchanged.

Defaults remain double precision, JSON snapshots and serial application commits. New standard-suite execution options are `factor_snapshot_format: json|segments` and `apply_commit_policy: serial|auto|planned`; non-default requests require native capability advertisement. Both storage/scheduling options are excluded from mathematical checkpoint identity. `auto` retains the serial path below 32,768 scalar additions or with one worker; `planned` is a calibration option, not a recommended blanket setting.

## Factorisation measurements

10,201-DOF BIEGrid: identical immutable 1,178-row prefix, rank 16, 12 factorisation workers, mixed dense backend with one inner thread, 4 application workers, 8 MiB batch cap. Two fresh-process repetitions in reversed candidate order. HDF5 uses a 64 MiB cache. Factor time includes handoff, level checkpointing and final export. These builds use the same Rust 1.89 release settings and no explicit target-cpu override; their absolute times should not be compared directly with older native/legacy reports. Both old and new paths have the same published RLST compatibility fix.

| Workspace | Baseline JSON factor s | Candidate JSON factor s | Candidate segments factor s |
|---|---:|---:|---:|
| Resident arrays | 20.691 | 21.292 | 19.262 |
| HDF5 64 MiB | 66.795 | 49.779 | 53.701 |

For the resident case, the errors are 2.7400375301e-4 forward Frobenius and 1.5692466427e-2 inverse residual, identical across all compared runs. Level sample progression is 387/1178/1178 and remaining DOFs 8192/2048/512. These are local ID-rank settings, not certified global accuracy bounds.

The 10,201-point complex regularised Helmholtz sphere uses the selected Tetraleaf point backend, k=2.3 and diagonal shift 5, double precision, circular complex tests, tolerance rank 1e-2 with inherited minimum rank, six-vector sampling, the same 64 MiB cache/8 MiB batch cap and MALLOC_ARENA_MAX=2. The suite generated 498 immutable raw rows, of which 497 are selected; level sample progression is 243/486/497 and active DOFs 6609/1862/216. No samples are regenerated during comparisons.

| Complex HDF5 case | Median factor s | Checkpoints MiB | Final export s | Process peak MiB |
|---|---:|---:|---:|---:|
| Baseline JSON | 102.839 | 553.913 | 0.688 | 407.074 |
| Candidate JSON | 68.719 | 553.913 | 0.729 | 406.324 |
| Candidate segments | 119.749 | 66.598 | 0.013 | 413.027 |

The complex forward/inverse Frobenius estimates are 5.2941076535e-2 and 1.2586993993e-1 for every compared run. Identical rank/sample progression and exact raw-cache hashes are verified. The local tolerance does not bound those global errors.

The indexing candidate using JSON was faster in both repetitions of both disk-backed cases, but timing variance is substantial. The segmented complex runs were slower overall, with storage-read/workspace execution differences already visible before the first factor checkpoint. Do not treat checkpoint size/export improvements as an established improvement to total factorisation time. No stable resident-RAM compute speedup or peak-RSS improvement is established by these measurements.

The robust checkpoint result is retained size and export time: real checkpoints shrink from 406.4 to 55.3 MiB (7.35x); final export decreases from about 0.53-0.64 s to 0.038-0.041 s. Complex checkpoints shrink 8.32x, with final export about 0.013 s. Footprint covers all retained factor manifests/payloads and the final factor, excluding mutable workspaces; it is not a physical disk-write counter. Checkpoint timing includes materialisation/serialization, checksum and durability work.

## Factor applications

Three interleaved fresh-process repetitions, 4 outer workers and one inner dense thread, using the same restored real and complex factors. Public calls include Python/native packing. All 18 forward/inverse/transpose/adjoint panel actions (1, 6, 30 RHS) produce **bitwise-identical outputs** to their restored reference for every serial/auto/planned candidate, across all repetitions.

| Arithmetic | RHS | Baseline forward/inverse ms | Automatic forward/inverse ms |
|---|---:|---:|---:|
| Real double | 1 | 9.276 / 9.333 | 9.388 / 9.542 |
| Real double | 6 | 14.880 / 14.530 | 13.838 / 13.910 |
| Real double | 30 | 37.302 / 40.948 | 36.444 / 35.369 |
| Complex double | 1 | 8.548 / 8.608 | 7.727 / 7.621 |
| Complex double | 6 | 15.392 / 15.278 | 15.122 / 16.212 |
| Complex double | 30 | 53.868 / 49.735 | 48.976 / 44.281 |

Automatic commits retain extra metadata: peak RSS was about 181.5 versus 148.9 MiB for the real factor, and 203.7 versus 186.1 MiB for the complex factor. Serial candidate RSS was close to baseline. Forcing planned commits for every small update was inconsistent and sometimes much slower. Keep serial as default; calibrate auto where throughput matters and memory permits. These thresholds are local-workstation results, not a 64-core calibration.

No new SIMD microkernel is promoted in this change. Existing RLST/Pulp/BLAS/faer paths remain. Additional temporary-buffer retention, prefetch and vector kernels require profiles showing a worthwhile whole-factor benefit and must respect cache/scratch budgets.

## Artifacts and reproduction

- `target/native/tetraleaf-rsrs/optimisation-benchmark-v2/{report.md,measurements.json,cache-check.json}`: real cases.
- `target/native/tetraleaf-rsrs/complex-10k/comparison/`: complex cases and unchanged raw-cache hashes.
- `target/native/tetraleaf-rsrs/application-benchmark/`: all public actions, references and individual timing records.
- `handoff/native/tetraleaf-rsrs-bench.py`: standard runner factorisation comparison, with saved declarative case files.
- `handoff/native/tetraleaf-rsrs-apply-grid.sh` and `tetraleaf-rsrs-apply.py`: application comparison.
- `target/native/rsrs-tetraleaf-next/docs/incremental-checkpoints.md`: format, durability, portability and policy details.
- `target/native/tetraleaf-rsrs/IMPLEMENTATION-STATUS.md`: current source/build/test state.

Reporting limitation: parent HDF5 cache counters include store loads/test regeneration, and not all temporary suffix-replay cache counters are aggregated. Global and row-replay wall times remain meaningful, but subtracting parent I/O counters does not isolate pure numerical CPU time. More detailed raw-source, regeneration and mutable-cache accounting is a follow-up.
