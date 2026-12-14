# BIEGrid 5,041-DOF sample-workspace memory benchmark

Date: 2026-12-10

## Configuration

- Matrix: real symmetric BIEGrid, 5,041 DOFs
- Fixed rank: 16
- Sample rows: 602
- Test distribution: deterministic Gaussian, seed `0x5253525350410001`
- Levels: 16x16, 8x8, and 4x4 box grids
- ID: RRQR
- Nullification and extraction: projection with Cholesky regularized least squares
- Rayon threads: 4
- BLAS/OpenMP threads: 1
- Build: Linux release build in `rsrs-refactor-linux-amd64`
- Repetitions: 3 independent processes per configuration
- Peak RSS: `getrusage(RUSAGE_SELF).ru_maxrss`

Cache preparation was performed in a separate process and is excluded from all
factorization measurements. Every run used the same normalized HDF5 cache.

## Results

| Sample workspace | Median factorization time (s) | Median peak RSS (MiB) | Peak sample buffer (MiB) | Time vs. in-memory | RSS vs. in-memory |
|---|---:|---:|---:|---:|---:|
| Full in-memory, consuming provider | 1.987 | 298.68 | 46.31 | baseline | baseline |
| HDF5/LRU, 4 MiB budget | 3.467 | 213.11 | 3.83 | +74.5% | -28.7% |
| HDF5/LRU, 16 MiB budget | 3.204 | 231.56 | 15.90 | +61.2% | -22.5% |
| HDF5/LRU, 64 MiB budget | 1.814 | 244.86 | 46.38 | -8.7% | -18.0% |

The retained factor storage was 13.40 MiB in every run.

## Numerical parity

Every configuration produced identical reported values:

- forward relative L2 error: `9.972252813896e-4`
- inverse-solution norm: `1.172604564663e6`
- inverse-solution sum: `3.789358047099e3`
- executed cycles: 255
- final active DOFs: 256

Thus the memory reduction did not change the factorization result in this
benchmark.

## Interpretation

The 4 MiB setting demonstrates the strongest memory reduction, but repeated
HDF5 reads and evictions increase runtime. The in-memory result now uses the
ownership-transferring provider and therefore no longer retains simultaneous
original-provider and mutable-workspace copies. This reduced its median peak
RSS from the initially measured 346.96 MiB to 298.68 MiB without changing the
numerical result. The 64 MiB LRU setting retains nearly the complete 46 MiB
working sample state, but still benefits from active-column compaction at
level boundaries.

The 64 MiB result being slightly faster is specific to this small cached case;
it should not be assumed for large operators without a separate benchmark.

## Snapshot tiling and HDF5 lookup update

After adding joint-batch snapshot tiling and replacing the linear search for
every gathered/scattered HDF5 column with direct active-to-block-local index
resolution, the benchmark was repeated in fresh processes. Peak RSS below was
measured by a separate parent process using `RUSAGE_CHILDREN`; memory profiling
inside RSRS was deliberately disabled to avoid measurement overhead.

| Sample workspace | Snapshot tile (columns) | Median factorization time (s) | Median peak RSS (MiB) | Time vs. current in-memory | RSS vs. current in-memory |
|---|---:|---:|---:|---:|---:|
| Full in-memory | none | 1.996 | 238.65 | baseline | baseline |
| Full in-memory | 256 | 2.704 | 193.02 | +35.5% | -19.1% |
| Full in-memory | 128 | 2.759 | 190.35 | +38.2% | -20.2% |
| HDF5/LRU, 16 MiB | none | 2.605 | 174.76 | +30.5% | -26.8% |
| HDF5/LRU, 16 MiB | 256 | 3.909 | 133.97 | +95.8% | -43.9% |
| HDF5/LRU, 16 MiB | 128 | 3.991 | 132.31 | +100.0% | -44.6% |
| HDF5/LRU, 4 MiB | none | 2.948 | 158.36 | +47.7% | -33.6% |
| HDF5/LRU, 4 MiB | 256 | 5.689 | 118.51 | +185.0% | -50.3% |
| HDF5/LRU, 4 MiB | 128 | 5.918 | 113.53 | +196.5% | -52.4% |

Every entry is the median of three independent release-build processes with
four Rayon threads and one BLAS/OpenMP thread. All configurations retained
13.40 MiB of factors and produced exactly the same reported numerical result:

- forward relative L2 error: `9.972252813896e-4`;
- inverse-solution norm: `1.172604564663e6`;
- inverse-solution sum: `3.789358047099e3`;
- executed cycles: 255;
- final active DOFs: 256.

For this problem, an untiled 16 MiB LRU is the best balanced policy: it lowers
peak RSS by 26.8% for a 30.5% time penalty. A 256-column tile is preferable to
128 columns when stronger memory control is required; the extra 1--5 MiB saved
by 128 columns does not justify its additional cache revisits. The 4 MiB tiled
settings demonstrate the low-memory extreme, but should not be the default.
