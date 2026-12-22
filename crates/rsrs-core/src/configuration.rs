//! Typed configuration for the dense-SRS and sampled-RSRS drivers.

use serde::{Deserialize, Serialize};

use crate::{
    regularized_least_squares::RegularizationMode,
    scheduling::{BatchingStrategy, FixedRankSamplingMode},
};

/// Whether a factorization consumes the complete selected sample prefix at
/// every level or applies the smallest safe prefix for each level/cycle.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SampleUse {
    #[default]
    FullCache,
    LevelBudget,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum RankSelection {
    Fixed { rank: usize },
    Tolerance { tolerance: f64 },
    FrobeniusTolerance { tolerance: f64 },
    ToleranceWithMinimumRank { tolerance: f64, minimum_rank: usize },
    ToleranceWithMaximumRank { tolerance: f64, maximum_rank: usize },
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ParentRankPolicy {
    #[default]
    Minimum,
    DoubleMinimum,
    Maximum,
    Average,
    Midpoint,
    Tolerance,
}

/// Scheduling policy used after an independent joint batch has been split
/// into immutable sample-snapshot tiles.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TileSchedulingPolicy {
    /// Keep as many box tasks runnable as the temporary-memory ceiling allows.
    #[default]
    ParallelismFirst,
    /// Keep only one snapshot tile resident at a time.
    MemoryFirst,
}

/// Physical RAM storage and activation policy; sample budgets are independent.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RamWorkspacePolicy {
    /// Eagerly update loaded rows and compact inactive columns at each level.
    #[default]
    Compact,
    /// Eagerly update loaded rows while retaining original-width allocations.
    FullWidth,
    /// Retain original-width allocations; update only the active row prefix.
    /// Newly activated rows replay all completed factors in execution order.
    Legacy,
}

impl Default for RankSelection {
    fn default() -> Self {
        Self::Tolerance { tolerance: 1.0e-6 }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum IdAlgorithm {
    Rrqr,
    Srrqr,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LeastSquaresAlgorithm {
    Lu,
    Cholesky,
    Svd,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NullSpaceAlgorithm {
    Projection,
    Qr,
    Svd,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct RegularizationConfiguration {
    pub mode: RegularizationMode,
    pub relative: f64,
    pub absolute_floor: f64,
}

impl Default for RegularizationConfiguration {
    fn default() -> Self {
        Self {
            mode: RegularizationMode::Scaled,
            relative: 1.0e-16,
            absolute_floor: 0.0,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct NullSpaceConfiguration {
    pub algorithm: NullSpaceAlgorithm,
    pub tolerance: f64,
    /// Used only by the projection method.
    pub projection_solver: LeastSquaresAlgorithm,
    /// Used only by the projection method.
    pub regularization: RegularizationConfiguration,
}

impl Default for NullSpaceConfiguration {
    fn default() -> Self {
        Self {
            algorithm: NullSpaceAlgorithm::Projection,
            tolerance: 1.0e-16,
            projection_solver: LeastSquaresAlgorithm::Lu,
            regularization: RegularizationConfiguration {
                mode: RegularizationMode::Historical,
                relative: 1.0e-16,
                absolute_floor: 0.0,
            },
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ExtractionConfiguration {
    pub solver: LeastSquaresAlgorithm,
    pub regularization: RegularizationConfiguration,
}

impl Default for ExtractionConfiguration {
    fn default() -> Self {
        Self {
            solver: LeastSquaresAlgorithm::Lu,
            regularization: RegularizationConfiguration {
                mode: RegularizationMode::Historical,
                relative: 1.0e-16,
                absolute_floor: 0.0,
            },
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct PivotConfiguration {
    pub method: PivotMethod,
    /// Diagonal shift added before the selected pivot method. Zero leaves the
    /// pivot block unchanged.
    pub shift: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PivotMethod {
    DirectInverse,
    Lu,
    LuHybrid,
}

impl Default for PivotConfiguration {
    fn default() -> Self {
        Self {
            method: PivotMethod::LuHybrid,
            shift: 0.0,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MatrixSymmetry {
    General,
    Symmetric,
    Hermitian,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct TreeConfiguration {
    pub maximum_depth: usize,
    /// `None` preserves the historical default of 50 points per leaf.
    pub leaf_size: Option<usize>,
    pub minimum_level: usize,
}

impl Default for TreeConfiguration {
    fn default() -> Self {
        Self {
            maximum_depth: 16,
            leaf_size: None,
            minimum_level: 1,
        }
    }
}

impl TreeConfiguration {
    pub fn effective_leaf_size(&self) -> usize {
        self.leaf_size.unwrap_or(50)
    }
}

/// A number keeps the additive policy of existing configuration files.
/// A percentage uses the integer arithmetic of legacy tolerance runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum Oversampling {
    Fixed(usize),
    Percentage { legacy_percentage: usize },
}

impl From<usize> for Oversampling {
    fn from(rows: usize) -> Self {
        Self::Fixed(rows)
    }
}

impl Oversampling {
    pub fn budget(self, base: usize, round_fixed_to_five: bool) -> usize {
        let padding = match self {
            Self::Fixed(p) if round_fixed_to_five => crate::scheduling::effective_sample_oversampling(p),
            Self::Fixed(p) => p,
            Self::Percentage { legacy_percentage } => (base / 100).saturating_mul(legacy_percentage),
        };
        base.saturating_add(padding)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SamplingConfiguration {
    pub ram_workspace_policy: RamWorkspacePolicy,
    pub rows: Option<usize>,
    /// Python/Rust shared policy for consuming the selected immutable bundle.
    pub sample_use: SampleUse,
    /// Global floor for the fixed-rank sample budget. If it exceeds the
    /// predicted per-level budget, every cycle uses the same full prefix.
    pub minimum_rows: usize,
    pub oversampling: Oversampling,
    pub diagonal_oversampling: usize,
    pub validate_before_factorization: bool,
    pub fail_if_insufficient: bool,
    /// Historical fixed-rank runs use the smallest safe prefix for each box.
    pub fixed_rank_mode: FixedRankSamplingMode,
    /// Maximum number of bytes retained by the mutable HDF5/LRU sample
    /// workspace. Temporary joint-batch panels are accounted separately in
    /// the factorization report.
    pub workspace_memory_bytes: usize,
    /// Number of active sample columns stored in each mutable workspace block.
    pub workspace_block_columns: usize,
    /// When present, resize the LRU budget at level boundaries to stay within
    /// an overall process-memory target. The fixed `workspace_memory_bytes`
    /// value remains the default and the initial budget.
    pub adaptive_workspace: Option<AdaptiveWorkspaceConfiguration>,
    /// Advanced override for the number of columns materialized in one
    /// immutable batch snapshot tile. Normal configurations should leave this
    /// unset and specify a temporary-memory budget instead.
    pub snapshot_tile_columns: Option<usize>,
    /// Advanced temporary-memory cap in raw bytes. This is retained for legacy
    /// configurations and takes precedence over `maximum_batch_workspace_gib`.
    pub maximum_batch_workspace_bytes: Option<usize>,
    /// Human-readable temporary-memory cap in GiB. RSRS converts this to an
    /// appropriate tile width from the sample rows, scalar size, and number of
    /// sample families. `None` privileges maximum parallelism.
    pub maximum_batch_workspace_gib: Option<f64>,
    /// Fraction of the memory available to this process to use for concurrent
    /// snapshot tiles. This is the preferred portable setting for new jobs.
    /// It is ignored when an explicit byte/GiB cap is supplied.
    pub maximum_batch_workspace_fraction: Option<f64>,
    /// Control whether tiled batches privilege concurrent box work or the
    /// smallest possible resident snapshot set.
    pub tile_scheduling_policy: TileSchedulingPolicy,
    /// Recycle numerical panels and factorizations within each Rayon worker.
    pub reuse_worker_workspaces: bool,
}

impl Default for SamplingConfiguration {
    fn default() -> Self {
        Self {
            ram_workspace_policy: RamWorkspacePolicy::Compact,
            rows: None,
            sample_use: SampleUse::FullCache,
            minimum_rows: 0,
            oversampling: 8.into(),
            diagonal_oversampling: 16,
            validate_before_factorization: true,
            fail_if_insufficient: true,
            fixed_rank_mode: FixedRankSamplingMode::PerLevel,
            workspace_memory_bytes: 4_294_967_296,
            workspace_block_columns: 256,
            adaptive_workspace: None,
            snapshot_tile_columns: None,
            maximum_batch_workspace_bytes: None,
            maximum_batch_workspace_gib: None,
            maximum_batch_workspace_fraction: None,
            tile_scheduling_policy: TileSchedulingPolicy::ParallelismFirst,
            reuse_worker_workspaces: true,
        }
    }
}

impl SamplingConfiguration {
    pub fn effective_maximum_batch_workspace_bytes(&self) -> Option<usize> {
        self.maximum_batch_workspace_bytes.or_else(|| {
            self.maximum_batch_workspace_gib
                .and_then(|gib| {
                    if !gib.is_finite() || gib <= 0.0 {
                        None
                    } else {
                        Some((gib * 1024.0 * 1024.0 * 1024.0).min(usize::MAX as f64) as usize)
                    }
                })
                .or_else(|| {
                    self.maximum_batch_workspace_fraction.and_then(|fraction| {
                        if !fraction.is_finite() || !(0.0..=1.0).contains(&fraction) {
                            return None;
                        }
                        available_memory_bytes().map(|available| {
                            ((available as f64) * fraction).min(usize::MAX as f64) as usize
                        })
                    })
                })
        })
    }
}

/// Best-effort memory limit visible to the process. On Linux this prefers the
/// cgroup limit (which is what Slurm containers enforce), then MemAvailable;
/// other platforms fall back to `sysconf`.
fn available_memory_bytes() -> Option<usize> {
    #[cfg(target_os = "linux")]
    {
        for path in [
            "/sys/fs/cgroup/memory.max",
            "/sys/fs/cgroup/memory/memory.limit_in_bytes",
        ] {
            if let Ok(value) = std::fs::read_to_string(path) {
                let value = value.trim();
                if value != "max" {
                    if let Ok(bytes) = value.parse::<u128>() {
                        if bytes > 0 && bytes < usize::MAX as u128 {
                            return Some(bytes as usize);
                        }
                    }
                }
            }
        }
        if let Ok(meminfo) = std::fs::read_to_string("/proc/meminfo") {
            if let Some(bytes) = meminfo.lines().find_map(|line| {
                line.strip_prefix("MemAvailable:")
                    .and_then(|value| value.split_whitespace().next())
                    .and_then(|value| value.parse::<u64>().ok())
                    .map(|kib| kib.saturating_mul(1024) as usize)
            }) {
                return Some(bytes);
            }
        }
    }
    #[cfg(unix)]
    unsafe {
        let pages = libc::sysconf(libc::_SC_PHYS_PAGES);
        let page_size = libc::sysconf(libc::_SC_PAGESIZE);
        if pages > 0 && page_size > 0 {
            return (pages as u128)
                .checked_mul(page_size as u128)
                .and_then(|bytes| usize::try_from(bytes).ok());
        }
    }
    None
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct AdaptiveWorkspaceConfiguration {
    /// Desired upper bound for the complete process, not merely the LRU.
    pub total_memory_bytes: usize,
    /// Memory deliberately left available for allocator, BLAS, HDF5 and
    /// estimation error.
    pub safety_reserve_bytes: usize,
    pub minimum_cache_bytes: usize,
    pub maximum_cache_bytes: Option<usize>,
}

impl Default for AdaptiveWorkspaceConfiguration {
    fn default() -> Self {
        Self {
            total_memory_bytes: 0,
            safety_reserve_bytes: 2_147_483_648,
            minimum_cache_bytes: 67_108_864,
            maximum_cache_bytes: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct IoConfiguration {
    /// Overlap HDF5 reads and dirty-block writes with numerical work.
    pub asynchronous: bool,
    pub prefetch_blocks: usize,
    pub writeback_queue_depth: usize,
    /// Bound HDF5's own chunk cache so it does not duplicate the RSRS LRU.
    pub hdf5_chunk_cache_bytes: usize,
}

impl Default for IoConfiguration {
    fn default() -> Self {
        Self {
            asynchronous: false,
            prefetch_blocks: 2,
            writeback_queue_depth: 2,
            hdf5_chunk_cache_bytes: 8_388_608,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum CheckpointPolicy {
    #[default]
    FullLevel,
    DeltaChain {
        maximum_deltas: usize,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FactorStorageMode {
    InMemory,
    DiskBacked,
    Hybrid,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct FactorStorageConfiguration {
    pub mode: FactorStorageMode,
    /// Per-run directory. Required by disk-backed and hybrid modes.
    pub directory: Option<String>,
    /// LRU allowance used when applying disk-backed factors.
    pub apply_cache_bytes: usize,
    /// Number of most recently completed levels retained by hybrid mode.
    pub resident_levels: usize,
}

impl Default for FactorStorageConfiguration {
    fn default() -> Self {
        Self {
            mode: FactorStorageMode::InMemory,
            directory: None,
            apply_cache_bytes: 1_073_741_824,
            resident_levels: 1,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ThreadConfiguration {
    pub rayon_threads: usize,
    pub blas_threads: usize,
    /// Optional per-level Rayon counts. `None` preserves the fixed legacy pool.
    pub rayon_threads_by_level: Option<Vec<usize>>,
}

impl Default for ThreadConfiguration {
    fn default() -> Self {
        Self {
            rayon_threads: 1,
            blas_threads: 1,
            rayon_threads_by_level: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct RsrsConfiguration {
    pub tree: TreeConfiguration,
    pub sampling: SamplingConfiguration,
    pub threads: ThreadConfiguration,
    pub io: IoConfiguration,
    pub checkpoint: CheckpointPolicy,
    pub factor_storage: FactorStorageConfiguration,
    pub rank: RankSelection,
    pub parent_rank_policy: ParentRankPolicy,
    pub id_algorithm: IdAlgorithm,
    pub srrqr_coefficient_bound: f64,
    pub symmetry: MatrixSymmetry,
    /// How independent joint cycles are grouped. The default includes passive
    /// and carried boxes in near-field conflicts.
    pub batching_strategy: BatchingStrategy,
    pub null_space: NullSpaceConfiguration,
    pub near_extraction: ExtractionConfiguration,
    pub diagonal_extraction: ExtractionConfiguration,
    pub near_pivot: PivotConfiguration,
    pub diagonal_pivot: PivotConfiguration,
}

impl Default for RsrsConfiguration {
    fn default() -> Self {
        Self {
            tree: TreeConfiguration::default(),
            sampling: SamplingConfiguration::default(),
            threads: ThreadConfiguration::default(),
            io: IoConfiguration::default(),
            checkpoint: CheckpointPolicy::default(),
            factor_storage: FactorStorageConfiguration::default(),
            rank: RankSelection::default(),
            parent_rank_policy: ParentRankPolicy::default(),
            id_algorithm: IdAlgorithm::Rrqr,
            srrqr_coefficient_bound: 2.0,
            symmetry: MatrixSymmetry::General,
            batching_strategy: BatchingStrategy::ConservativeDisjointNearFields,
            null_space: NullSpaceConfiguration::default(),
            near_extraction: ExtractionConfiguration::default(),
            diagonal_extraction: ExtractionConfiguration::default(),
            near_pivot: PivotConfiguration::default(),
            diagonal_pivot: PivotConfiguration::default(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn oversampling_budget_matches_cardinal_and_keeps_fixed_padding() {
        let percentage: Oversampling = serde_json::from_str(r#"{"legacy_percentage":8}"#).unwrap();
        let fixed: Oversampling = serde_json::from_str("8").unwrap();
        for (base, expected) in [(99, 99), (100, 108), (312, 336), (790, 846), (1612, 1740)] {
            assert_eq!(percentage.budget(base, false), expected);
            assert_eq!(percentage.budget(base, true), expected);
            assert_eq!(fixed.budget(base, false), base + 8);
            assert_eq!(fixed.budget(base, true), base + 10);
        }
    }

    #[test]
    fn defaults_preserve_historical_leaf_size_and_regularization() {
        let options = RsrsConfiguration::default();
        assert_eq!(options.tree.effective_leaf_size(), 50);
        assert_eq!(options.near_extraction.regularization.relative, 1.0e-16);
        assert_eq!(options.near_extraction.solver, LeastSquaresAlgorithm::Lu);
        assert!(options.sampling.fail_if_insufficient);
        assert_eq!(
            options.sampling.fixed_rank_mode,
            FixedRankSamplingMode::PerLevel
        );
        assert_eq!(
            options.batching_strategy,
            BatchingStrategy::ConservativeDisjointNearFields
        );
    }

    #[test]
    fn frobenius_tolerance_is_available_in_json_configuration() {
        let options: RsrsConfiguration =
            serde_json::from_str(r#"{"rank":{"type":"frobenius_tolerance","tolerance":0.001}}"#)
                .unwrap();
        assert_eq!(
            options.rank,
            RankSelection::FrobeniusTolerance { tolerance: 1.0e-3 }
        );
    }

    #[test]
    fn storage_policies_are_json_configurable_without_changing_defaults() {
        let defaults = RsrsConfiguration::default();
        assert!(defaults.sampling.adaptive_workspace.is_none());
        assert!(defaults.sampling.maximum_batch_workspace_bytes.is_none());
        assert!(defaults.sampling.maximum_batch_workspace_gib.is_none());
        assert!(defaults.sampling.maximum_batch_workspace_fraction.is_none());
        assert_eq!(
            defaults.sampling.tile_scheduling_policy,
            TileSchedulingPolicy::ParallelismFirst
        );
        assert_eq!(defaults.factor_storage.mode, FactorStorageMode::InMemory);
        assert_eq!(defaults.checkpoint, CheckpointPolicy::FullLevel);

        let options: RsrsConfiguration = serde_json::from_str(
            r#"{
                "sampling": {
                    "adaptive_workspace": {
                        "total_memory_bytes": 107374182400,
                        "safety_reserve_bytes": 8589934592,
                        "minimum_cache_bytes": 67108864,
                        "maximum_cache_bytes": 17179869184
                    },
                    "snapshot_tile_columns": 512,
                    "maximum_batch_workspace_gib": 32,
                    "maximum_batch_workspace_fraction": 0.6,
                    "tile_scheduling_policy": "memory_first"
                },
                "io": {"asynchronous": true},
                "checkpoint": {"type": "delta_chain", "maximum_deltas": 3},
                "factor_storage": {
                    "mode": "disk_backed",
                    "directory": "/tmp/factors"
                }
            }"#,
        )
        .unwrap();
        assert_eq!(
            options
                .sampling
                .adaptive_workspace
                .as_ref()
                .unwrap()
                .total_memory_bytes,
            107_374_182_400
        );
        assert_eq!(options.sampling.snapshot_tile_columns, Some(512));
        assert_eq!(options.sampling.maximum_batch_workspace_fraction, Some(0.6));
        assert_eq!(
            options.sampling.effective_maximum_batch_workspace_bytes(),
            Some(34_359_738_368)
        );
        assert_eq!(
            options.sampling.tile_scheduling_policy,
            TileSchedulingPolicy::MemoryFirst
        );
        assert!(options.io.asynchronous);
        assert_eq!(
            options.checkpoint,
            CheckpointPolicy::DeltaChain { maximum_deltas: 3 }
        );
        assert_eq!(options.factor_storage.mode, FactorStorageMode::DiskBacked);
    }
}
