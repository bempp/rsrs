//! Stable serializable reports shared by Rust and Python drivers.

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct CycleReport {
    pub level: usize,
    pub batch: usize,
    pub target_size: usize,
    pub near_size: usize,
    pub skeleton_size: usize,
    pub redundant_size: usize,
    pub elapsed_seconds: f64,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct LevelReport {
    /// Wall work excluding workspace I/O and physical RAM management.
    /// Mathematical replay remains included, and is also reported separately.
    #[serde(default)]
    pub numerical_seconds: f64,
    #[serde(default)]
    pub elapsed_without_row_activation_seconds: f64,
    #[serde(default)]
    pub workspace_read_seconds: f64,
    #[serde(default)]
    pub workspace_write_seconds: f64,
    #[serde(default)]
    pub workspace_compaction_seconds: f64,
    #[serde(default)]
    pub checkpoint_seconds: f64,
    #[serde(default)]
    pub ram_compaction_seconds: f64,
    #[serde(default)]
    pub row_activation_seconds: f64,
    #[serde(default)]
    pub row_replay_seconds: f64,
    #[serde(default)]
    pub resident_memory_before_bytes: u64,
    #[serde(default)]
    pub sample_resident_bytes: u64,
    #[serde(default)]
    pub active_sample_rows: usize,
    #[serde(default)]
    pub available_sample_rows: usize,
    pub level: usize,
    pub boxes: usize,
    pub batches: usize,
    pub active_dofs_before: usize,
    pub active_dofs_after: usize,
    pub elapsed_seconds: f64,
    #[serde(default)]
    pub maximum_sample_rows_used: usize,
    /// Native minimum prefix required by the active boxes at this level.
    #[serde(default)]
    pub minimum_sample_rows_required: usize,
    /// Rows by which the active prefix fell short when a user allowed an
    /// under-budget run.
    #[serde(default)]
    pub sample_budget_shortfall: usize,
    #[serde(default)]
    pub minimum_rank: usize,
    #[serde(default)]
    pub maximum_rank: usize,
    #[serde(default)]
    pub mean_rank: f64,
    /// Exact retained factor storage after this level (allocator overhead is
    /// intentionally excluded).
    #[serde(default)]
    pub retained_factor_bytes: u64,
    #[serde(default)]
    pub retained_id_bytes: u64,
    #[serde(default)]
    pub retained_elimination_bytes: u64,
    #[serde(default)]
    pub retained_diagonal_bytes: u64,
    /// Process resident memory observed after completing this level.
    #[serde(default)]
    pub resident_memory_bytes: u64,
    /// Process high-water resident memory observed after this level.
    #[serde(default)]
    pub peak_resident_memory_bytes: u64,
    #[serde(default)]
    pub sample_cache_budget_bytes: u64,
    #[serde(default)]
    pub estimated_next_batch_temporary_bytes: u64,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct BatchReport {
    pub level: usize,
    pub batch: usize,
    pub cycles: usize,
    pub active_dofs_before: usize,
    pub active_dofs_after: usize,
    pub eliminated_dofs: usize,
    pub max_sample_rows: usize,
    /// Wall time to filter active indices, size the tasks, and plan ID tiles and waves.
    #[serde(default)]
    pub id_batch_setup_seconds: f64,
    /// Near/LU tile planning, already included in near_extraction_seconds.
    #[serde(default)]
    pub near_batch_setup_seconds: f64,
    /// Number of read-only snapshot tiles used by the ID phase.
    #[serde(default)]
    pub id_snapshot_tiles: usize,
    /// Number of read-only snapshot tiles used by near/LU extraction.
    #[serde(default)]
    pub near_snapshot_tiles: usize,
    /// Number of memory-bounded concurrent waves used by the ID phase.
    #[serde(default)]
    pub id_snapshot_waves: usize,
    /// Number of memory-bounded concurrent waves used by near/LU extraction.
    #[serde(default)]
    pub near_snapshot_waves: usize,
    /// Largest number of snapshot tiles resident in one execution wave.
    #[serde(default)]
    pub maximum_concurrent_snapshot_tiles: usize,
    /// Largest estimated snapshot allocation resident in one execution wave.
    #[serde(default)]
    pub maximum_concurrent_snapshot_bytes: u64,
    /// Largest union of global sample columns materialized by any tile.
    #[serde(default)]
    pub maximum_snapshot_columns: usize,
    /// Elapsed kernel times summed over worker tasks, including uncompressed ID candidates.
    #[serde(default)]
    pub nullification_worker_seconds: f64,
    #[serde(default)]
    pub id_worker_seconds: f64,
    #[serde(default)]
    pub block_extraction_worker_seconds: f64,
    pub id_seconds: f64,
    pub id_update_seconds: f64,
    pub near_extraction_seconds: f64,
    pub lu_update_seconds: f64,
    pub elapsed_seconds: f64,
    /// Exact factor storage retained after committing this batch.
    #[serde(default)]
    pub retained_factor_bytes: u64,
    #[serde(default)]
    pub resident_memory_after_id_bytes: u64,
    #[serde(default)]
    pub peak_resident_memory_after_id_bytes: u64,
    #[serde(default)]
    pub resident_memory_after_id_update_bytes: u64,
    #[serde(default)]
    pub peak_resident_memory_after_id_update_bytes: u64,
    #[serde(default)]
    pub resident_memory_after_near_extraction_bytes: u64,
    #[serde(default)]
    pub peak_resident_memory_after_near_extraction_bytes: u64,
    #[serde(default)]
    pub resident_memory_after_lu_update_bytes: u64,
    #[serde(default)]
    pub peak_resident_memory_after_lu_update_bytes: u64,
    /// Process resident memory observed after committing this batch.
    #[serde(default)]
    pub resident_memory_bytes: u64,
    /// Process high-water resident memory observed after this batch.
    #[serde(default)]
    pub peak_resident_memory_bytes: u64,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct FactorizationReport {
    #[serde(default)]
    pub ram_workspace_policy: String,
    #[serde(default)]
    pub ram_compaction_seconds: f64,
    #[serde(default)]
    pub row_activation_seconds: f64,
    #[serde(default)]
    pub row_replay_seconds: f64,
    /// Native wall time excluding disk I/O and RAM copy/activation overhead.
    /// This is a wall timer, not a flop count or summed worker time.
    #[serde(default)]
    pub numerical_seconds_excluding_memory_management: f64,
    pub dimension: usize,
    pub available_sample_rows: usize,
    pub used_sample_rows: usize,
    /// Largest prefix actually consumed by any cycle. This differs from
    /// `used_sample_rows`, which records the prefix loaded into memory.
    #[serde(default)]
    pub maximum_sample_rows_used: usize,
    pub required_sample_rows: usize,
    pub loading_seconds: f64,
    /// Wall-clock time for the complete factorization call, including
    /// workspace/checkpoint I/O. Numerical RSRS work is reported separately
    /// in `factorization_seconds`.
    #[serde(default)]
    pub total_seconds: f64,
    pub factorization_seconds: f64,
    /// Time spent publishing resumable checkpoints, reported separately from
    /// numerical factorization work.
    #[serde(default)]
    pub checkpoint_seconds: f64,
    /// Time spent reading sample blocks from a disk-backed workspace.
    #[serde(default)]
    pub workspace_read_seconds: f64,
    /// Time spent writing/evicting dirty sample blocks.
    #[serde(default)]
    pub workspace_write_seconds: f64,
    /// Time spent compacting the workspace at level boundaries.
    #[serde(default)]
    pub workspace_compaction_seconds: f64,
    #[serde(default)]
    pub workspace_read_blocks: usize,
    #[serde(default)]
    pub workspace_write_blocks: usize,
    /// Time spent extracting the final active diagonal block.
    #[serde(default)]
    pub extraction_seconds: f64,
    #[serde(default)]
    pub resident_memory_before_loading_bytes: u64,
    #[serde(default)]
    pub resident_memory_after_loading_bytes: u64,
    #[serde(default)]
    pub resident_memory_after_factorization_bytes: u64,
    #[serde(default)]
    pub peak_resident_memory_bytes: u64,
    pub final_active_dofs: usize,
    #[serde(default)]
    pub sample_buffer_bytes: u64,
    #[serde(default)]
    pub adaptive_memory_target_bytes: u64,
    #[serde(default)]
    pub minimum_sample_cache_budget_bytes: u64,
    #[serde(default)]
    pub maximum_sample_cache_budget_bytes: u64,
    #[serde(default)]
    pub peak_estimated_batch_temporary_bytes: u64,
    #[serde(default)]
    pub factor_memory: FactorMemoryReport,
    pub cycles: Vec<CycleReport>,
    #[serde(default)]
    pub batches: Vec<BatchReport>,
    pub levels: Vec<LevelReport>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct FactorMemoryReport {
    pub total_bytes: u64,
    pub id_bytes: u64,
    pub elimination_bytes: u64,
    pub diagonal_bytes: u64,
    pub id_count: usize,
    pub elimination_count: usize,
    pub diagonal_count: usize,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ApplyReport {
    pub mode: String,
    pub inverse: bool,
    pub right_hand_sides: usize,
    pub elapsed_seconds: f64,
}

#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct ProcessMemorySnapshot {
    pub resident_bytes: u64,
    pub peak_resident_bytes: u64,
}

pub(crate) fn process_memory_snapshot() -> ProcessMemorySnapshot {
    if !memory_profiling_enabled() {
        return ProcessMemorySnapshot::default();
    }
    ProcessMemorySnapshot {
        resident_bytes: current_resident_bytes(),
        peak_resident_bytes: peak_resident_bytes(),
    }
}

fn memory_profiling_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("RSRS_PROFILE_MEMORY").as_deref() == Ok("1"))
}

pub(crate) fn current_process_resident_bytes() -> u64 {
    current_resident_bytes()
}

#[cfg(target_os = "linux")]
fn current_resident_bytes() -> u64 {
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|status| {
            status.lines().find_map(|line| {
                let value = line.strip_prefix("VmRSS:")?.split_whitespace().next()?;
                value.parse::<u64>().ok().map(|kilobytes| kilobytes * 1024)
            })
        })
        .unwrap_or(0)
}

#[cfg(target_os = "macos")]
fn current_resident_bytes() -> u64 {
    let mut info = std::mem::MaybeUninit::<libc::proc_taskinfo>::zeroed();
    let size = std::mem::size_of::<libc::proc_taskinfo>();
    // SAFETY: `info` points to writable storage of exactly the size passed to
    // `proc_pidinfo`; the structure is only assumed initialized on full return.
    let written = unsafe {
        libc::proc_pidinfo(
            libc::getpid(),
            libc::PROC_PIDTASKINFO,
            0,
            info.as_mut_ptr().cast(),
            size as libc::c_int,
        )
    };
    if written == size as libc::c_int {
        // SAFETY: a full structure was written, as checked above.
        unsafe { info.assume_init().pti_resident_size }
    } else {
        0
    }
}

#[cfg(not(any(target_os = "linux", target_os = "macos")))]
fn current_resident_bytes() -> u64 {
    0
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
fn peak_resident_bytes() -> u64 {
    let mut usage = std::mem::MaybeUninit::<libc::rusage>::zeroed();
    // SAFETY: `usage` is valid writable storage and is read only after a
    // successful `getrusage` call.
    if unsafe { libc::getrusage(libc::RUSAGE_SELF, usage.as_mut_ptr()) } != 0 {
        return 0;
    }
    // SAFETY: `getrusage` succeeded and initialized the structure.
    let raw = unsafe { usage.assume_init().ru_maxrss } as u64;
    if cfg!(target_os = "linux") {
        raw * 1024
    } else {
        raw
    }
}

#[cfg(not(any(target_os = "linux", target_os = "macos")))]
fn peak_resident_bytes() -> u64 {
    0
}
