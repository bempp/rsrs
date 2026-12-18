//! Serial multilevel RSRS driven by a mutable sample state.

use crate::{
    configuration::{
        MatrixSymmetry, ParentRankPolicy, PivotMethod, RankSelection, TileSchedulingPolicy,
    },
    diagonal_block::{IndexedDiagonalBlock, IndexedDiagonalBlockSnapshot, SquareBlock},
    elementary_factor::{commit_left_update, commit_right_update, FactorMode, IndexedRightUpdate},
    interpolative_decomposition::IdMethod,
    regularized_least_squares::{
        Regularization, RegularizedLeastSquaresMethod, RegularizedLeastSquaresWorkspace,
    },
    reporting::{
        current_process_resident_bytes, process_memory_snapshot, BatchReport, CycleReport,
        FactorMemoryReport, FactorizationReport, LevelReport,
    },
    sample_workspace::{
        InMemorySampleWorkspace, MutableSampleWorkspace, SampleFamily, WorkspaceMemoryContext,
        WorkspaceMemoryState,
    },
    sampled_cycle::{
        PreparedSampledCycle, SampledCycleError, SampledSkeletonizationCycle,
        SampledSkeletonizationCycleSnapshot,
    },
    sampled_id::{
        extract_sampled_near_blocks, extract_sampled_near_blocks_with_symmetry, SampleBlock,
        SampleError, SampleProvider, ZMode,
    },
    sampled_options::{
        ExtractionOptions, NullificationMethod, PivotOptions, SampledFactorizationOptions,
    },
    scheduling::{FactorizationPlan, PlannedLevel},
    streaming::{CheckpointStore, StreamingCheckpoint},
};
use num::Zero;
use rlst::{
    dense::{array::DynArray, linalg::lapack::interpolative_decomposition::MatrixId},
    Gemm, HermitianRankK, Lapack,
};
use serde::{de::DeserializeOwned, Serialize};
use std::{
    collections::{HashMap, HashSet},
    path::PathBuf,
    sync::{Arc, Mutex},
    time::Instant,
};

// RLST/LAPACK kernels used by the historical implementation require a larger
// worker stack for the largest local extraction problems. Keep the same stack
// budget in the joint path rather than relying on Rayon's small default.
const RSRS_THREAD_STACK_BYTES: usize = 128 * 1024 * 1024;

/// Return whether concise native progress output was explicitly enabled.
///
/// Presence alone is intentionally not enough: this makes `RSRS_RUNTIME_LOG=0`
/// (and the usual `false`/`off` spellings) a reliable mute switch for callers
/// that configure the environment rather than the Python runner.
fn runtime_logging_enabled() -> bool {
    std::env::var("RSRS_RUNTIME_LOG")
        .map(|value| {
            let value = value.trim().to_ascii_lowercase();
            !matches!(value.as_str(), "" | "0" | "false" | "no" | "off")
        })
        .unwrap_or(false)
}

fn with_worker_workspace<Item, ResultValue>(
    reuse: bool,
    worker_workspaces: &[Mutex<RegularizedLeastSquaresWorkspace<Item>>],
    operation: impl FnOnce(
        &mut RegularizedLeastSquaresWorkspace<Item>,
    ) -> Result<ResultValue, SampledCycleError>,
) -> Result<ResultValue, SampledCycleError>
where
    Item: MatrixId + Gemm,
{
    if reuse {
        let worker_index = rayon::current_thread_index().unwrap_or(0);
        let mut workspace = worker_workspaces[worker_index].lock().map_err(|_| {
            SampledCycleError::InvalidPlan("worker workspace lock is poisoned".into())
        })?;
        operation(&mut workspace)
    } else {
        operation(&mut RegularizedLeastSquaresWorkspace::default())
    }
}

fn estimate_level_batch_bytes<Item: rlst::RlstScalar>(
    level: Option<&PlannedLevel>,
    active: &[bool],
    sample_rows: usize,
    has_z: bool,
) -> u64 {
    let families = if has_z { 4_u64 } else { 2_u64 };
    level
        .map(|level| {
            level
                .batches
                .iter()
                .map(|batch| {
                    let mut columns = HashSet::new();
                    for cycle in &batch.cycles {
                        columns.extend(
                            cycle
                                .target_indices
                                .iter()
                                .chain(&cycle.near_indices)
                                .copied()
                                .filter(|&index| active[index]),
                        );
                    }
                    (sample_rows as u64)
                        .saturating_mul(columns.len() as u64)
                        .saturating_mul(std::mem::size_of::<Item>() as u64)
                        .saturating_mul(families)
                        .saturating_mul(2)
                })
                .max()
                .unwrap_or(0)
        })
        .unwrap_or(0)
}

fn configured_rank<Item: MatrixId>(
    selection: RankSelection,
) -> crate::interpolative_decomposition::IdRankSelection<Item::Real> {
    use crate::interpolative_decomposition::IdRankSelection;
    match selection {
        RankSelection::Fixed { rank } => IdRankSelection::Fixed(rank),
        RankSelection::Tolerance { tolerance } => IdRankSelection::Tolerance(Item::real(tolerance)),
        RankSelection::FrobeniusTolerance { tolerance } => {
            IdRankSelection::FrobeniusTolerance(Item::real(tolerance))
        }
        RankSelection::ToleranceWithMinimumRank {
            tolerance,
            minimum_rank,
        } => IdRankSelection::ToleranceWithMinimumRank {
            tolerance: Item::real(tolerance),
            minimum_rank,
        },
        RankSelection::ToleranceWithMaximumRank {
            tolerance,
            maximum_rank,
        } => IdRankSelection::ToleranceWithMaximumRank {
            tolerance: Item::real(tolerance),
            maximum_rank,
        },
    }
}

fn inherited_rank(policy: ParentRankPolicy, ranks: &[usize]) -> Option<usize> {
    if ranks.is_empty() || policy == ParentRankPolicy::Tolerance {
        return None;
    }
    let minimum = *ranks.iter().min()?;
    let maximum = *ranks.iter().max()?;
    match policy {
        ParentRankPolicy::Minimum => Some(minimum),
        ParentRankPolicy::DoubleMinimum => Some(minimum.saturating_mul(2)),
        ParentRankPolicy::Maximum => Some(maximum),
        ParentRankPolicy::Average => Some(ranks.iter().sum::<usize>() / ranks.len()),
        ParentRankPolicy::Midpoint => Some(minimum + (maximum - minimum) / 2),
        ParentRankPolicy::Tolerance => None,
    }
}

#[derive(Debug, Clone)]
pub struct SampledCyclePlan {
    pub box_id: usize,
    pub parent_id: Option<usize>,
    pub target_indices: Vec<usize>,
    pub near_indices: Vec<usize>,
    pub rank: usize,
    /// Prefix used by this box in per-level fixed-rank mode. `None` selects
    /// the full active prefix (the historical constant-sample mode).
    pub sample_rows: Option<usize>,
}

pub struct ExecutedSampledCycle<Item: MatrixId + Lapack> {
    pub level: usize,
    pub batch: usize,
    pub cycle: SampledSkeletonizationCycle<Item>,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub(crate) struct ExecutedSampledCycleSnapshot<Item> {
    pub(crate) level: usize,
    pub(crate) batch: usize,
    pub(crate) cycle: SampledSkeletonizationCycleSnapshot<Item>,
}

/// Complete portable factor state. The Rayon pool is intentionally omitted;
/// it is recreated when restoring with the requested apply-thread count.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub(crate) struct SampledMultilevelFactorizationSnapshot<Item> {
    pub(crate) version: u32,
    pub(crate) dimension: usize,
    pub(crate) cycles: Vec<ExecutedSampledCycleSnapshot<Item>>,
    pub(crate) active_indices: Vec<usize>,
    pub(crate) diagonal: Vec<IndexedDiagonalBlockSnapshot<Item>>,
}

type RestoredSampledParts<Item> = (
    Vec<ExecutedSampledCycle<Item>>,
    Vec<bool>,
    Vec<IndexedDiagonalBlock<Item>>,
);

/// Multilevel sampled RSRS. Only O(s n) test/sketch storage is retained; the
/// dense operator is never materialized.
pub struct SampledMultilevelFactorization<Item: MatrixId + Lapack> {
    dimension: usize,
    cycles: Vec<ExecutedSampledCycle<Item>>,
    active_indices: Vec<usize>,
    diagonal: Vec<IndexedDiagonalBlock<Item>>,
    apply_pool: rayon::ThreadPool,
}

#[derive(Clone, Copy)]
enum CycleFactor {
    Id,
    Lower,
    Upper,
}

#[cfg(test)]
fn parallel_commit_right_updates<Item, Cycle, Update>(
    pool: &rayon::ThreadPool,
    cycles: &[&Cycle],
    target: &mut DynArray<Item, 2>,
    update: Update,
) -> Result<(), SampledCycleError>
where
    Item: MatrixId + Lapack + Send + Sync,
    Item::Real: Send + Sync,
    Cycle: Sync,
    Update: Fn(&Cycle, &DynArray<Item, 2>) -> Result<IndexedRightUpdate<Item>, SampledCycleError>
        + Send
        + Sync,
{
    use rayon::prelude::*;

    // Every worker must observe the same pre-update matrix. The returned
    // panels contain only the destination columns changed by one cycle.
    let input: &DynArray<Item, 2> = target;
    let updates = pool.install(|| {
        cycles
            .par_iter()
            .map(|cycle| update(cycle, input))
            .collect::<Result<Vec<_>, _>>()
    })?;

    // Every panel was computed from the same immutable input. Scatter them in
    // cycle order so even additive destination overlap is race-free and
    // deterministic. Valid joint schedules exclude read-after-write
    // dependencies; they need not exclude two independent additions to the
    // same destination column.
    for panel in updates {
        commit_right_update(target, panel);
    }
    Ok(())
}

fn parallel_workspace_right_updates<Item, Workspace, Cycle, Sources, Update>(
    pool: &rayon::ThreadPool,
    workspace: &mut Workspace,
    family: SampleFamily,
    rows: usize,
    cycles: &[&Cycle],
    sources: Sources,
    update: Update,
) -> Result<(), SampledCycleError>
where
    Item: MatrixId + Lapack + Send + Sync,
    Item::Real: Send + Sync,
    Workspace: MutableSampleWorkspace<Item>,
    Cycle: Sync,
    Sources: for<'a> Fn(&'a Cycle) -> &'a [usize] + Send + Sync,
    Update: Fn(&Cycle, &DynArray<Item, 2>) -> Result<IndexedRightUpdate<Item>, SampledCycleError>
        + Send
        + Sync,
{
    use rayon::prelude::*;

    if cycles.is_empty() {
        return Ok(());
    }
    let mut required = cycles
        .iter()
        .flat_map(|cycle| sources(cycle).iter().copied())
        .collect::<Vec<_>>();
    required.sort_unstable();
    required.dedup();
    let input = workspace.read_family_columns(family, rows, &required)?;
    let positions = required
        .iter()
        .enumerate()
        .map(|(local, &global)| (global, local))
        .collect::<HashMap<_, _>>();
    let updates = pool.install(|| {
        cycles
            .par_iter()
            .map(|cycle| {
                let source = sources(cycle);
                let mut gathered = DynArray::<Item, 2>::from_shape([rows, source.len()]);
                for row in 0..rows {
                    for (local, global) in source.iter().enumerate() {
                        gathered[[row, local]] = input[[row, positions[global]]];
                    }
                }
                update(cycle, &gathered)
            })
            .collect::<Result<Vec<_>, _>>()
    })?;
    for update in updates {
        workspace.add_family_columns(family, rows, &update.indices, &update.values)?;
    }
    Ok(())
}

fn parallel_update_prepared_id_workspace<Item, Workspace>(
    pool: &rayon::ThreadPool,
    cycles: &[&PreparedSampledCycle<Item>],
    workspace: &mut Workspace,
    rows: usize,
) -> Result<(), SampledCycleError>
where
    Item: MatrixId + Lapack + Send + Sync,
    Item::Real: Send + Sync,
    Workspace: MutableSampleWorkspace<Item>,
{
    let has_z = workspace.has_z();
    let mut apply = |family, mode, inverse| {
        parallel_workspace_right_updates(
            pool,
            workspace,
            family,
            rows,
            cycles,
            move |cycle| cycle.id_right_source_indices(mode),
            move |cycle, input| Ok(cycle.id_right_update_gathered(input, mode, inverse)),
        )
    };
    apply(SampleFamily::YTest, FactorMode::NoTrans, false)?;
    apply(SampleFamily::YSketch, FactorMode::Transpose, true)?;
    if has_z {
        apply(SampleFamily::ZTest, FactorMode::NoTrans, false)?;
        apply(SampleFamily::ZSketch, FactorMode::Transpose, true)?;
    }
    Ok(())
}

fn parallel_update_completed_lu_workspace<Item, Workspace>(
    pool: &rayon::ThreadPool,
    cycles: &[&SampledSkeletonizationCycle<Item>],
    workspace: &mut Workspace,
    rows: usize,
) -> Result<(), SampledCycleError>
where
    Item: MatrixId + Lapack + Gemm + HermitianRankK + Send + Sync,
    Item::Real: Into<Item> + Send + Sync,
    Workspace: MutableSampleWorkspace<Item>,
{
    parallel_workspace_right_updates(
        pool,
        workspace,
        SampleFamily::YTest,
        rows,
        cycles,
        |cycle| cycle.upper_right_source_indices(FactorMode::Transpose),
        |cycle, input| cycle.upper_right_update_gathered(input, FactorMode::Transpose, false),
    )?;
    parallel_workspace_right_updates(
        pool,
        workspace,
        SampleFamily::YSketch,
        rows,
        cycles,
        |cycle| cycle.lower_right_source_indices(FactorMode::Transpose),
        |cycle, input| cycle.lower_right_update_gathered(input, FactorMode::Transpose, true),
    )?;
    if workspace.has_z() {
        parallel_workspace_right_updates(
            pool,
            workspace,
            SampleFamily::ZTest,
            rows,
            cycles,
            |cycle| cycle.lower_right_source_indices(FactorMode::NoTrans),
            |cycle, input| cycle.lower_right_update_gathered(input, FactorMode::NoTrans, false),
        )?;
        parallel_workspace_right_updates(
            pool,
            workspace,
            SampleFamily::ZSketch,
            rows,
            cycles,
            |cycle| cycle.upper_right_source_indices(FactorMode::NoTrans),
            |cycle, input| cycle.upper_right_update_gathered(input, FactorMode::NoTrans, true),
        )?;
    }
    Ok(())
}

fn sample_block_bytes<Item: MatrixId + Lapack>(samples: &SampleBlock<Item>) -> u64 {
    let matrix_bytes = |matrix: &DynArray<Item, 2>| {
        (matrix.shape()[0] * matrix.shape()[1] * std::mem::size_of::<Item>()) as u64
    };
    matrix_bytes(&samples.y_test)
        + matrix_bytes(&samples.y_sketch)
        + samples.z_test.as_ref().map_or(0, matrix_bytes)
        + samples.z_sketch.as_ref().map_or(0, matrix_bytes)
}

fn factor_memory<Item: MatrixId + Lapack + Gemm + HermitianRankK>(
    cycles: &[ExecutedSampledCycle<Item>],
    diagonal: &[IndexedDiagonalBlock<Item>],
) -> FactorMemoryReport
where
    Item::Real: Into<Item>,
{
    let (id_bytes, elimination_bytes) = cycles.iter().fold((0_u64, 0_u64), |sum, executed| {
        let current = executed.cycle.storage_bytes();
        (sum.0 + current.0, sum.1 + current.1)
    });
    let diagonal_bytes = diagonal
        .iter()
        .map(IndexedDiagonalBlock::storage_bytes)
        .sum::<u64>();
    FactorMemoryReport {
        total_bytes: id_bytes + elimination_bytes + diagonal_bytes,
        id_bytes,
        elimination_bytes,
        diagonal_bytes,
        id_count: cycles.len(),
        elimination_count: cycles.len(),
        diagonal_count: diagonal.len(),
    }
}

impl<Item: MatrixId + Lapack + Gemm + HermitianRankK> SampledMultilevelFactorization<Item>
where
    Item::Real: Into<Item>,
{
    /// Build a durable factor snapshot from the state accumulated so far.
    /// This is used by the streaming checkpoint path before the final
    /// diagonal block has been extracted.
    fn snapshot_parts(
        dimension: usize,
        cycles: &[ExecutedSampledCycle<Item>],
        active: &[bool],
        diagonal: &[IndexedDiagonalBlock<Item>],
    ) -> Result<SampledMultilevelFactorizationSnapshot<Item>, SampledCycleError> {
        Ok(SampledMultilevelFactorizationSnapshot {
            version: 1,
            dimension,
            cycles: cycles
                .iter()
                .map(|executed| ExecutedSampledCycleSnapshot {
                    level: executed.level,
                    batch: executed.batch,
                    cycle: executed.cycle.snapshot(),
                })
                .collect(),
            active_indices: active
                .iter()
                .enumerate()
                .filter_map(|(index, &is_active)| is_active.then_some(index))
                .collect(),
            diagonal: diagonal
                .iter()
                .map(IndexedDiagonalBlock::snapshot)
                .collect::<Result<Vec<_>, _>>()
                .map_err(SampledCycleError::InvalidPlan)?,
        })
    }

    fn restore_snapshot_parts(
        snapshot: SampledMultilevelFactorizationSnapshot<Item>,
    ) -> Result<RestoredSampledParts<Item>, SampledCycleError> {
        if snapshot.version != 1 {
            return Err(SampledCycleError::InvalidPlan(format!(
                "unsupported sampled factorization version {}",
                snapshot.version
            )));
        }
        let cycles = snapshot
            .cycles
            .into_iter()
            .map(|executed| {
                Ok(ExecutedSampledCycle {
                    level: executed.level,
                    batch: executed.batch,
                    cycle: SampledSkeletonizationCycle::from_snapshot(executed.cycle)?,
                })
            })
            .collect::<Result<Vec<_>, SampledCycleError>>()?;
        let mut active = vec![false; snapshot.dimension];
        for index in snapshot.active_indices {
            if index >= active.len() {
                return Err(SampledCycleError::InvalidPlan(
                    "factor snapshot active index is outside the operator dimension".into(),
                ));
            }
            active[index] = true;
        }
        let diagonal = snapshot
            .diagonal
            .into_iter()
            .map(IndexedDiagonalBlock::from_snapshot)
            .collect::<Result<Vec<_>, _>>()
            .map_err(SampledCycleError::InvalidPlan)?;
        Ok((cycles, active, diagonal))
    }

    pub(crate) fn snapshot(&self) -> SampledMultilevelFactorizationSnapshot<Item> {
        SampledMultilevelFactorizationSnapshot {
            version: 1,
            dimension: self.dimension,
            cycles: self
                .cycles
                .iter()
                .map(|executed| ExecutedSampledCycleSnapshot {
                    level: executed.level,
                    batch: executed.batch,
                    cycle: executed.cycle.snapshot(),
                })
                .collect(),
            active_indices: self.active_indices.clone(),
            diagonal: self
                .diagonal
                .iter()
                .map(IndexedDiagonalBlock::snapshot)
                .collect::<Result<Vec<_>, _>>()
                .expect("factor diagonal blocks are valid"),
        }
    }

    pub(crate) fn from_snapshot(
        snapshot: SampledMultilevelFactorizationSnapshot<Item>,
        rayon_threads: usize,
    ) -> Result<Self, SampledCycleError> {
        if snapshot.version != 1 {
            return Err(SampledCycleError::InvalidPlan(format!(
                "unsupported sampled factorization version {}",
                snapshot.version
            )));
        }
        let cycles = snapshot
            .cycles
            .into_iter()
            .map(|executed| {
                Ok(ExecutedSampledCycle {
                    level: executed.level,
                    batch: executed.batch,
                    cycle: SampledSkeletonizationCycle::from_snapshot(executed.cycle)?,
                })
            })
            .collect::<Result<Vec<_>, SampledCycleError>>()?;
        let diagonal = snapshot
            .diagonal
            .into_iter()
            .map(IndexedDiagonalBlock::from_snapshot)
            .collect::<Result<Vec<_>, _>>()
            .map_err(SampledCycleError::InvalidPlan)?;
        let apply_pool = rayon::ThreadPoolBuilder::new()
            .num_threads(rayon_threads.max(1))
            .stack_size(RSRS_THREAD_STACK_BYTES)
            .build()
            .map_err(|error| SampledCycleError::InvalidPlan(error.to_string()))?;
        Ok(Self {
            dimension: snapshot.dimension,
            cycles,
            active_indices: snapshot.active_indices,
            diagonal,
            apply_pool,
        })
    }

    /// Persist the complete factor collection as an atomic JSON checkpoint.
    /// The sample workspace remains a separate payload and is referenced by
    /// the streaming checkpoint metadata.
    pub fn save_snapshot(&self, path: impl AsRef<std::path::Path>) -> std::io::Result<()>
    where
        Item: Serialize,
    {
        CheckpointStore::new(path).write_payload(&self.snapshot())
    }

    /// Restore a factor collection and recreate its apply pool.
    pub fn load_snapshot(
        path: impl AsRef<std::path::Path>,
        rayon_threads: usize,
    ) -> Result<Self, SampledCycleError>
    where
        Item: DeserializeOwned,
    {
        let snapshot = CheckpointStore::new(path)
            .read_payload()
            .map_err(|error| SampledCycleError::InvalidPlan(error.to_string()))?;
        Self::from_snapshot(snapshot, rayon_threads)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn factorize<Provider: SampleProvider<Item>>(
        provider: &Provider,
        sample_rows: usize,
        levels: &[Vec<SampledCyclePlan>],
        id_method: IdMethod<Item::Real>,
        regularization: Regularization<Item::Real>,
        least_squares: RegularizedLeastSquaresMethod,
    ) -> Result<Self, SampledCycleError> {
        let required = levels
            .iter()
            .flatten()
            .map(|plan| plan.near_indices.len() + plan.rank)
            .max()
            .unwrap_or(0);
        Self::factorize_with_report(
            provider,
            sample_rows,
            required,
            levels,
            id_method,
            regularization,
            least_squares,
        )
        .map(|(factorization, _)| factorization)
    }

    /// Factorize and return a stable report suitable for JSON serialization.
    #[allow(clippy::too_many_arguments)]
    pub fn factorize_with_report<Provider: SampleProvider<Item>>(
        provider: &Provider,
        sample_rows: usize,
        required_sample_rows: usize,
        levels: &[Vec<SampledCyclePlan>],
        id_method: IdMethod<Item::Real>,
        regularization: Regularization<Item::Real>,
        least_squares: RegularizedLeastSquaresMethod,
    ) -> Result<(Self, FactorizationReport), SampledCycleError> {
        let total_start = Instant::now();
        let memory_before_loading = process_memory_snapshot();
        if provider.available_rows() < sample_rows {
            return Err(SampleError::InsufficientRows {
                requested: sample_rows,
                available: provider.available_rows(),
            }
            .into());
        }
        if sample_rows < required_sample_rows {
            return Err(SampleError::InsufficientRows {
                requested: required_sample_rows,
                available: sample_rows,
            }
            .into());
        }
        let loading_start = Instant::now();
        let mut samples = provider
            .read_block(0, sample_rows)
            .map_err(|error| SampleError::Provider(error.to_string()))?;
        samples.validate()?;
        // Internally Z always uses the canonical plain-transpose convention.
        if provider.z_mode() == ZMode::Adjoint {
            if let Some(z_test) = samples.z_test.as_mut() {
                conjugate_in_place(z_test);
            }
            if let Some(z_sketch) = samples.z_sketch.as_mut() {
                conjugate_in_place(z_sketch);
            }
        }
        let loading_seconds = loading_start.elapsed().as_secs_f64();
        let memory_after_loading = process_memory_snapshot();
        let dimension = provider.dimension();
        let mut active = vec![true; dimension];
        let mut cycles = Vec::new();
        let mut diagonal = Vec::new();
        let mut cycle_reports = Vec::new();
        let batch_reports = Vec::new();
        let mut level_reports = Vec::new();

        for (level, plans) in levels.iter().enumerate() {
            let level_start = Instant::now();
            let active_before = active.iter().filter(|&&value| value).count();
            let cycles_before = cycles.len();
            for (batch, plan) in plans.iter().enumerate() {
                let target = filter_active(&plan.target_indices, &active);
                if target.len() <= plan.rank || plan.rank == 0 {
                    continue;
                }
                let mut near = filter_active(&plan.near_indices, &active);
                for &index in &target {
                    if !near.contains(&index) {
                        near.push(index);
                    }
                }
                let cycle_start = Instant::now();
                let state = WorkingSampleProvider { block: &samples };
                let cycle = SampledSkeletonizationCycle::factorize(
                    &state,
                    sample_rows,
                    &target,
                    &near,
                    plan.rank.min(target.len() - 1),
                    id_method,
                    regularization,
                    least_squares,
                )?;
                let skeleton_size = cycle.skeleton_indices().len();
                let redundant = cycle.redundant_indices().to_vec();
                let redundant_size = redundant.len();
                diagonal.push(
                    IndexedDiagonalBlock::new(
                        dimension,
                        redundant.clone(),
                        SquareBlock::lu(cycle.diagonal_block())
                            .map_err(|error| SampledCycleError::LinearAlgebra(error.to_string()))?,
                    )
                    .map_err(SampledCycleError::InvalidPlan)?,
                );
                cycle.update_samples(&mut samples)?;
                for &index in &redundant {
                    active[index] = false;
                }
                cycles.push(ExecutedSampledCycle {
                    level,
                    batch,
                    cycle,
                });
                cycle_reports.push(CycleReport {
                    level,
                    batch,
                    target_size: target.len(),
                    near_size: near.len(),
                    skeleton_size,
                    redundant_size,
                    elapsed_seconds: cycle_start.elapsed().as_secs_f64(),
                });
            }
            let level_cycles = &cycle_reports[cycles_before..];
            let ranks = level_cycles
                .iter()
                .map(|report| report.skeleton_size)
                .collect::<Vec<_>>();
            let memory = factor_memory(&cycles, &diagonal);
            let process_memory = process_memory_snapshot();
            level_reports.push(LevelReport {
                level,
                boxes: cycles.len() - cycles_before,
                batches: plans.len(),
                active_dofs_before: active_before,
                active_dofs_after: active.iter().filter(|&&value| value).count(),
                elapsed_seconds: level_start.elapsed().as_secs_f64(),
                maximum_sample_rows_used: sample_rows,
                minimum_rank: ranks.iter().copied().min().unwrap_or(0),
                maximum_rank: ranks.iter().copied().max().unwrap_or(0),
                mean_rank: if ranks.is_empty() {
                    0.0
                } else {
                    ranks.iter().sum::<usize>() as f64 / ranks.len() as f64
                },
                retained_factor_bytes: memory.total_bytes,
                retained_id_bytes: memory.id_bytes,
                retained_elimination_bytes: memory.elimination_bytes,
                retained_diagonal_bytes: memory.diagonal_bytes,
                resident_memory_bytes: process_memory.resident_bytes,
                peak_resident_memory_bytes: process_memory.peak_resident_bytes,
                sample_cache_budget_bytes: 0,
                estimated_next_batch_temporary_bytes: 0,
            });
        }
        let active_indices = active
            .iter()
            .enumerate()
            .filter_map(|(index, &is_active)| is_active.then_some(index))
            .collect::<Vec<_>>();
        if !active_indices.is_empty() {
            let state = WorkingSampleProvider { block: &samples };
            let blocks = extract_sampled_near_blocks(
                &state,
                sample_rows,
                &active_indices,
                &active_indices,
                regularization,
                least_squares,
            )?;
            let mut final_block = blocks.target_by_near;
            // Average the independent Y and Z estimates of the final block.
            let half = Item::real(0.5).into();
            for row in 0..active_indices.len() {
                for column in 0..active_indices.len() {
                    final_block[[row, column]] =
                        half * (final_block[[row, column]] + blocks.near_by_target[[row, column]]);
                }
            }
            diagonal.push(
                IndexedDiagonalBlock::new(
                    dimension,
                    active_indices.clone(),
                    SquareBlock::lu(&final_block)
                        .map_err(|error| SampledCycleError::LinearAlgebra(error.to_string()))?,
                )
                .map_err(SampledCycleError::InvalidPlan)?,
            );
        }
        let apply_pool = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .stack_size(RSRS_THREAD_STACK_BYTES)
            .build()
            .map_err(|error| SampledCycleError::InvalidPlan(error.to_string()))?;
        let sample_buffer_bytes = sample_block_bytes(&samples);
        let factor_memory = factor_memory(&cycles, &diagonal);
        let total_seconds = total_start.elapsed().as_secs_f64();
        let factorization = Self {
            dimension,
            cycles,
            active_indices,
            diagonal,
            apply_pool,
        };
        let memory_after_factorization = process_memory_snapshot();
        let report = FactorizationReport {
            dimension,
            available_sample_rows: provider.available_rows(),
            used_sample_rows: sample_rows,
            maximum_sample_rows_used: sample_rows,
            required_sample_rows,
            loading_seconds,
            total_seconds,
            factorization_seconds: (total_seconds - loading_seconds).max(0.0),
            checkpoint_seconds: 0.0,
            workspace_read_seconds: 0.0,
            workspace_write_seconds: 0.0,
            workspace_compaction_seconds: 0.0,
            workspace_read_blocks: 0,
            workspace_write_blocks: 0,
            extraction_seconds: 0.0,
            resident_memory_before_loading_bytes: memory_before_loading.resident_bytes,
            resident_memory_after_loading_bytes: memory_after_loading.resident_bytes,
            resident_memory_after_factorization_bytes: memory_after_factorization.resident_bytes,
            peak_resident_memory_bytes: memory_after_factorization.peak_resident_bytes,
            final_active_dofs: factorization.active_indices.len(),
            sample_buffer_bytes,
            adaptive_memory_target_bytes: 0,
            minimum_sample_cache_budget_bytes: 0,
            maximum_sample_cache_budget_bytes: 0,
            peak_estimated_batch_temporary_bytes: 0,
            factor_memory,
            cycles: cycle_reports,
            batches: batch_reports,
            levels: level_reports,
        };
        Ok((factorization, report))
    }

    /// Production fixed-rank path. Conflict-free cycles in one planned batch
    /// are computed concurrently from the same immutable sample state; their
    /// disjoint sample updates are then committed in deterministic order.
    #[allow(clippy::too_many_arguments)]
    pub fn factorize_planned_with_report<Provider: SampleProvider<Item> + Sync>(
        provider: &Provider,
        sample_rows: usize,
        plan: &FactorizationPlan,
        id_method: IdMethod<Item::Real>,
        regularization: Regularization<Item::Real>,
        least_squares: RegularizedLeastSquaresMethod,
        rayon_threads: usize,
    ) -> Result<(Self, FactorizationReport), SampledCycleError>
    where
        Item: Send + Sync,
        Item::Real: Send + Sync,
    {
        Self::factorize_planned_with_report_and_symmetry(
            provider,
            sample_rows,
            plan,
            id_method,
            regularization,
            least_squares,
            rayon_threads,
            MatrixSymmetry::General,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn factorize_planned_with_report_and_symmetry<Provider: SampleProvider<Item> + Sync>(
        provider: &Provider,
        sample_rows: usize,
        plan: &FactorizationPlan,
        id_method: IdMethod<Item::Real>,
        regularization: Regularization<Item::Real>,
        least_squares: RegularizedLeastSquaresMethod,
        rayon_threads: usize,
        symmetry: MatrixSymmetry,
    ) -> Result<(Self, FactorizationReport), SampledCycleError>
    where
        Item: Send + Sync,
        Item::Real: Send + Sync,
    {
        let extraction = ExtractionOptions {
            solver: least_squares,
            regularization,
        };
        Self::factorize_planned_with_report_and_options(
            provider,
            sample_rows,
            plan,
            id_method,
            SampledFactorizationOptions {
                nullification: NullificationMethod::Projection {
                    solver: least_squares,
                    regularization,
                },
                near_extraction: extraction,
                diagonal_extraction: extraction,
                near_pivot: PivotOptions {
                    method: PivotMethod::Lu,
                    shift: Item::Real::zero(),
                },
                diagonal_pivot: PivotOptions {
                    method: PivotMethod::Lu,
                    shift: Item::Real::zero(),
                },
                snapshot_tile_columns: None,
                maximum_batch_workspace_bytes: None,
                tile_scheduling_policy: TileSchedulingPolicy::ParallelismFirst,
                reuse_worker_workspaces: true,
                rayon_threads_by_level: None,
            },
            rayon_threads,
            symmetry,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn factorize_planned_with_report_and_options<Provider: SampleProvider<Item> + Sync>(
        provider: &Provider,
        sample_rows: usize,
        plan: &FactorizationPlan,
        id_method: IdMethod<Item::Real>,
        options: SampledFactorizationOptions<Item>,
        rayon_threads: usize,
        symmetry: MatrixSymmetry,
    ) -> Result<(Self, FactorizationReport), SampledCycleError>
    where
        Item: Send + Sync,
        Item::Real: Send + Sync,
    {
        if provider.dimension() != plan.dimension {
            return Err(SampledCycleError::InvalidPlan(format!(
                "factorization plan dimension {} differs from provider dimension {}",
                plan.dimension,
                provider.dimension()
            )));
        }
        if provider.available_rows() < sample_rows {
            return Err(SampleError::InsufficientRows {
                requested: sample_rows,
                available: provider.available_rows(),
            }
            .into());
        }
        let memory_before_loading = process_memory_snapshot();
        let loading_start = Instant::now();
        let mut samples = provider
            .read_block(0, sample_rows)
            .map_err(|error| SampleError::Provider(error.to_string()))?;
        samples.validate()?;
        if provider.z_mode() == ZMode::Adjoint {
            if let Some(z_test) = samples.z_test.as_mut() {
                conjugate_in_place(z_test);
            }
            if let Some(z_sketch) = samples.z_sketch.as_mut() {
                conjugate_in_place(z_sketch);
            }
        }
        let loading_seconds = loading_start.elapsed().as_secs_f64();
        let memory_after_loading = process_memory_snapshot();
        let mut workspace = InMemorySampleWorkspace::new(samples)?;
        let (factorization, mut report) =
            Self::factorize_planned_workspace_with_report_and_options(
                &mut workspace,
                sample_rows,
                plan,
                id_method,
                options.clone(),
                rayon_threads,
                symmetry,
            )?;
        report.available_sample_rows = provider.available_rows();
        report.loading_seconds = loading_seconds;
        report.resident_memory_before_loading_bytes = memory_before_loading.resident_bytes;
        report.resident_memory_after_loading_bytes = memory_after_loading.resident_bytes;
        Ok((factorization, report))
    }

    /// Factorize directly against a mutable sample workspace. Disk-backed
    /// implementations keep the immutable raw cache separate, scatter joint
    /// batch deltas through a bounded LRU, and publish one compact checkpoint
    /// after every completed level.
    #[allow(clippy::too_many_arguments)]
    pub fn factorize_planned_workspace_with_report_and_options<Workspace>(
        workspace: &mut Workspace,
        sample_rows: usize,
        plan: &FactorizationPlan,
        id_method: IdMethod<Item::Real>,
        options: SampledFactorizationOptions<Item>,
        rayon_threads: usize,
        symmetry: MatrixSymmetry,
    ) -> Result<(Self, FactorizationReport), SampledCycleError>
    where
        Item: Send + Sync + serde::Serialize,
        Item::Real: Send + Sync,
        Workspace: MutableSampleWorkspace<Item>,
    {
        use rayon::prelude::*;

        if workspace.dimension() != plan.dimension {
            return Err(SampledCycleError::InvalidPlan(format!(
                "factorization plan dimension {} differs from workspace dimension {}",
                plan.dimension,
                workspace.dimension()
            )));
        }
        if workspace.rows() < sample_rows {
            return Err(SampleError::InsufficientRows {
                requested: sample_rows,
                available: workspace.rows(),
            }
            .into());
        }
        if sample_rows < plan.required_sample_rows {
            return Err(SampleError::InsufficientRows {
                requested: plan.required_sample_rows,
                available: sample_rows,
            }
            .into());
        }
        let total_start = Instant::now();
        let runtime_logging = runtime_logging_enabled();
        // Optional progress checkpointing is deliberately environment-gated
        // so existing callers and reports remain byte-for-byte compatible.
        // The transformed sample workspace is published by
        // `finish_level`; only then do we publish this control checkpoint.
        let checkpoint_store = std::env::var_os("RSRS_CHECKPOINT_PATH")
            .map(PathBuf::from)
            .map(CheckpointStore::new);
        let checkpoint_case =
            std::env::var("RSRS_CHECKPOINT_CASE").unwrap_or_else(|_| "unidentified".to_string());
        let mut checkpoint_io_seconds = 0.0;
        if runtime_logging {
            eprintln!("%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%");
            eprintln!(
                "RSRS factorization: dofs={} supplied_samples={} available_samples={} required_samples={}",
                workspace.dimension(),
                sample_rows,
                workspace.rows(),
                plan.required_sample_rows
            );
            eprintln!(
                "Sampling step. Using supplied test/sketch rows (no native sampling); y/z updates are applied in place."
            );
        }
        let memory_before_loading = process_memory_snapshot();
        let memory_after_loading = process_memory_snapshot();
        let dimension = workspace.dimension();
        let mut active = vec![true; dimension];
        let mut cycles = Vec::new();
        let mut diagonal = Vec::new();
        let resume_next_level = if let Some(path) = std::env::var_os("RSRS_RESUME_FACTOR_SNAPSHOT")
        {
            let snapshot = CheckpointStore::new(path)
                .read_payload::<SampledMultilevelFactorizationSnapshot<Item>>()
                .map_err(|error| SampledCycleError::InvalidPlan(error.to_string()))?;
            if snapshot.dimension != dimension {
                return Err(SampledCycleError::InvalidPlan(format!(
                    "resume factor snapshot dimension {} differs from workspace dimension {}",
                    snapshot.dimension, dimension
                )));
            }
            let next_level = std::env::var("RSRS_RESUME_NEXT_LEVEL")
                .ok()
                .and_then(|value| value.parse::<usize>().ok())
                .unwrap_or(0);
            let (restored_cycles, restored_active, restored_diagonal) =
                Self::restore_snapshot_parts(snapshot)?;
            cycles = restored_cycles;
            active = restored_active;
            diagonal = restored_diagonal;
            if runtime_logging {
                eprintln!(
                    "Resuming RSRS factorization at level {} with {} active DOFs and {} prior cycles",
                    next_level,
                    active.iter().filter(|&&value| value).count(),
                    cycles.len()
                );
            }
            next_level
        } else {
            0
        };
        let mut cycle_reports = Vec::new();
        let mut batch_reports = Vec::new();
        let mut level_reports = Vec::new();
        let mut inherited_ranks = HashMap::<usize, Vec<usize>>::new();
        let mut memory_states = Vec::<WorkspaceMemoryState>::new();
        let initial_estimate = estimate_level_batch_bytes::<Item>(
            plan.levels.first(),
            &active,
            sample_rows,
            workspace.has_z(),
        );
        if let Some(state) = workspace.rebalance_memory(WorkspaceMemoryContext {
            process_resident_bytes: current_process_resident_bytes(),
            retained_factor_bytes: 0,
            estimated_next_batch_bytes: initial_estimate,
        })? {
            memory_states.push(state);
        }

        for (level_position, planned_level) in plan.levels.iter().enumerate() {
            if planned_level.level < resume_next_level {
                continue;
            }
            let level_rayon_threads = options
                .rayon_threads_by_level
                .as_ref()
                .and_then(|schedule| schedule.get(level_position).copied())
                .unwrap_or(rayon_threads)
                .max(1);
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(level_rayon_threads)
                .stack_size(RSRS_THREAD_STACK_BYTES)
                .build()
                .map_err(|error| SampledCycleError::InvalidPlan(error.to_string()))?;
            // Keep one reusable numerical workspace per worker for this level.
            // Rebuilding the pool at the level barrier makes the schedule
            // explicit while preserving the fixed-pool path when no schedule
            // is supplied.
            let worker_workspaces = (0..pool.current_num_threads())
                .map(|_| Mutex::new(RegularizedLeastSquaresWorkspace::<Item>::default()))
                .collect::<Vec<_>>();
            let level_start = Instant::now();
            let active_before = active.iter().filter(|&&value| value).count();
            let cycles_before = cycles.len();
            if runtime_logging {
                let merged_boxes = planned_level
                    .batches
                    .iter()
                    .flat_map(|batch| batch.cycles.iter())
                    .filter(|cycle| cycle.parent_id.is_some())
                    .count();
                eprintln!("%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%");
                eprintln!(
                    "Current Level: {}. Indices supplied by the factorization plan",
                    planned_level.level
                );
                eprintln!("Number of merged boxes: {merged_boxes}");
            }
            let mut next_inherited_ranks = HashMap::<usize, Vec<usize>>::new();
            for (batch_index, batch) in planned_level.batches.iter().enumerate() {
                let batch_started = Instant::now();
                let cycle_reports_before = cycle_reports.len();
                let active_batch_before = active.iter().filter(|&&value| value).count();
                let tasks = batch
                    .cycles
                    .iter()
                    .filter_map(|cycle_plan| {
                        let target = filter_active(&cycle_plan.target_indices, &active);
                        if target.len() < 2 {
                            return None;
                        }
                        let selected_rank = inherited_ranks
                            .get(&cycle_plan.box_id)
                            .and_then(|ranks| inherited_rank(plan.parent_rank_policy, ranks));
                        let rank_selection = selected_rank
                            .map(crate::interpolative_decomposition::IdRankSelection::Fixed)
                            .unwrap_or_else(|| configured_rank::<Item>(plan.rank_selection));
                        if let crate::interpolative_decomposition::IdRankSelection::Fixed(rank) =
                            rank_selection
                        {
                            if rank == 0 || target.len() <= rank {
                                return None;
                            }
                        }
                        let mut near = filter_active(&cycle_plan.near_indices, &active);
                        near.extend(target.iter().copied());
                        near.sort_unstable();
                        near.dedup();
                        Some((
                            target,
                            near,
                            rank_selection,
                            cycle_plan
                                .sample_rows
                                .unwrap_or(sample_rows)
                                .min(sample_rows),
                            cycle_plan.parent_id,
                        ))
                    })
                    .collect::<Vec<_>>();
                let max_sample_rows = tasks
                    .iter()
                    .map(|(_, _, _, local_sample_rows, _)| *local_sample_rows)
                    .max()
                    .unwrap_or(0);
                let task_columns = tasks
                    .iter()
                    .map(|(_, near, _, _, _)| near.clone())
                    .collect::<Vec<_>>();
                let task_sample_rows = tasks
                    .iter()
                    .map(|(_, _, _, local_sample_rows, _)| *local_sample_rows)
                    .collect::<Vec<_>>();
                let task_storage_blocks = task_columns
                    .iter()
                    .map(|columns| workspace.storage_blocks_for_columns(columns))
                    .collect::<Result<Vec<_>, _>>()?;
                let snapshot_column_limit = effective_snapshot_column_limit::<Item>(
                    &options,
                    max_sample_rows,
                    workspace.has_z(),
                );
                let task_tiles = partition_snapshot_tiles(
                    &task_columns,
                    &task_storage_blocks,
                    snapshot_column_limit,
                );
                let task_tile_waves = partition_tile_waves::<Item>(
                    &task_columns,
                    &task_sample_rows,
                    &task_tiles,
                    workspace.has_z(),
                    options.maximum_batch_workspace_bytes,
                    options.tile_scheduling_policy,
                );
                let id_snapshot_tiles = task_tiles.len();
                let id_snapshot_waves = task_tile_waves.len();
                let mut maximum_concurrent_snapshot_tiles =
                    task_tile_waves.iter().map(Vec::len).max().unwrap_or(0);
                let mut maximum_concurrent_snapshot_bytes = task_tile_waves
                    .iter()
                    .map(|wave| {
                        wave.iter()
                            .map(|&tile_index| {
                                tile_snapshot_bytes::<Item>(
                                    &task_columns,
                                    &task_sample_rows,
                                    &task_tiles[tile_index],
                                    workspace.has_z(),
                                )
                            })
                            .sum::<usize>() as u64
                    })
                    .max()
                    .unwrap_or(0);
                let mut maximum_snapshot_columns = task_tiles
                    .iter()
                    .map(|tile| tile_snapshot_columns(&task_columns, tile).len())
                    .max()
                    .unwrap_or(0);
                let id_started = Instant::now();
                let mut prepared = Vec::new();
                for wave in &task_tile_waves {
                    let mut wave_jobs = Vec::new();
                    for &tile_index in wave {
                        let tile = &task_tiles[tile_index];
                        let snapshot_columns = tile_snapshot_columns(&task_columns, tile);
                        let tile_sample_rows = tile
                            .iter()
                            .map(|&task_index| tasks[task_index].3)
                            .max()
                            .unwrap_or(0);
                        let state =
                            Arc::new(workspace.snapshot(tile_sample_rows, &snapshot_columns)?);
                        wave_jobs.extend(
                            tile.iter()
                                .map(|&task_index| (task_index, Arc::clone(&state))),
                        );
                    }
                    let mut wave_prepared = pool.install(|| {
                        wave_jobs
                            .into_par_iter()
                            .map(|(task_index, state)| {
                                let (
                                    target,
                                    near,
                                    rank_selection,
                                    local_sample_rows,
                                    parent_id,
                                ) = &tasks[task_index];
                                let started = Instant::now();
                                let prepared = match with_worker_workspace(
                                    options.reuse_worker_workspaces,
                                    &worker_workspaces,
                                    |workspace| {
                                        SampledSkeletonizationCycle::prepare_ranked_with_options_and_workspace(
                                            state.as_ref(),
                                            *local_sample_rows,
                                            target,
                                            near,
                                            *rank_selection,
                                            id_method,
                                            options.clone(),
                                            symmetry,
                                            workspace,
                                        )
                                    },
                                ) {
                                        Ok(prepared) => prepared,
                                        Err(SampledCycleError::NotCompressible { .. }) => {
                                            return Ok(None);
                                        }
                                        Err(error) => return Err(error),
                                };
                                Ok::<_, SampledCycleError>(Some((
                                    task_index,
                                    prepared,
                                    near.clone(),
                                    *local_sample_rows,
                                    target.len(),
                                    near.len(),
                                    started.elapsed().as_secs_f64(),
                                    *parent_id,
                                )))
                            })
                            .collect::<Result<Vec<_>, _>>()
                    })?;
                    prepared.extend(wave_prepared.drain(..).flatten());
                }
                prepared.sort_unstable_by_key(|(task_index, ..)| *task_index);
                let id_seconds = id_started.elapsed().as_secs_f64();
                let memory_after_id = process_memory_snapshot();
                // Historical joint factorization commits the whole ID batch
                // before it extracts any near block for the LU stage.
                let id_update_started = Instant::now();
                let prepared_cycles = prepared
                    .iter()
                    .map(|(_, cycle, _, _, _, _, _, _)| cycle)
                    .collect::<Vec<_>>();
                parallel_update_prepared_id_workspace(
                    &pool,
                    &prepared_cycles,
                    workspace,
                    sample_rows,
                )?;
                let id_update_seconds = id_update_started.elapsed().as_secs_f64();
                let memory_after_id_update = process_memory_snapshot();
                let near_extraction_started = Instant::now();
                let prepared_columns = prepared
                    .iter()
                    .map(|(_, _, near, _, _, _, _, _)| near.clone())
                    .collect::<Vec<_>>();
                let prepared_sample_rows = prepared
                    .iter()
                    .map(|(_, _, _, local_sample_rows, _, _, _, _)| *local_sample_rows)
                    .collect::<Vec<_>>();
                let prepared_storage_blocks = prepared_columns
                    .iter()
                    .map(|columns| workspace.storage_blocks_for_columns(columns))
                    .collect::<Result<Vec<_>, _>>()?;
                let prepared_tiles = partition_snapshot_tiles(
                    &prepared_columns,
                    &prepared_storage_blocks,
                    snapshot_column_limit,
                );
                let prepared_tile_waves = partition_tile_waves::<Item>(
                    &prepared_columns,
                    &prepared_sample_rows,
                    &prepared_tiles,
                    workspace.has_z(),
                    options.maximum_batch_workspace_bytes,
                    options.tile_scheduling_policy,
                );
                let near_snapshot_tiles = prepared_tiles.len();
                let near_snapshot_waves = prepared_tile_waves.len();
                maximum_concurrent_snapshot_tiles = maximum_concurrent_snapshot_tiles
                    .max(prepared_tile_waves.iter().map(Vec::len).max().unwrap_or(0));
                maximum_concurrent_snapshot_bytes = maximum_concurrent_snapshot_bytes.max(
                    prepared_tile_waves
                        .iter()
                        .map(|wave| {
                            wave.iter()
                                .map(|&tile_index| {
                                    tile_snapshot_bytes::<Item>(
                                        &prepared_columns,
                                        &prepared_sample_rows,
                                        &prepared_tiles[tile_index],
                                        workspace.has_z(),
                                    )
                                })
                                .sum::<usize>() as u64
                        })
                        .max()
                        .unwrap_or(0),
                );
                maximum_snapshot_columns = maximum_snapshot_columns.max(
                    prepared_tiles
                        .iter()
                        .map(|tile| tile_snapshot_columns(&prepared_columns, tile).len())
                        .max()
                        .unwrap_or(0),
                );
                let mut computed = Vec::with_capacity(prepared.len());
                let mut prepared_slots = prepared.into_iter().map(Some).collect::<Vec<_>>();
                for wave in &prepared_tile_waves {
                    let mut wave_jobs = Vec::new();
                    for &tile_index in wave {
                        let tile = &prepared_tiles[tile_index];
                        let snapshot_columns = tile_snapshot_columns(&prepared_columns, tile);
                        let tile_sample_rows = tile
                            .iter()
                            .map(|&prepared_index| {
                                prepared_slots[prepared_index]
                                    .as_ref()
                                    .expect("a prepared cycle belongs to exactly one tile")
                                    .3
                            })
                            .max()
                            .unwrap_or(0);
                        let state =
                            Arc::new(workspace.snapshot(tile_sample_rows, &snapshot_columns)?);
                        wave_jobs.extend(tile.iter().map(|&prepared_index| {
                            (
                                prepared_slots[prepared_index]
                                    .take()
                                    .expect("a prepared cycle belongs to exactly one tile"),
                                Arc::clone(&state),
                            )
                        }));
                    }
                    let mut wave_computed = pool.install(|| {
                        wave_jobs
                            .into_par_iter()
                            .map(
                                |((
                                     task_index,
                                     prepared_cycle,
                                     near,
                                     local_sample_rows,
                                     target_size,
                                     near_size,
                                     id_seconds,
                                     parent_id,
                                 ), state)| {
                                    let started = Instant::now();
                                    let cycle = with_worker_workspace(
                                        options.reuse_worker_workspaces,
                                        &worker_workspaces,
                                        |workspace| {
                                            SampledSkeletonizationCycle::finish_after_id_with_workspace(
                                                state.as_ref(),
                                                local_sample_rows,
                                                prepared_cycle,
                                                &near,
                                                options.clone(),
                                                workspace,
                                            )
                                        },
                                    )?;
                                    Ok::<_, SampledCycleError>((
                                        task_index,
                                        cycle,
                                        target_size,
                                        near_size,
                                        id_seconds + started.elapsed().as_secs_f64(),
                                        parent_id,
                                    ))
                                },
                            )
                            .collect::<Result<Vec<_>, _>>()
                    })?;
                    computed.append(&mut wave_computed);
                }
                computed.sort_unstable_by_key(|(task_index, ..)| *task_index);
                let computed = computed
                    .into_iter()
                    .map(|(_, cycle, target_size, near_size, seconds, parent_id)| {
                        (cycle, target_size, near_size, seconds, parent_id)
                    })
                    .collect::<Vec<_>>();
                let near_extraction_seconds = near_extraction_started.elapsed().as_secs_f64();
                let memory_after_near_extraction = process_memory_snapshot();
                // Keep the batch intact through the LU stage, matching the
                // historical joint cycle. Every LU factor below observes the
                // same post-ID sample state; no LU update or active-set change
                // is visible while another factor in this batch is extracted.
                let mut completed_batch = Vec::with_capacity(computed.len());
                for (cycle, target_size, near_size, elapsed_seconds, parent_id) in computed {
                    let skeleton_size = cycle.skeleton_indices().len();
                    let redundant = cycle.redundant_indices().to_vec();
                    let redundant_size = redundant.len();
                    diagonal.push(
                        IndexedDiagonalBlock::new(
                            dimension,
                            redundant.clone(),
                            SquareBlock::from_pivot_method(
                                cycle.diagonal_block(),
                                options.diagonal_pivot.method,
                                options.diagonal_pivot.shift,
                            )
                            .map_err(|error| SampledCycleError::LinearAlgebra(error.to_string()))?,
                        )
                        .map_err(SampledCycleError::InvalidPlan)?,
                    );
                    cycle_reports.push(CycleReport {
                        level: planned_level.level,
                        batch: batch_index,
                        target_size,
                        near_size,
                        skeleton_size,
                        redundant_size,
                        elapsed_seconds,
                    });
                    completed_batch.push((cycle, redundant, parent_id));
                }

                // Historical `joint_id_and_lu` forms the complete commutative
                // LU batch, applies that batch to the sketches, and only then
                // removes its redundant DOFs from all subsequent near fields.
                // Applying the independent indexed factors in deterministic
                // order is algebraically the same batch application.
                let lu_update_started = Instant::now();
                let completed_cycles = completed_batch
                    .iter()
                    .map(|(cycle, _, _)| cycle)
                    .collect::<Vec<_>>();
                parallel_update_completed_lu_workspace(
                    &pool,
                    &completed_cycles,
                    workspace,
                    sample_rows,
                )?;
                let lu_update_seconds = lu_update_started.elapsed().as_secs_f64();
                let memory_after_lu_update = process_memory_snapshot();
                let completed_cycles = completed_batch.len();
                for (_, redundant, _) in &completed_batch {
                    for &index in redundant {
                        debug_assert!(active[index], "a batch eliminated one DOF twice");
                        active[index] = false;
                    }
                }
                let active_batch_after = active.iter().filter(|&&value| value).count();
                for (cycle, _, parent_id) in completed_batch {
                    if let Some(parent_id) = parent_id {
                        next_inherited_ranks
                            .entry(parent_id)
                            .or_default()
                            .push(cycle.skeleton_indices().len());
                    }
                    cycles.push(ExecutedSampledCycle {
                        level: planned_level.level,
                        batch: batch_index,
                        cycle,
                    });
                }
                let retained_memory = factor_memory(&cycles, &diagonal);
                let process_memory = process_memory_snapshot();
                batch_reports.push(BatchReport {
                    level: planned_level.level,
                    batch: batch_index,
                    cycles: completed_cycles,
                    active_dofs_before: active_batch_before,
                    active_dofs_after: active_batch_after,
                    eliminated_dofs: active_batch_before - active_batch_after,
                    max_sample_rows,
                    id_snapshot_tiles,
                    near_snapshot_tiles,
                    id_snapshot_waves,
                    near_snapshot_waves,
                    maximum_concurrent_snapshot_tiles,
                    maximum_concurrent_snapshot_bytes,
                    maximum_snapshot_columns,
                    id_seconds,
                    id_update_seconds,
                    near_extraction_seconds,
                    lu_update_seconds,
                    elapsed_seconds: batch_started.elapsed().as_secs_f64(),
                    retained_factor_bytes: retained_memory.total_bytes,
                    resident_memory_after_id_bytes: memory_after_id.resident_bytes,
                    peak_resident_memory_after_id_bytes: memory_after_id.peak_resident_bytes,
                    resident_memory_after_id_update_bytes: memory_after_id_update.resident_bytes,
                    peak_resident_memory_after_id_update_bytes: memory_after_id_update
                        .peak_resident_bytes,
                    resident_memory_after_near_extraction_bytes: memory_after_near_extraction
                        .resident_bytes,
                    peak_resident_memory_after_near_extraction_bytes: memory_after_near_extraction
                        .peak_resident_bytes,
                    resident_memory_after_lu_update_bytes: memory_after_lu_update.resident_bytes,
                    peak_resident_memory_after_lu_update_bytes: memory_after_lu_update
                        .peak_resident_bytes,
                    resident_memory_bytes: process_memory.resident_bytes,
                    peak_resident_memory_bytes: process_memory.peak_resident_bytes,
                });
                if runtime_logging {
                    let batch_cycles = &cycle_reports[cycle_reports_before..];
                    eprintln!(
                        "[rsrs][batch] level={} batch={} boxes={} dofs={}->{}",
                        planned_level.level,
                        batch_index,
                        completed_cycles,
                        active_batch_before,
                        active_batch_after
                    );
                    eprintln!(
                        "  sizes: target={} near={} sketch={} residual={} samples={}",
                        batch_cycles
                            .iter()
                            .map(|report| report.target_size)
                            .sum::<usize>(),
                        batch_cycles
                            .iter()
                            .map(|report| report.near_size)
                            .sum::<usize>(),
                        batch_cycles
                            .iter()
                            .map(|report| report.skeleton_size)
                            .sum::<usize>(),
                        batch_cycles
                            .iter()
                            .map(|report| report.redundant_size)
                            .sum::<usize>(),
                        max_sample_rows
                    );
                    eprintln!(
                        "  times: id={:.3}s near={:.3}s lu={:.3}s batch={:.3}s total={:.3}s",
                        id_seconds,
                        near_extraction_seconds,
                        lu_update_seconds,
                        batch_started.elapsed().as_secs_f64(),
                        total_start.elapsed().as_secs_f64()
                    );
                }
            }
            inherited_ranks = next_inherited_ranks;
            let active_columns = active
                .iter()
                .enumerate()
                .filter_map(|(index, &is_active)| is_active.then_some(index))
                .collect::<Vec<_>>();
            workspace.finish_level(planned_level.level, &active_columns)?;
            let level_cycles = &cycle_reports[cycles_before..];
            let ranks = level_cycles
                .iter()
                .map(|report| report.skeleton_size)
                .collect::<Vec<_>>();
            let maximum_sample_rows_used = batch_reports
                .iter()
                .filter(|report| report.level == planned_level.level)
                .map(|report| report.max_sample_rows)
                .max()
                .unwrap_or(0);
            let memory = factor_memory(&cycles, &diagonal);
            let next_estimate = estimate_level_batch_bytes::<Item>(
                plan.levels.get(level_position + 1),
                &active,
                sample_rows,
                workspace.has_z(),
            );
            let memory_state = workspace.rebalance_memory(WorkspaceMemoryContext {
                process_resident_bytes: current_process_resident_bytes(),
                retained_factor_bytes: memory.total_bytes,
                estimated_next_batch_bytes: next_estimate,
            })?;
            if let Some(state) = memory_state {
                memory_states.push(state);
            }
            let process_memory = process_memory_snapshot();
            level_reports.push(LevelReport {
                level: planned_level.level,
                boxes: cycles.len() - cycles_before,
                batches: planned_level.batches.len(),
                active_dofs_before: active_before,
                active_dofs_after: active.iter().filter(|&&value| value).count(),
                elapsed_seconds: level_start.elapsed().as_secs_f64(),
                maximum_sample_rows_used,
                minimum_rank: ranks.iter().copied().min().unwrap_or(0),
                maximum_rank: ranks.iter().copied().max().unwrap_or(0),
                mean_rank: if ranks.is_empty() {
                    0.0
                } else {
                    ranks.iter().sum::<usize>() as f64 / ranks.len() as f64
                },
                retained_factor_bytes: memory.total_bytes,
                retained_id_bytes: memory.id_bytes,
                retained_elimination_bytes: memory.elimination_bytes,
                retained_diagonal_bytes: memory.diagonal_bytes,
                resident_memory_bytes: process_memory.resident_bytes,
                peak_resident_memory_bytes: process_memory.peak_resident_bytes,
                sample_cache_budget_bytes: memory_state
                    .map(|state| state.cache_budget_bytes)
                    .unwrap_or(0),
                estimated_next_batch_temporary_bytes: next_estimate,
            });
            if let Some(store) = checkpoint_store.as_ref() {
                let checkpoint_started = Instant::now();
                let active_columns = active
                    .iter()
                    .enumerate()
                    .filter_map(|(index, &is_active)| is_active.then_some(index))
                    .collect::<Vec<_>>();
                let mut checkpoint = StreamingCheckpoint::new(dimension, &checkpoint_case);
                checkpoint.completed_level = planned_level.level;
                checkpoint.next_level = planned_level.level.saturating_add(1);
                checkpoint.active_columns = active_columns;
                checkpoint.available_y_rows = workspace.rows();
                checkpoint.available_z_rows = if workspace.has_z() {
                    workspace.rows()
                } else {
                    0
                };
                checkpoint.consumed_y_rows = maximum_sample_rows_used;
                checkpoint.consumed_z_rows = if workspace.has_z() {
                    maximum_sample_rows_used
                } else {
                    0
                };
                checkpoint.factorization_seconds = total_start.elapsed().as_secs_f64();
                checkpoint.resident_memory_bytes = process_memory.resident_bytes;
                checkpoint.peak_resident_memory_bytes = process_memory.peak_resident_bytes;
                checkpoint.workspace = Some("published_by_sample_workspace".to_string());
                checkpoint.workspace_generation = Some(planned_level.level as u64 + 1);
                // Publish the factor state before the control checkpoint. The
                // latter is the commit marker: a reader will never observe a
                // checkpoint referring to a factor file that was only partly
                // written.
                let factor_path = store.path().with_file_name(format!(
                    "{}.level{}.factor.json",
                    store
                        .path()
                        .file_stem()
                        .and_then(|name| name.to_str())
                        .unwrap_or("rsrs-checkpoint"),
                    planned_level.level
                ));
                let factor_store = CheckpointStore::new(&factor_path);
                let factor_snapshot = Self::snapshot_parts(dimension, &cycles, &active, &diagonal)?;
                factor_store
                    .write_payload(&factor_snapshot)
                    .map_err(|error| {
                        SampledCycleError::InvalidPlan(format!(
                            "failed to publish RSRS factor snapshot {}: {error}",
                            factor_path.display()
                        ))
                    })?;
                checkpoint.factor_snapshot = Some(factor_path.to_string_lossy().into_owned());
                store.write(&checkpoint).map_err(|error| {
                    SampledCycleError::InvalidPlan(format!(
                        "failed to publish RSRS checkpoint {}: {error}",
                        store.path().display()
                    ))
                })?;
                checkpoint.checkpoint_seconds = checkpoint_started.elapsed().as_secs_f64();
                checkpoint_io_seconds += checkpoint.checkpoint_seconds;
                if runtime_logging {
                    eprintln!(
                        "[rsrs][checkpoint] level={} active_dofs={} path={}",
                        planned_level.level,
                        checkpoint.active_columns.len(),
                        store.path().display()
                    );
                }
            }
            if runtime_logging {
                if let Some(level) = level_reports.last() {
                    let level_cycles = &cycle_reports[cycles_before..];
                    let rank_stddev = if level_cycles.is_empty() {
                        0.0
                    } else {
                        (level_cycles
                            .iter()
                            .map(|report| {
                                let delta = report.skeleton_size as f64 - level.mean_rank;
                                delta * delta
                            })
                            .sum::<f64>()
                            / level_cycles.len() as f64)
                            .sqrt()
                    };
                    eprintln!(
                        "[rsrs][level] level={} boxes={} batches={} dofs={}->{}",
                        level.level,
                        level.boxes,
                        level.batches,
                        level.active_dofs_before,
                        level.active_dofs_after
                    );
                    eprintln!(
                        "  sizes: target={} near={} sketch={} residual={} samples={}",
                        level_cycles
                            .iter()
                            .map(|report| report.target_size)
                            .sum::<usize>(),
                        level_cycles
                            .iter()
                            .map(|report| report.near_size)
                            .sum::<usize>(),
                        level_cycles
                            .iter()
                            .map(|report| report.skeleton_size)
                            .sum::<usize>(),
                        level_cycles
                            .iter()
                            .map(|report| report.redundant_size)
                            .sum::<usize>(),
                        level.maximum_sample_rows_used
                    );
                    eprintln!(
                        "  ranks: {}..{} mean={:.2} std={:.2}; times: level={:.3}s total={:.3}s",
                        level.minimum_rank,
                        level.maximum_rank,
                        level.mean_rank,
                        rank_stddev,
                        level.elapsed_seconds,
                        total_start.elapsed().as_secs_f64()
                    );
                    eprintln!(
                        "  memory: factors={}B resident={}B peak={}B",
                        level.retained_factor_bytes,
                        level.resident_memory_bytes,
                        level.peak_resident_memory_bytes
                    );
                    eprintln!("End level cycle. Summary:");
                    eprintln!("-------------------------");
                    eprintln!(
                        "Elapsed time: {:.3} s; box count: {}; active DOFs: {} -> {}; ranks: {}..{} (mean {:.2}, std {:.2})",
                        level.elapsed_seconds,
                        level.boxes,
                        level.active_dofs_before,
                        level.active_dofs_after,
                        level.minimum_rank,
                        level.maximum_rank,
                        level.mean_rank,
                        rank_stddev
                    );
                }
            }
        }

        let active_indices = active
            .iter()
            .enumerate()
            .filter_map(|(index, &is_active)| is_active.then_some(index))
            .collect::<Vec<_>>();
        let extraction_started = Instant::now();
        if !active_indices.is_empty() {
            let state = workspace.snapshot(sample_rows, &active_indices)?;
            let blocks = extract_sampled_near_blocks_with_symmetry(
                &state,
                sample_rows,
                &active_indices,
                &active_indices,
                options.diagonal_extraction.regularization,
                options.diagonal_extraction.solver,
                symmetry,
            )?;
            let mut final_block = blocks.target_by_near;
            let half = Item::real(0.5).into();
            for row in 0..active_indices.len() {
                for column in 0..active_indices.len() {
                    final_block[[row, column]] =
                        half * (final_block[[row, column]] + blocks.near_by_target[[row, column]]);
                }
            }
            diagonal.push(
                IndexedDiagonalBlock::new(
                    dimension,
                    active_indices.clone(),
                    SquareBlock::from_pivot_method(
                        &final_block,
                        options.diagonal_pivot.method,
                        options.diagonal_pivot.shift,
                    )
                    .map_err(|error| SampledCycleError::LinearAlgebra(error.to_string()))?,
                )
                .map_err(SampledCycleError::InvalidPlan)?,
            );
        }
        let extraction_seconds = extraction_started.elapsed().as_secs_f64();
        if runtime_logging {
            eprintln!(
                "Extraction time: {:.3} s ({:.3} ms)",
                extraction_seconds,
                extraction_seconds * 1.0e3
            );
        }
        workspace.release_resident()?;
        let maximum_sample_rows_used = batch_reports
            .iter()
            .map(|report| report.max_sample_rows)
            .max()
            .unwrap_or(0);
        let sample_buffer_bytes = workspace.peak_resident_bytes();
        let factor_memory = factor_memory(&cycles, &diagonal);
        let apply_pool = rayon::ThreadPoolBuilder::new()
            .num_threads(rayon_threads.max(1))
            .stack_size(RSRS_THREAD_STACK_BYTES)
            .build()
            .map_err(|error| SampledCycleError::InvalidPlan(error.to_string()))?;
        let factorization = Self {
            dimension,
            cycles,
            active_indices,
            diagonal,
            apply_pool,
        };
        let memory_after_factorization = process_memory_snapshot();
        let adaptive_memory_target_bytes = memory_states
            .iter()
            .map(|state| state.total_memory_target_bytes)
            .max()
            .unwrap_or(0);
        let minimum_sample_cache_budget_bytes = memory_states
            .iter()
            .map(|state| state.cache_budget_bytes)
            .min()
            .unwrap_or(0);
        let maximum_sample_cache_budget_bytes = memory_states
            .iter()
            .map(|state| state.cache_budget_bytes)
            .max()
            .unwrap_or(0);
        let peak_estimated_batch_temporary_bytes = memory_states
            .iter()
            .map(|state| state.estimated_next_batch_bytes)
            .max()
            .unwrap_or(0);
        let workspace_io = workspace.io_statistics();
        let total_seconds = total_start.elapsed().as_secs_f64();
        let io_seconds = checkpoint_io_seconds
            + workspace_io.read_seconds
            + workspace_io.write_seconds
            + workspace_io.compaction_seconds;
        let report = FactorizationReport {
            dimension,
            available_sample_rows: workspace.rows(),
            used_sample_rows: sample_rows,
            maximum_sample_rows_used,
            required_sample_rows: plan.required_sample_rows,
            loading_seconds: 0.0,
            total_seconds,
            factorization_seconds: (total_seconds - io_seconds).max(0.0),
            checkpoint_seconds: checkpoint_io_seconds,
            workspace_read_seconds: workspace_io.read_seconds,
            workspace_write_seconds: workspace_io.write_seconds,
            workspace_compaction_seconds: workspace_io.compaction_seconds,
            workspace_read_blocks: workspace_io.read_blocks,
            workspace_write_blocks: workspace_io.write_blocks,
            extraction_seconds,
            resident_memory_before_loading_bytes: memory_before_loading.resident_bytes,
            resident_memory_after_loading_bytes: memory_after_loading.resident_bytes,
            resident_memory_after_factorization_bytes: memory_after_factorization.resident_bytes,
            peak_resident_memory_bytes: memory_after_factorization.peak_resident_bytes,
            final_active_dofs: factorization.active_indices.len(),
            sample_buffer_bytes,
            adaptive_memory_target_bytes,
            minimum_sample_cache_budget_bytes,
            maximum_sample_cache_budget_bytes,
            peak_estimated_batch_temporary_bytes,
            factor_memory,
            cycles: cycle_reports,
            batches: batch_reports,
            levels: level_reports,
        };
        if runtime_logging {
            let sampling_ms = report.loading_seconds * 1.0e3;
            let factorization_ms = report.factorization_seconds * 1.0e3;
            eprintln!(
                "Total elapsed time: {:.3} s ({} ms for loading, {:.0} ms numerical RSRS, {:.0} ms workspace/checkpoint I/O), with {} active samples",
                report.total_seconds,
                sampling_ms.round() as u128,
                factorization_ms,
                (report.total_seconds - report.loading_seconds - report.factorization_seconds) * 1.0e3,
                report.maximum_sample_rows_used
            );
            eprintln!(
                "Memory maxima: sample buffer ~= {} bytes, factors ~= {} bytes, peak resident ~= {} bytes",
                report.sample_buffer_bytes,
                report.factor_memory.total_bytes,
                report.peak_resident_memory_bytes
            );
            eprintln!("%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%");
        }
        Ok((factorization, report))
    }

    pub fn dimension(&self) -> usize {
        self.dimension
    }
    pub fn cycles(&self) -> &[ExecutedSampledCycle<Item>] {
        &self.cycles
    }
    pub fn active_indices(&self) -> &[usize] {
        &self.active_indices
    }

    /// Ranges of consecutive cycles belonging to one historical joint batch.
    /// Batch boundaries are part of the factorization: all IDs in a batch are
    /// applied before any LU factor from that batch.
    fn joint_batch_ranges(&self) -> Vec<std::ops::Range<usize>> {
        let mut ranges = Vec::new();
        let mut first = 0;
        while first < self.cycles.len() {
            let level = self.cycles[first].level;
            let batch = self.cycles[first].batch;
            let mut end = first + 1;
            while end < self.cycles.len()
                && self.cycles[end].level == level
                && self.cycles[end].batch == batch
            {
                end += 1;
            }
            ranges.push(first..end);
            first = end;
        }
        ranges
    }

    /// Apply the factorized approximation or its inverse to one or more RHSs.
    pub fn apply(
        &self,
        input: &DynArray<Item, 2>,
        mode: FactorMode,
        inverse: bool,
    ) -> Result<DynArray<Item, 2>, SampledCycleError>
    where
        Item: Send + Sync,
    {
        assert_eq!(input.shape()[0], self.dimension);
        match mode {
            FactorMode::NoTrans => self.apply_left(input, inverse),
            FactorMode::Transpose | FactorMode::Adjoint => {
                let conjugate = mode == FactorMode::Adjoint;
                let mut rows = transpose_copy(input, conjugate);
                self.apply_right(&mut rows, inverse)?;
                Ok(transpose_copy(&rows, conjugate))
            }
            FactorMode::Conjugate => {
                let mut conjugated = copy_matrix(input);
                conjugate_in_place(&mut conjugated);
                let mut result = self.apply_left(&conjugated, inverse)?;
                conjugate_in_place(&mut result);
                Ok(result)
            }
        }
    }

    fn apply_left(
        &self,
        input: &DynArray<Item, 2>,
        inverse: bool,
    ) -> Result<DynArray<Item, 2>, SampledCycleError>
    where
        Item: Send + Sync,
    {
        let mut result = copy_matrix(input);
        let batches = self.joint_batch_ranges();
        if !inverse {
            for batch in &batches {
                self.apply_left_batch(
                    &mut result,
                    batch.clone(),
                    CycleFactor::Id,
                    FactorMode::Transpose,
                    false,
                )?;
                self.apply_left_batch(
                    &mut result,
                    batch.clone(),
                    CycleFactor::Upper,
                    FactorMode::NoTrans,
                    false,
                )?;
            }
            self.apply_diagonal_left(&mut result, FactorMode::NoTrans, false)?;
            for batch in batches.iter().rev() {
                self.apply_left_batch(
                    &mut result,
                    batch.clone(),
                    CycleFactor::Lower,
                    FactorMode::NoTrans,
                    false,
                )?;
                self.apply_left_batch(
                    &mut result,
                    batch.clone(),
                    CycleFactor::Id,
                    FactorMode::NoTrans,
                    false,
                )?;
            }
        } else {
            for batch in &batches {
                self.apply_left_batch(
                    &mut result,
                    batch.clone(),
                    CycleFactor::Id,
                    FactorMode::NoTrans,
                    true,
                )?;
                self.apply_left_batch(
                    &mut result,
                    batch.clone(),
                    CycleFactor::Lower,
                    FactorMode::NoTrans,
                    true,
                )?;
            }
            self.apply_diagonal_left(&mut result, FactorMode::NoTrans, true)?;
            for batch in batches.iter().rev() {
                self.apply_left_batch(
                    &mut result,
                    batch.clone(),
                    CycleFactor::Upper,
                    FactorMode::NoTrans,
                    true,
                )?;
                self.apply_left_batch(
                    &mut result,
                    batch.clone(),
                    CycleFactor::Id,
                    FactorMode::Transpose,
                    true,
                )?;
            }
        }
        Ok(result)
    }

    fn apply_left_batch(
        &self,
        target: &mut DynArray<Item, 2>,
        batch: std::ops::Range<usize>,
        factor: CycleFactor,
        mode: FactorMode,
        inverse: bool,
    ) -> Result<(), SampledCycleError>
    where
        Item: Send + Sync,
    {
        use rayon::prelude::*;
        let input: &DynArray<Item, 2> = target;
        let updates = self.apply_pool.install(|| {
            self.cycles[batch]
                .par_iter()
                .map(|executed| match factor {
                    CycleFactor::Id => Ok(executed.cycle.id_left_update(input, mode, inverse)),
                    CycleFactor::Lower => executed.cycle.lower_left_update(input, mode, inverse),
                    CycleFactor::Upper => executed.cycle.upper_left_update(input, mode, inverse),
                })
                .collect::<Result<Vec<_>, _>>()
        })?;
        for update in updates {
            commit_left_update(target, update);
        }
        Ok(())
    }

    fn apply_diagonal_left(
        &self,
        target: &mut DynArray<Item, 2>,
        mode: FactorMode,
        inverse: bool,
    ) -> Result<(), SampledCycleError>
    where
        Item: Send + Sync,
    {
        use rayon::prelude::*;
        let input: &DynArray<Item, 2> = target;
        let updates = self.apply_pool.install(|| {
            self.diagonal
                .par_iter()
                .map(|block| {
                    block
                        .left_update(input, mode, inverse)
                        .map_err(|error| SampledCycleError::LinearAlgebra(error.to_string()))
                })
                .collect::<Result<Vec<_>, _>>()
        })?;
        for update in updates {
            commit_left_update(target, update);
        }
        Ok(())
    }

    fn apply_right(
        &self,
        result: &mut DynArray<Item, 2>,
        inverse: bool,
    ) -> Result<(), SampledCycleError>
    where
        Item: Send + Sync,
    {
        let batches = self.joint_batch_ranges();
        if !inverse {
            for batch in &batches {
                self.apply_right_batch(
                    result,
                    batch.clone(),
                    CycleFactor::Id,
                    FactorMode::NoTrans,
                    false,
                )?;
                self.apply_right_batch(
                    result,
                    batch.clone(),
                    CycleFactor::Lower,
                    FactorMode::NoTrans,
                    false,
                )?;
            }
            self.apply_diagonal_right(result, FactorMode::NoTrans, false)?;
            for batch in batches.iter().rev() {
                self.apply_right_batch(
                    result,
                    batch.clone(),
                    CycleFactor::Upper,
                    FactorMode::NoTrans,
                    false,
                )?;
                self.apply_right_batch(
                    result,
                    batch.clone(),
                    CycleFactor::Id,
                    FactorMode::Transpose,
                    false,
                )?;
            }
        } else {
            for batch in &batches {
                self.apply_right_batch(
                    result,
                    batch.clone(),
                    CycleFactor::Id,
                    FactorMode::Transpose,
                    true,
                )?;
                self.apply_right_batch(
                    result,
                    batch.clone(),
                    CycleFactor::Upper,
                    FactorMode::NoTrans,
                    true,
                )?;
            }
            self.apply_diagonal_right(result, FactorMode::NoTrans, true)?;
            for batch in batches.iter().rev() {
                self.apply_right_batch(
                    result,
                    batch.clone(),
                    CycleFactor::Lower,
                    FactorMode::NoTrans,
                    true,
                )?;
                self.apply_right_batch(
                    result,
                    batch.clone(),
                    CycleFactor::Id,
                    FactorMode::NoTrans,
                    true,
                )?;
            }
        }
        Ok(())
    }

    fn apply_right_batch(
        &self,
        target: &mut DynArray<Item, 2>,
        batch: std::ops::Range<usize>,
        factor: CycleFactor,
        mode: FactorMode,
        inverse: bool,
    ) -> Result<(), SampledCycleError>
    where
        Item: Send + Sync,
    {
        use rayon::prelude::*;
        let input: &DynArray<Item, 2> = target;
        let updates = self.apply_pool.install(|| {
            self.cycles[batch]
                .par_iter()
                .map(|executed| match factor {
                    CycleFactor::Id => Ok(executed.cycle.id_right_update(input, mode, inverse)),
                    CycleFactor::Lower => executed.cycle.lower_right_update(input, mode, inverse),
                    CycleFactor::Upper => executed.cycle.upper_right_update(input, mode, inverse),
                })
                .collect::<Result<Vec<_>, _>>()
        })?;
        for update in updates {
            commit_right_update(target, update);
        }
        Ok(())
    }

    fn apply_diagonal_right(
        &self,
        target: &mut DynArray<Item, 2>,
        mode: FactorMode,
        inverse: bool,
    ) -> Result<(), SampledCycleError>
    where
        Item: Send + Sync,
    {
        use rayon::prelude::*;
        let input: &DynArray<Item, 2> = target;
        let updates = self.apply_pool.install(|| {
            self.diagonal
                .par_iter()
                .map(|block| {
                    block
                        .right_update(input, mode, inverse)
                        .map_err(|error| SampledCycleError::LinearAlgebra(error.to_string()))
                })
                .collect::<Result<Vec<_>, _>>()
        })?;
        for update in updates {
            commit_right_update(target, update);
        }
        Ok(())
    }
}

struct WorkingSampleProvider<'a, Item: MatrixId + Lapack> {
    block: &'a SampleBlock<Item>,
}

impl<Item: MatrixId + Lapack> SampleProvider<Item> for WorkingSampleProvider<'_, Item> {
    type Error = SampleError;
    fn available_rows(&self) -> usize {
        self.block.rows()
    }
    fn dimension(&self) -> usize {
        self.block.dimension()
    }
    fn z_mode(&self) -> ZMode {
        ZMode::Transpose
    }
    fn read_block(&self, first: usize, rows: usize) -> Result<SampleBlock<Item>, Self::Error> {
        if first.saturating_add(rows) > self.block.rows() {
            return Err(SampleError::InsufficientRows {
                requested: first.saturating_add(rows),
                available: self.block.rows(),
            });
        }
        let copy = |source: &DynArray<Item, 2>| {
            let mut result = DynArray::<Item, 2>::from_shape([rows, self.dimension()]);
            for row in 0..rows {
                for column in 0..self.dimension() {
                    result[[row, column]] = source[[first + row, column]];
                }
            }
            result
        };
        Ok(SampleBlock {
            y_test: copy(&self.block.y_test),
            y_sketch: copy(&self.block.y_sketch),
            z_test: self.block.z_test.as_ref().map(copy),
            z_sketch: self.block.z_sketch.as_ref().map(copy),
        })
    }

    fn resident_block(&self) -> Option<&SampleBlock<Item>> {
        Some(self.block)
    }
}

fn filter_active(indices: &[usize], active: &[bool]) -> Vec<usize> {
    indices
        .iter()
        .copied()
        .filter(|&index| index < active.len() && active[index])
        .collect()
}

/// Partition independent joint-batch cycles into read-only snapshot tiles.
///
/// The limit is deliberately soft: a single cycle is never split even when
/// its own near field is wider than the requested number of columns. Updates
/// are committed by the caller only after every returned tile is complete.
fn partition_snapshot_tiles(
    columns_by_item: &[Vec<usize>],
    storage_blocks_by_item: &[Vec<usize>],
    column_limit: Option<usize>,
) -> Vec<Vec<usize>> {
    if columns_by_item.is_empty() {
        return Vec::new();
    }
    debug_assert_eq!(columns_by_item.len(), storage_blocks_by_item.len());
    let Some(column_limit) = column_limit.filter(|&limit| limit > 0) else {
        return vec![(0..columns_by_item.len()).collect()];
    };

    let mut tiles = Vec::new();
    let mut remaining = vec![true; columns_by_item.len()];
    let mut remaining_count = remaining.len();
    while remaining_count > 0 {
        let mut current = Vec::new();
        let mut current_columns = HashSet::new();
        let mut current_blocks = HashSet::new();
        loop {
            let candidate = (0..columns_by_item.len())
                .filter(|&item_index| remaining[item_index])
                .filter_map(|item_index| {
                    let added_columns = columns_by_item[item_index]
                        .iter()
                        .filter(|&&column| !current_columns.contains(&column))
                        .count();
                    if !current.is_empty()
                        && current_columns.len().saturating_add(added_columns) > column_limit
                    {
                        return None;
                    }
                    let block_overlap = storage_blocks_by_item[item_index]
                        .iter()
                        .filter(|&&block| current_blocks.contains(&block))
                        .count();
                    Some((item_index, block_overlap, added_columns))
                })
                .max_by(|left, right| {
                    left.1
                        .cmp(&right.1)
                        .then_with(|| right.2.cmp(&left.2))
                        .then_with(|| right.0.cmp(&left.0))
                });
            let Some((item_index, _, _)) = candidate else {
                break;
            };
            remaining[item_index] = false;
            remaining_count -= 1;
            current.push(item_index);
            current_columns.extend(columns_by_item[item_index].iter().copied());
            current_blocks.extend(storage_blocks_by_item[item_index].iter().copied());
        }
        tiles.push(current);
    }
    tiles
}

fn tile_snapshot_bytes<Item: rlst::RlstScalar>(
    columns_by_item: &[Vec<usize>],
    sample_rows_by_item: &[usize],
    tile: &[usize],
    has_z: bool,
) -> usize {
    let rows = tile
        .iter()
        .map(|&item_index| sample_rows_by_item[item_index])
        .max()
        .unwrap_or(0);
    let columns = tile_snapshot_columns(columns_by_item, tile).len();
    let families = if has_z { 4 } else { 2 };
    rows.saturating_mul(columns)
        .saturating_mul(families)
        .saturating_mul(std::mem::size_of::<Item>())
}

/// Group snapshot tiles into execution waves. Every snapshot in a wave is
/// materialized before its box tasks are exposed to Rayon, so the complete
/// wave observes one immutable pre-update workspace state.
fn partition_tile_waves<Item: rlst::RlstScalar>(
    columns_by_item: &[Vec<usize>],
    sample_rows_by_item: &[usize],
    tiles: &[Vec<usize>],
    has_z: bool,
    memory_ceiling: Option<usize>,
    policy: TileSchedulingPolicy,
) -> Vec<Vec<usize>> {
    if tiles.is_empty() {
        return Vec::new();
    }
    if policy == TileSchedulingPolicy::MemoryFirst {
        return (0..tiles.len()).map(|tile| vec![tile]).collect();
    }
    let Some(memory_ceiling) = memory_ceiling.filter(|&bytes| bytes > 0) else {
        return vec![(0..tiles.len()).collect()];
    };

    let tile_bytes = tiles
        .iter()
        .map(|tile| tile_snapshot_bytes::<Item>(columns_by_item, sample_rows_by_item, tile, has_z))
        .collect::<Vec<_>>();
    let mut waves = Vec::new();
    let mut current = Vec::new();
    let mut current_bytes = 0usize;
    for (tile_index, &bytes) in tile_bytes.iter().enumerate() {
        if !current.is_empty() && current_bytes.saturating_add(bytes) > memory_ceiling {
            waves.push(std::mem::take(&mut current));
            current_bytes = 0;
        }
        current.push(tile_index);
        current_bytes = current_bytes.saturating_add(bytes);
    }
    if !current.is_empty() {
        waves.push(current);
    }
    waves
}

fn effective_snapshot_column_limit<Item: rlst::RlstScalar>(
    options: &SampledFactorizationOptions<Item>,
    sample_rows: usize,
    has_z: bool,
) -> Option<usize> {
    let families = if has_z { 4 } else { 2 };
    let bytes_per_column = sample_rows
        .saturating_mul(std::mem::size_of::<Item>())
        .saturating_mul(families);
    let memory_limit = options.maximum_batch_workspace_bytes.map(|bytes| {
        bytes
            .checked_div(bytes_per_column)
            .unwrap_or(usize::MAX)
            .max(1)
    });
    match (options.snapshot_tile_columns, memory_limit) {
        (Some(columns), Some(memory_columns)) => {
            if columns == 0 || memory_columns == 0 {
                Some(1)
            } else {
                Some(columns.min(memory_columns))
            }
        }
        (Some(columns), None) => Some(columns.max(1)),
        (None, Some(memory_columns)) => Some(memory_columns),
        (None, None) => None,
    }
}

fn tile_snapshot_columns(columns_by_item: &[Vec<usize>], tile: &[usize]) -> Vec<usize> {
    let mut columns = tile
        .iter()
        .flat_map(|&item_index| columns_by_item[item_index].iter().copied())
        .collect::<Vec<_>>();
    columns.sort_unstable();
    columns.dedup();
    columns
}
fn conjugate_in_place<Item: Lapack>(matrix: &mut DynArray<Item, 2>) {
    for value in matrix
        .data_mut()
        .expect("owned dense arrays are contiguous")
    {
        *value = value.conj();
    }
}
fn copy_matrix<Item: Lapack>(source: &DynArray<Item, 2>) -> DynArray<Item, 2> {
    let mut result = DynArray::<Item, 2>::from_shape(source.shape());
    result.fill_from(source);
    result
}
fn transpose_copy<Item: Lapack>(source: &DynArray<Item, 2>, conjugate: bool) -> DynArray<Item, 2> {
    let mut result = DynArray::<Item, 2>::from_shape([source.shape()[1], source.shape()[0]]);
    for row in 0..source.shape()[0] {
        for column in 0..source.shape()[1] {
            let value = source[[row, column]];
            result[[column, row]] = if conjugate { value.conj() } else { value };
        }
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        elementary_factor::ElementaryFactor,
        sampled_id::InMemorySampleProvider,
        scheduling::{FactorizationPlan, PlannedBatch, PlannedLevel},
    };
    use rlst::{base_types::c64, RlstScalar};

    #[test]
    fn snapshot_tiles_use_a_soft_union_of_columns_limit() {
        let columns = vec![vec![0, 1], vec![1, 2], vec![4, 5], vec![5, 6, 7, 8]];
        assert_eq!(
            partition_snapshot_tiles(&columns, &columns, None),
            vec![vec![0, 1, 2, 3]]
        );
        assert_eq!(
            partition_snapshot_tiles(&columns, &columns, Some(3)),
            vec![vec![0, 1], vec![2], vec![3]]
        );
        assert_eq!(tile_snapshot_columns(&columns, &[0, 1]), vec![0, 1, 2]);
        // A single cycle is never split, even if it exceeds the soft cap.
        assert_eq!(tile_snapshot_columns(&columns, &[3]), vec![5, 6, 7, 8]);
    }

    #[test]
    fn snapshot_tiles_group_items_by_backing_block_overlap() {
        let columns = vec![vec![0, 1], vec![100, 101], vec![2, 3]];
        let storage_blocks = vec![vec![0], vec![9], vec![0]];
        assert_eq!(
            partition_snapshot_tiles(&columns, &storage_blocks, Some(4)),
            vec![vec![0, 2], vec![1]]
        );
    }

    #[test]
    fn parallelism_first_packs_tiles_into_memory_bounded_waves() {
        let columns = vec![vec![0, 1], vec![2, 3], vec![4, 5]];
        let rows = vec![10, 10, 10];
        let tiles = vec![vec![0], vec![1], vec![2]];
        let bytes_per_tile = 10 * 2 * 2 * std::mem::size_of::<f64>();
        assert_eq!(
            partition_tile_waves::<f64>(
                &columns,
                &rows,
                &tiles,
                false,
                Some(2 * bytes_per_tile),
                TileSchedulingPolicy::ParallelismFirst,
            ),
            vec![vec![0, 1], vec![2]]
        );
        assert_eq!(
            partition_tile_waves::<f64>(
                &columns,
                &rows,
                &tiles,
                false,
                Some(3 * bytes_per_tile),
                TileSchedulingPolicy::MemoryFirst,
            ),
            vec![vec![0], vec![1], vec![2]]
        );
    }

    #[test]
    fn compact_parallel_updates_match_sequential_updates_with_shared_context() {
        let make_factor = |target, scale| {
            let mut update = DynArray::<f64, 2>::from_shape([1, 1]);
            update[[0, 0]] = scale;
            ElementaryFactor::new(4, vec![0], vec![target], update).unwrap()
        };
        let first = make_factor(1, 0.25);
        let second = make_factor(2, -0.75);
        let factors = vec![&first, &second];
        let mut input = DynArray::<f64, 2>::from_shape([3, 4]);
        for row in 0..3 {
            for column in 0..4 {
                input[[row, column]] = (4 * row + column + 1) as f64;
            }
        }

        let mut sequential = copy_matrix(&input);
        first.apply_right_in_place(&mut sequential, FactorMode::Transpose, false);
        second.apply_right_in_place(&mut sequential, FactorMode::Transpose, false);

        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(2)
            .build()
            .unwrap();
        let mut parallel = input;
        parallel_commit_right_updates(&pool, &factors, &mut parallel, |factor, state| {
            Ok(factor.right_update(state, FactorMode::Transpose, false))
        })
        .unwrap();

        for row in 0..3 {
            for column in 0..4 {
                assert_eq!(parallel[[row, column]], sequential[[row, column]]);
            }
        }
    }

    #[test]
    fn compact_parallel_updates_accumulate_overlapping_destinations() {
        let make_factor = |source, scale| {
            let mut update = DynArray::<f64, 2>::from_shape([1, 1]);
            update[[0, 0]] = scale;
            ElementaryFactor::new(4, vec![source], vec![2], update).unwrap()
        };
        let first = make_factor(0, 0.25);
        let second = make_factor(1, -0.75);
        let factors = vec![&first, &second];
        let mut target = DynArray::<f64, 2>::from_shape([3, 4]);
        for row in 0..3 {
            for column in 0..4 {
                target[[row, column]] = (4 * row + column + 1) as f64;
            }
        }
        let mut sequential = copy_matrix(&target);
        first.apply_right_in_place(&mut sequential, FactorMode::Transpose, false);
        second.apply_right_in_place(&mut sequential, FactorMode::Transpose, false);
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(2)
            .build()
            .unwrap();
        parallel_commit_right_updates(&pool, &factors, &mut target, |factor, state| {
            Ok(factor.right_update(state, FactorMode::Transpose, false))
        })
        .unwrap();
        for row in 0..3 {
            for column in 0..4 {
                assert_eq!(target[[row, column]], sequential[[row, column]]);
            }
        }
    }

    #[test]
    fn two_level_sample_state_remains_consistent_and_operator_inverts() {
        let n = 12;
        let mut matrix = DynArray::<c64, 2>::from_shape([n, n]);
        for row in 0..n {
            for column in 0..n {
                matrix[[row, column]] = c64::new(
                    if row == column { 10.0 } else { 0.0 }
                        + ((3 * row + 5 * column + 1) % 17) as f64 / 31.0,
                    ((7 * row + 2 * column + 3) % 13) as f64 / 37.0,
                );
            }
        }
        let mut test = DynArray::<c64, 2>::from_shape([n, n]);
        for index in 0..n {
            test[[index, index]] = c64::new(1.0, 0.0);
        }
        let mut y = DynArray::<c64, 2>::from_shape([n, n]);
        let mut z = DynArray::<c64, 2>::from_shape([n, n]);
        for sample in 0..n {
            for coordinate in 0..n {
                y[[sample, coordinate]] = matrix[[coordinate, sample]];
                z[[sample, coordinate]] = matrix[[sample, coordinate]];
            }
        }
        let provider = InMemorySampleProvider::new(
            SampleBlock {
                y_test: copy_matrix(&test),
                y_sketch: y,
                z_test: Some(test),
                z_sketch: Some(z),
            },
            ZMode::Transpose,
        )
        .unwrap();
        let levels = vec![
            vec![
                SampledCyclePlan {
                    box_id: 0,
                    parent_id: None,
                    target_indices: vec![0, 1, 2, 3],
                    near_indices: vec![0, 1, 2, 3, 4, 5],
                    rank: 2,
                    sample_rows: None,
                },
                SampledCyclePlan {
                    box_id: 1,
                    parent_id: None,
                    target_indices: vec![8, 9, 10, 11],
                    near_indices: vec![6, 7, 8, 9, 10, 11],
                    rank: 2,
                    sample_rows: None,
                },
            ],
            vec![SampledCyclePlan {
                box_id: 0,
                parent_id: None,
                target_indices: vec![4, 5, 6, 7],
                near_indices: (0..10).collect(),
                rank: 2,
                sample_rows: None,
            }],
        ];
        let factors = SampledMultilevelFactorization::factorize(
            &provider,
            n,
            &levels,
            IdMethod::Rrqr,
            Regularization {
                mode: crate::regularized_least_squares::RegularizationMode::Scaled,
                relative: 1.0e-14,
                absolute_floor: 0.0,
            },
            RegularizedLeastSquaresMethod::Cholesky,
        )
        .unwrap();
        assert_eq!(factors.cycles().len(), 3);
        let mut rhs = DynArray::<c64, 2>::from_shape([n, 2]);
        for row in 0..n {
            for column in 0..2 {
                rhs[[row, column]] = c64::new(
                    (row + column + 1) as f64 / 9.0,
                    (2 * row + column) as f64 / 17.0,
                );
            }
        }
        for mode in [
            FactorMode::NoTrans,
            FactorMode::Transpose,
            FactorMode::Adjoint,
            FactorMode::Conjugate,
        ] {
            let applied = factors.apply(&rhs, mode, false).unwrap();
            let recovered = factors.apply(&applied, mode, true).unwrap();
            for row in 0..n {
                for column in 0..2 {
                    assert!(
                        RlstScalar::abs(recovered[[row, column]] - rhs[[row, column]]) < 2.0e-9
                    );
                }
            }
        }
        let restored =
            SampledMultilevelFactorization::from_snapshot(factors.snapshot(), 2).unwrap();
        let directory = tempfile::tempdir().unwrap();
        let snapshot_path = directory.path().join("factor.json");
        factors.save_snapshot(&snapshot_path).unwrap();
        let restored_from_disk =
            SampledMultilevelFactorization::load_snapshot(&snapshot_path, 2).unwrap();
        for mode in [
            FactorMode::NoTrans,
            FactorMode::Transpose,
            FactorMode::Adjoint,
            FactorMode::Conjugate,
        ] {
            let expected = factors.apply(&rhs, mode, false).unwrap();
            let actual = restored.apply(&rhs, mode, false).unwrap();
            let disk_actual = restored_from_disk.apply(&rhs, mode, false).unwrap();
            for row in 0..n {
                for column in 0..2 {
                    assert!(
                        RlstScalar::abs(expected[[row, column]] - actual[[row, column]]) < 2.0e-9
                    );
                    assert!(
                        RlstScalar::abs(expected[[row, column]] - disk_actual[[row, column]])
                            < 2.0e-9
                    );
                }
            }
        }

        // The planned joint path must retire redundant DOFs only after the
        // complete LU batch and exclude them from the next batch's near field.
        let plan = FactorizationPlan {
            dimension: n,
            required_sample_rows: n,
            rank_selection: crate::configuration::RankSelection::Fixed { rank: 2 },
            parent_rank_policy: crate::configuration::ParentRankPolicy::Minimum,
            levels: levels
                .iter()
                .enumerate()
                .map(|(level, cycles)| PlannedLevel {
                    level,
                    batches: vec![PlannedBatch {
                        cycles: cycles.clone(),
                    }],
                })
                .collect(),
        };
        let regularization = Regularization {
            mode: crate::regularized_least_squares::RegularizationMode::Scaled,
            relative: 1.0e-14,
            absolute_floor: 0.0,
        };
        let extraction = ExtractionOptions {
            solver: RegularizedLeastSquaresMethod::Cholesky,
            regularization,
        };
        let options = SampledFactorizationOptions {
            nullification: NullificationMethod::Projection {
                solver: RegularizedLeastSquaresMethod::Cholesky,
                regularization,
            },
            near_extraction: extraction,
            diagonal_extraction: extraction,
            near_pivot: PivotOptions {
                method: PivotMethod::Lu,
                shift: 0.0,
            },
            diagonal_pivot: PivotOptions {
                method: PivotMethod::LuHybrid,
                shift: 0.0,
            },
            snapshot_tile_columns: None,
            maximum_batch_workspace_bytes: None,
            tile_scheduling_policy: TileSchedulingPolicy::ParallelismFirst,
            reuse_worker_workspaces: true,
            rayon_threads_by_level: None,
        };
        let (serial_factors, report) =
            SampledMultilevelFactorization::factorize_planned_with_report_and_options(
                &provider,
                n,
                &plan,
                IdMethod::Rrqr,
                options.clone(),
                1,
                MatrixSymmetry::General,
            )
            .unwrap();
        let (tiled_factors, tiled_report) =
            SampledMultilevelFactorization::factorize_planned_with_report_and_options(
                &provider,
                n,
                &plan,
                IdMethod::Rrqr,
                SampledFactorizationOptions {
                    maximum_batch_workspace_bytes: Some(n * 6 * 4 * std::mem::size_of::<c64>()),
                    reuse_worker_workspaces: false,
                    ..options
                },
                4,
                MatrixSymmetry::General,
            )
            .unwrap();
        assert_eq!(tiled_report.batches[0].id_snapshot_tiles, 2);
        assert_eq!(tiled_report.batches[0].near_snapshot_tiles, 2);
        assert_eq!(tiled_report.batches[0].maximum_snapshot_columns, 6);
        assert_eq!(report.batches.len(), 2);
        assert_eq!(report.batches[0].active_dofs_before, 12);
        assert_eq!(report.batches[0].active_dofs_after, 8);
        assert_eq!(report.batches[1].active_dofs_before, 8);
        assert_eq!(report.batches[1].active_dofs_after, 6);
        assert_eq!(report.cycles[2].near_size, 7);
        assert_eq!(report.maximum_sample_rows_used, n);
        assert_eq!(
            report.sample_buffer_bytes,
            // The in-memory workspace is compacted after each level; the
            // final resident sample block therefore has the final six active
            // columns rather than the original n columns.
            (4 * n * 6 * std::mem::size_of::<c64>()) as u64
        );
        assert_eq!(
            report.factor_memory.total_bytes,
            report.factor_memory.id_bytes
                + report.factor_memory.elimination_bytes
                + report.factor_memory.diagonal_bytes
        );
        assert!(report.factor_memory.total_bytes > 0);
        assert_eq!(report.factor_memory.id_count, 3);
        assert_eq!(report.factor_memory.elimination_count, 3);
        assert!(report
            .levels
            .windows(2)
            .all(|levels| levels[0].retained_factor_bytes <= levels[1].retained_factor_bytes));

        for mode in [
            FactorMode::NoTrans,
            FactorMode::Transpose,
            FactorMode::Adjoint,
            FactorMode::Conjugate,
        ] {
            for inverse in [false, true] {
                let serial = serial_factors.apply(&rhs, mode, inverse).unwrap();
                let tiled = tiled_factors.apply(&rhs, mode, inverse).unwrap();
                for row in 0..n {
                    for column in 0..2 {
                        assert!(
                            RlstScalar::abs(serial[[row, column]] - tiled[[row, column]]) < 2.0e-12
                        );
                    }
                }
            }
        }

        // A tolerance-selected full-rank ID is a valid "do not eliminate"
        // decision, not a factorization error. The remaining block is handled
        // by the final diagonal factor.
        let mut tolerance_plan = plan.clone();
        tolerance_plan.required_sample_rows = 0;
        tolerance_plan.rank_selection =
            crate::configuration::RankSelection::Tolerance { tolerance: 1.0e-14 };
        for level in &mut tolerance_plan.levels {
            for batch in &mut level.batches {
                for cycle in &mut batch.cycles {
                    cycle.rank = 0;
                }
            }
        }
        let (tolerance_factors, tolerance_report) =
            SampledMultilevelFactorization::factorize_planned_with_report_and_options(
                &provider,
                n,
                &tolerance_plan,
                IdMethod::Rrqr,
                SampledFactorizationOptions {
                    nullification: NullificationMethod::Projection {
                        solver: RegularizedLeastSquaresMethod::Cholesky,
                        regularization,
                    },
                    near_extraction: extraction,
                    diagonal_extraction: extraction,
                    near_pivot: PivotOptions {
                        method: PivotMethod::Lu,
                        shift: 0.0,
                    },
                    diagonal_pivot: PivotOptions {
                        method: PivotMethod::Lu,
                        shift: 0.0,
                    },
                    snapshot_tile_columns: None,
                    maximum_batch_workspace_bytes: None,
                    tile_scheduling_policy: TileSchedulingPolicy::ParallelismFirst,
                    reuse_worker_workspaces: true,
                    rayon_threads_by_level: None,
                },
                1,
                MatrixSymmetry::General,
            )
            .unwrap();
        assert_eq!(tolerance_report.required_sample_rows, 0);
        let applied = tolerance_factors
            .apply(&rhs, FactorMode::NoTrans, false)
            .unwrap();
        let recovered = tolerance_factors
            .apply(&applied, FactorMode::NoTrans, true)
            .unwrap();
        for row in 0..n {
            for column in 0..2 {
                assert!(RlstScalar::abs(recovered[[row, column]] - rhs[[row, column]]) < 2.0e-9);
            }
        }
    }

    #[test]
    fn inherited_rank_policies_match_historical_definitions() {
        let ranks = [3, 7, 5];
        assert_eq!(inherited_rank(ParentRankPolicy::Minimum, &ranks), Some(3));
        assert_eq!(
            inherited_rank(ParentRankPolicy::DoubleMinimum, &ranks),
            Some(6)
        );
        assert_eq!(inherited_rank(ParentRankPolicy::Maximum, &ranks), Some(7));
        assert_eq!(inherited_rank(ParentRankPolicy::Average, &ranks), Some(5));
        assert_eq!(inherited_rank(ParentRankPolicy::Midpoint, &ranks), Some(5));
        assert_eq!(inherited_rank(ParentRankPolicy::Tolerance, &ranks), None);
        assert_eq!(inherited_rank(ParentRankPolicy::Minimum, &[]), None);
    }
}
