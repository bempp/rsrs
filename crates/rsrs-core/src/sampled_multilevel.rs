//! Serial multilevel RSRS driven by a mutable sample state.

use crate::{
    configuration::{
        MatrixSymmetry, ParentRankPolicy, PivotMethod, RankSelection, SampleUse,
        TileSchedulingPolicy,
    },
    diagonal_block::{IndexedDiagonalBlock, IndexedDiagonalBlockSnapshot, SquareBlock},
    elementary_factor::{
        ElementaryFactor, FactorMode, IndexedRightUpdate,
    },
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
        SampledCycleError, SampledSkeletonizationCycle, SampledSkeletonizationCycleSnapshot,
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
#[cfg(test)]
use crate::elementary_factor::commit_right_update;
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
    dense_level: usize,
    dense_jobs: usize,
    dense_work: usize,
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
        // Nested Rayon work may re-enter a slot still borrowed by its parent.
        // Retain cached scratch when available, without waiting on that parent.
        match worker_workspaces[worker_index].try_lock() {
            Ok(mut workspace) => crate::dense_execution::scope_at_level(
                dense_level, dense_jobs, dense_work, || operation(&mut workspace)),
            Err(std::sync::TryLockError::WouldBlock) => crate::dense_execution::scope_at_level(
                dense_level, dense_jobs, dense_work,
                || operation(&mut RegularizedLeastSquaresWorkspace::default())),
            Err(std::sync::TryLockError::Poisoned(_)) => Err(
                SampledCycleError::InvalidPlan("worker workspace lock is poisoned".into())),
        }
    } else {
        crate::dense_execution::scope_at_level(dense_level, dense_jobs, dense_work, || operation(&mut RegularizedLeastSquaresWorkspace::default()))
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

fn active_cycle_sample_budget<Item: MatrixId>(
    rank_selection: crate::interpolative_decomposition::IdRankSelection<Item::Real>,
    target_size: usize,
    near_size: usize,
    planned_rows: Option<usize>,
    oversampling: crate::configuration::Oversampling,
) -> usize {
    let maximum_rank = match rank_selection {
        crate::interpolative_decomposition::IdRankSelection::Fixed(rank) => rank,
        crate::interpolative_decomposition::IdRankSelection::ToleranceWithMaximumRank {
            maximum_rank,
            ..
        } => maximum_rank,
        // An unselected tolerance rank is unknown until this level's ID. Use
        // its active target size as a safe upper bound; unlike the old Python
        // planner this is evaluated after prior-level DOFs have been removed.
        _ => target_size.saturating_sub(1),
    };
    let base = near_size.saturating_add(maximum_rank.min(target_size.saturating_sub(1)));
    let computed = oversampling.budget(base, true);
    planned_rows.unwrap_or(computed).max(computed)
}

fn tolerance_level_sample_budget(
    target_size: usize,
    near_size: usize,
    oversampling: crate::configuration::Oversampling,
) -> usize {
    oversampling.budget(target_size.saturating_add(near_size), false)
}

impl crate::scheduling::PlannedLevel {
    /// Maximum eligible box budget with the DOFs active on entry to this level.
    pub fn tolerance_budget(
        &self,
        active: &[bool],
        inherited: &HashMap<usize, Vec<usize>>,
        policy: ParentRankPolicy,
        oversampling: crate::configuration::Oversampling,
    ) -> usize {
        self.batches
            .iter()
            .flat_map(|batch| &batch.cycles)
            .filter_map(|cycle| {
                let target = filter_active(&cycle.target_indices, active);
                let rank = inherited
                    .get(&cycle.box_id)
                    .and_then(|ranks| inherited_rank(policy, ranks));
                if target.len() < 2 || rank.is_some_and(|r| r == 0 || target.len() <= r) {
                    return None;
                }
                let mut near = filter_active(&cycle.near_indices, active);
                near.extend_from_slice(&target);
                near.sort_unstable();
                near.dedup();
                Some(tolerance_level_sample_budget(
                    target.len(),
                    near.len(),
                    oversampling,
                ))
            })
            .max()
            .unwrap_or(0)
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

/// Write the version-1 snapshot one cycle or diagonal block at a time.
#[derive(Serialize)]
#[serde(bound(serialize = "Item: Serialize"))]
struct FactorSnapshotRef<'a, Item: MatrixId + Lapack + Gemm + HermitianRankK>
where
    Item::Real: Into<Item>,
{
    version: u32,
    dimension: usize,
    #[serde(serialize_with = "serialize_cycles")]
    cycles: &'a [ExecutedSampledCycle<Item>],
    active_indices: &'a [usize],
    #[serde(serialize_with = "serialize_diagonal")]
    diagonal: &'a [IndexedDiagonalBlock<Item>],
}

fn read_factor_file<Item: DeserializeOwned>(path: &std::path::Path) -> std::io::Result<(
    SampledMultilevelFactorizationSnapshot<Item>, Option<crate::factor_segments::State>)> {
    if !crate::factor_segments::is_segmented(path)? {
        return CheckpointStore::new(path).read_payload().map(|snapshot| (snapshot,None));
    }
    let mut cycles = Vec::new(); let mut diagonal = Vec::new(); let mut dimension = None;
    let (state,manifest) = crate::factor_segments::State::read::<SampledMultilevelFactorizationSnapshot<Item>>(
        path,std::any::type_name::<Item>(),|mut payload, cycle_count, diagonal_count| {
            if payload.version != 1 || payload.cycles.len()!=cycle_count || payload.diagonal.len()!=diagonal_count
                || !payload.active_indices.is_empty() || dimension.is_some_and(|n| n!=payload.dimension) {
                return Err(std::io::Error::new(std::io::ErrorKind::InvalidData,"inconsistent factor segment payload"));
            }
            dimension=Some(payload.dimension);
            cycles.append(&mut payload.cycles); diagonal.append(&mut payload.diagonal);
            Ok(())
        })?;
    if dimension.is_some_and(|n| n!=manifest.dimension) {
        return Err(std::io::Error::new(std::io::ErrorKind::InvalidData,"factor segment dimension mismatch"));
    }
    Ok((SampledMultilevelFactorizationSnapshot { version:1,dimension:manifest.dimension,
        cycles,active_indices:manifest.active_indices,diagonal },Some(state)))
}

fn segmented_checkpoints_requested() -> std::io::Result<bool> {
    match std::env::var("RSRS_CHECKPOINT_FORMAT").unwrap_or_else(|_|"json".into()).as_str() {
        "json" => Ok(false), "segments" => Ok(true),
        other => Err(std::io::Error::new(std::io::ErrorKind::InvalidInput,
            format!("unknown RSRS_CHECKPOINT_FORMAT {other:?}; expected json or segments"))),
    }
}

fn serialize_cycles<Item, S>(
    cycles: &[ExecutedSampledCycle<Item>],
    serializer: S,
) -> Result<S::Ok, S::Error>
where
    Item: MatrixId + Lapack + Gemm + HermitianRankK + Serialize,
    Item::Real: Into<Item>,
    S: serde::Serializer,
{
    serializer.collect_seq(cycles.iter().map(|executed| ExecutedSampledCycleSnapshot {
        level: executed.level,
        batch: executed.batch,
        cycle: executed.cycle.snapshot(),
    }))
}

fn serialize_diagonal<Item, S>(
    blocks: &[IndexedDiagonalBlock<Item>],
    serializer: S,
) -> Result<S::Ok, S::Error>
where
    Item: MatrixId + Lapack + Gemm + HermitianRankK + Serialize,
    Item::Real: Into<Item>,
    S: serde::Serializer,
{
    use serde::ser::SerializeSeq;
    let mut seq = serializer.serialize_seq(Some(blocks.len()))?;
    for block in blocks {
        seq.serialize_element(&block.snapshot().map_err(serde::ser::Error::custom)?)?;
    }
    seq.end()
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
    checkpoint_segments: Option<crate::factor_segments::State>,
    application_schedules: crate::application_commit::Schedules,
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

/// Apply a joint batch to RAM. All reads for the window have already completed.
fn commit_resident_updates<Item: rlst::RlstScalar + Send + Sync>(
    pool: &rayon::ThreadPool,
    target: &mut DynArray<Item, 2>,
    positions: &HashMap<usize, usize>,
    start: usize,
    rows: usize,
    updates: &[IndexedRightUpdate<Item>],
) -> Result<(), SampleError> {
    use rayon::prelude::*;

    let column_count = updates.iter().map(|p| p.indices.len()).sum();
    let mut columns = Vec::with_capacity(column_count);
    let stride = target.stride()[1];
    if start > target.shape()[0] || rows > target.shape()[0] - start {
        return Err(SampleError::InvalidShape(
            "scatter exceeds resident row window".into(),
        ));
    }
    for panel in updates {
        if panel.values.shape() != [rows, panel.indices.len()] {
            return Err(SampleError::InvalidShape(
                "incorrect sample update shape".into(),
            ));
        }
        let values = panel
            .values
            .data()
            .expect("owned update panel is contiguous");
        let source_stride = panel.values.stride()[1];
        for (i, global) in panel.indices.iter().enumerate() {
            let local = *positions.get(global).ok_or_else(|| {
                SampleError::InvalidShape(format!(
                    "sample update requested inactive column {global}"
                ))
            })?;
            columns.push((local, &values[i * source_stride..i * source_stride + rows]));
        }
    }

    let add = |target: &mut [Item], source: &[Item]| {
        for (dst, src) in target.iter_mut().zip(source) {
            *dst += *src;
        }
    };
    let data = target
        .data_mut()
        .expect("owned sample family is contiguous");
    // Smaller writes take less time than another trip through the worker pool.
    if rows.saturating_mul(column_count) < 32 * 1024 || pool.current_num_threads() == 1 {
        for (col, source) in columns {
            let first = col * stride + start;
            add(&mut data[first..first + rows], source);
        }
        return Ok(());
    }

    // Stable sorting keeps all additions to the same destination in plan order,
    // even if a single factor lists a destination twice.
    columns.sort_by_key(|&(col, _)| col);
    let mut jobs = Vec::new();
    let mut tail = data;
    let mut consumed = 0;
    for group in columns.chunk_by(|a, b| a.0 == b.0) {
        let first = group[0].0 * stride + start;
        let (dst, rest) = tail[first - consumed..].split_at_mut(rows);
        jobs.push((dst, group));
        tail = rest;
        consumed = first + rows;
    }
    pool.install(|| {
        jobs.into_par_iter().for_each(|(dst, group)| {
            for &(_, source) in group {
                add(dst, source);
            }
        })
    });
    Ok(())
}

fn parallel_workspace_right_updates<Item, Workspace, Cycle, Sources, Update>(
    dense_level: usize,
    pool: &rayon::ThreadPool,
    workspace: &mut Workspace,
    family: SampleFamily,
    rows: usize,
    cycles: &[&Cycle],
    budget: Option<usize>,
    indices: Sources,
    update: Update,
) -> Result<(), SampledCycleError>
where
    Item: MatrixId + Lapack + Send + Sync,
    Item::Real: Send + Sync,
    Workspace: MutableSampleWorkspace<Item>,
    Cycle: Sync,
    Sources: for<'a> Fn(&'a Cycle) -> (&'a [usize], &'a [usize]) + Send + Sync,
    Update: Fn(&Cycle, &DynArray<Item, 2>) -> Result<IndexedRightUpdate<Item>, SampledCycleError>
        + Send
        + Sync,
{
    use rayon::prelude::*;

    if rows == 0 || cycles.is_empty() {
        return Ok(());
    }
    // Each row is independent. Cycles can also be streamed if earlier writes
    // cannot change any later input. Shared destinations are added in plan order.
    let budget = budget.unwrap_or(usize::MAX);
    let bytes_per_row = |cycle: &Cycle| {
        let (source, destination) = indices(cycle);
        // Allow for the union, gather, transposed input, pivot and delta panels.
        source
            .len()
            .saturating_add(destination.len())
            .saturating_mul(4 * std::mem::size_of::<Item>())
    };
    let total = cycles
        .iter()
        .fold(0usize, |n, c| n.saturating_add(bytes_per_row(c)));
    let can_split_cycles = total.saturating_mul(rows) > budget && {
        let mut written = HashSet::new();
        cycles.iter().all(|cycle| {
            let (source, destination) = indices(cycle);
            let independent = source.iter().all(|index| !written.contains(index));
            written.extend(destination.iter().copied());
            independent
        })
    };
    let mut begin = 0;
    while begin < cycles.len() {
        let mut end = cycles.len();
        let mut width_bytes = total;
        if can_split_cycles {
            end = begin + 1;
            width_bytes = bytes_per_row(cycles[begin]);
            while end < cycles.len() {
                let next = width_bytes.saturating_add(bytes_per_row(cycles[end]));
                if next.saturating_mul(rows) > budget {
                    break;
                }
                width_bytes = next;
                end += 1;
            }
        }
        let group = &cycles[begin..end];
        let mut required = Vec::new();
        let mut positions = HashMap::new();
        if workspace.resident_family(family).is_none() {
            required.extend(group.iter().flat_map(|cycle| indices(cycle).0.iter().copied()));
            required.sort_unstable();
            required.dedup();
            positions.extend(required.iter().copied().enumerate().map(|(local, global)| (global, local)));
        }
        // Compaction cannot occur inside this update group. Resolve the active
        // column map once, rather than hashing every source in every row tile.
        let source_offsets = {
            let map = workspace.resident_family(family)
                .map(|(_, map)| map).unwrap_or(&positions);
            group.iter().map(|cycle| {
                indices(cycle).0.iter().map(|global| {
                    map.get(global).copied().ok_or_else(|| SampleError::InvalidShape(
                        format!("sample update requested inactive column {global}")))
                }).collect::<Result<Vec<_>, _>>()
            }).collect::<Result<Vec<_>, _>>()?
        };
        let row_step = if workspace.supports_row_windows() {
            (budget / width_bytes.max(1)).clamp(1, rows)
        } else {
            rows
        };
        for start in (0..rows).step_by(row_step) {
            let count = row_step.min(rows - start);
            let compute = |input: &DynArray<Item, 2>, offset: usize| {
                let stride = input.stride()[1];
                let data = input.data().expect("resident window is contiguous");
                pool.install(|| group.par_iter().zip(&source_offsets).map_init(
                    || DynArray::<Item, 2>::from_shape([0, 0]),
                    |gathered, (cycle, offsets)| {
                    let (source, destination) = indices(cycle);
                    gathered.resize_in_place([count, source.len()]);
                    let values = gathered.data_mut().expect("gathered panel is contiguous");
                    for (local, &col) in offsets.iter().enumerate() {
                        let first = col * stride + offset;
                        values[local * count..(local + 1) * count]
                            .copy_from_slice(&data[first..first + count]);
                    }
                    let work = count.saturating_mul(source.len()).saturating_mul(destination.len());
                    let panel = crate::dense_execution::scope_at_level(dense_level, group.len(), work, || update(cycle, gathered))?;
                    debug_assert_eq!(panel.indices, destination);
                    Ok(panel)
                }).collect::<Result<Vec<_>, SampledCycleError>>())
            };
            let updates = if let Some((input, _)) = workspace.resident_family(family) {
                compute(input, start)?
            } else {
                let input = workspace.read_family_window(family, start, count, &required)?;
                compute(&input, 0)?
            };
            if let Some((target, map)) = workspace.resident_family_mut(family) {
                commit_resident_updates(pool, target, map, start, count, &updates)?;
            } else {
                let deltas = updates.iter()
                    .map(|panel| (panel.indices.as_slice(), &panel.values))
                    .collect::<Vec<_>>();
                workspace.add_family_windows(family, start, count, &deltas)?;
            }
        }
        begin = end;
    }
    Ok(())
}

fn parallel_update_id_workspace<Item, Workspace>(
    dense_level: usize,
    pool: &rayon::ThreadPool,
    cycles: &[&ElementaryFactor<Item>],
    workspace: &mut Workspace,
    rows: usize,
    budget: Option<usize>,
    adjoint_id: bool,
) -> Result<(), SampledCycleError>
where
    Item: MatrixId + Lapack + Gemm + Send + Sync,
    Item::Real: Send + Sync,
    Workspace: MutableSampleWorkspace<Item>,
{
    let has_z = workspace.has_z();
    let mut apply = |family, mode, opposite, inverse| {
        parallel_workspace_right_updates(
        dense_level,
            pool,
            workspace,
            family,
            rows,
            cycles,
            budget,
            move |cycle| {
                (
                    cycle.right_source_indices(mode),
                    cycle.right_source_indices(opposite),
                )
            },
            move |cycle, input| Ok(cycle.right_update_gathered_blas(input, mode, inverse)),
        )
    };
    apply(
        SampleFamily::YTest,
        crate::sampled_cycle::right_id_transposed_mode(adjoint_id),
        FactorMode::Transpose,
        false,
    )?;
    apply(
        SampleFamily::YSketch,
        FactorMode::Transpose,
        FactorMode::NoTrans,
        true,
    )?;
    if has_z {
        apply(
            SampleFamily::ZTest,
            FactorMode::NoTrans,
            FactorMode::Transpose,
            false,
        )?;
        apply(
            SampleFamily::ZSketch,
            crate::sampled_cycle::right_id_mode(adjoint_id),
            FactorMode::NoTrans,
            true,
        )?;
    }
    Ok(())
}

fn parallel_update_completed_lu_workspace<Item, Workspace>(
    dense_level: usize,
    pool: &rayon::ThreadPool,
    cycles: &[&SampledSkeletonizationCycle<Item>],
    workspace: &mut Workspace,
    rows: usize,
    budget: Option<usize>,
) -> Result<(), SampledCycleError>
where
    Item: MatrixId + Lapack + Gemm + HermitianRankK + Send + Sync,
    Item::Real: Into<Item> + Send + Sync,
    Workspace: MutableSampleWorkspace<Item>,
{
    parallel_workspace_right_updates(
        dense_level,
        pool,
        workspace,
        SampleFamily::YTest,
        rows,
        cycles,
        budget,
        |cycle| {
            (
                cycle.upper_right_source_indices(FactorMode::Transpose),
                cycle.upper_right_source_indices(FactorMode::NoTrans),
            )
        },
        |cycle, input| cycle.upper_right_update_gathered(input, FactorMode::Transpose, false),
    )?;
    parallel_workspace_right_updates(
        dense_level,
        pool,
        workspace,
        SampleFamily::YSketch,
        rows,
        cycles,
        budget,
        |cycle| {
            (
                cycle.lower_right_source_indices(FactorMode::Transpose),
                cycle.lower_right_source_indices(FactorMode::NoTrans),
            )
        },
        |cycle, input| cycle.lower_right_update_gathered(input, FactorMode::Transpose, true),
    )?;
    if workspace.has_z() {
        parallel_workspace_right_updates(
        dense_level,
            pool,
            workspace,
            SampleFamily::ZTest,
            rows,
            cycles,
            budget,
            |cycle| {
                (
                    cycle.lower_right_source_indices(FactorMode::NoTrans),
                    cycle.lower_right_source_indices(FactorMode::Transpose),
                )
            },
            |cycle, input| cycle.lower_right_update_gathered(input, FactorMode::NoTrans, false),
        )?;
        parallel_workspace_right_updates(
        dense_level,
            pool,
            workspace,
            SampleFamily::ZSketch,
            rows,
            cycles,
            budget,
            |cycle| {
                (
                    cycle.upper_right_source_indices(FactorMode::NoTrans),
                    cycle.upper_right_source_indices(FactorMode::Transpose),
                )
            },
            |cycle, input| cycle.upper_right_update_gathered(input, FactorMode::NoTrans, true),
        )?;
    }
    Ok(())
}

/// Activate raw rows by replaying each completed joint batch on the suffix.
fn activate_workspace_rows<Item, Workspace>(
    workspace: &mut Workspace,
    required: usize,
    cycles: &[ExecutedSampledCycle<Item>],
    pool: &rayon::ThreadPool,
    budget: Option<usize>,
) -> Result<(), SampledCycleError>
where
    Item: MatrixId + Lapack + Gemm + HermitianRankK + Send + Sync,
    Item::Real: Into<Item> + Send + Sync,
    Workspace: MutableSampleWorkspace<Item>,
{
    workspace.activate_prefix(required, |suffix| {
        let rows = suffix.rows();
        let mut active = vec![true; suffix.dimension()];
        let mut last_level = None;
        let replay_started = Instant::now();
        let mut replayed_cycles = 0;
        for level in cycles.chunk_by(|a, b| a.level == b.level) {
            for batch in level.chunk_by(|a, b| a.batch == b.batch) {
                let batch_started = Instant::now();
                if runtime_logging_enabled() {
                    eprintln!(
                        "[rsrs][replay] level={} batch={} rows={} cycles={}/{} starting",
                        batch[0].level, batch[0].batch + 1, rows, replayed_cycles, cycles.len(),
                    );
                }
                let ids = batch
                    .iter()
                    .map(|entry| entry.cycle.sample_id_factor())
                    .collect::<Vec<_>>();
                let lus = batch.iter().map(|entry| &entry.cycle).collect::<Vec<_>>();
                parallel_update_id_workspace(batch[0].level, pool, &ids, suffix, rows, budget, batch[0].cycle.adjoint_id)
                    .map_err(|error| SampleError::Provider(error.to_string()))?;
                parallel_update_completed_lu_workspace(batch[0].level, pool, &lus, suffix, rows, budget)
                    .map_err(|error| SampleError::Provider(error.to_string()))?;
                for cycle in lus {
                    for &index in cycle.redundant_indices() {
                        active[index] = false;
                    }
                }
                replayed_cycles += batch.len();
                if runtime_logging_enabled() {
                    eprintln!(
                        "[rsrs][replay] level={} batch={} cycles={}/{} complete batch_seconds={:.3} elapsed_seconds={:.3}",
                        batch[0].level, batch[0].batch + 1, replayed_cycles, cycles.len(),
                        batch_started.elapsed().as_secs_f64(), replay_started.elapsed().as_secs_f64(),
                    );
                }
            }
            let columns = active
                .iter()
                .enumerate()
                .filter_map(|(i, &keep)| keep.then_some(i))
                .collect::<Vec<_>>();
            let compact_started = Instant::now();
            if runtime_logging_enabled() {
                eprintln!("[rsrs][replay] level={} compaction starting active_dofs={} rows={}",
                    level[0].level, columns.len(), rows);
            }
            suffix.finish_level(level[0].level, &columns)?;
            suffix.level_committed()?;
            if runtime_logging_enabled() {
                eprintln!("[rsrs][replay] level={} compaction complete seconds={:.3} elapsed_seconds={:.3}",
                    level[0].level, compact_started.elapsed().as_secs_f64(), replay_started.elapsed().as_secs_f64());
            }
            last_level = Some(level[0].level);
        }
        if last_level.is_none() {
            // A preceding passive level can still have a published checkpoint.
            suffix.finish_level(0, &(0..suffix.dimension()).collect::<Vec<_>>())?;
        }
        Ok(())
    })?;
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

    #[cfg(test)]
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
            application_schedules: Default::default(),
            checkpoint_segments: None,
        })
    }

    /// Persist the complete factor collection in the configured atomic format.
    /// JSON remains the default; segmented payloads are explicitly opt-in.
    /// The sample workspace remains a separate payload and is referenced by
    /// the streaming checkpoint metadata.
    pub fn save_snapshot(&self, path: impl AsRef<std::path::Path>) -> std::io::Result<()>
    where
        Item: Serialize,
    {
        if segmented_checkpoints_requested()? {
            return self.save_snapshot_segmented(path);
        }
        CheckpointStore::new(path).write_payload(&FactorSnapshotRef {
            version: 1,
            dimension: self.dimension,
            cycles: &self.cycles,
            active_indices: &self.active_indices,
            diagonal: &self.diagonal,
        })
    }

    /// Write a typed immutable payload and an atomic, checksummed manifest.
    pub fn save_snapshot_segmented(&self, path: impl AsRef<std::path::Path>) -> std::io::Result<()>
    where Item: Serialize {
        let path=path.as_ref();
        let mut state=self.checkpoint_segments.clone().unwrap_or_default();
        state.prepare(path)?;
        let suffix=FactorSnapshotRef { version:1,dimension:self.dimension,
            cycles:&self.cycles[state.cycles..],active_indices:&[],
            diagonal:&self.diagonal[state.diagonal..] };
        state.write(path,self.dimension,std::any::type_name::<Item>(),&self.active_indices,
            self.cycles.len(),self.diagonal.len(),&suffix)
    }

    /// Restore a factor collection and recreate its apply pool.
    pub fn load_snapshot(
        path: impl AsRef<std::path::Path>,
        rayon_threads: usize,
    ) -> Result<Self, SampledCycleError>
    where
        Item: DeserializeOwned,
    {
        let (snapshot,segments) = read_factor_file::<Item>(path.as_ref())
            .map_err(|error| SampledCycleError::InvalidPlan(error.to_string()))?;
        let mut factors=Self::from_snapshot(snapshot, rayon_threads)?;
        factors.checkpoint_segments=segments;
        Ok(factors)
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
                minimum_sample_rows_required: 0,
                sample_budget_shortfall: 0,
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
                ..Default::default()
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
            application_schedules: Default::default(),
            checkpoint_segments: None,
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
            ..Default::default()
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
                ram_workspace_policy: Default::default(),
                sample_use: crate::configuration::SampleUse::FullCache,
                sample_oversampling: 8.into(),
                fail_if_insufficient: true,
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
        let mut workspace = InMemorySampleWorkspace::with_policy(samples, options.ram_workspace_policy)?;
        if options.sample_use == SampleUse::FullCache || plan.levels.is_empty() {
            workspace.activate_prefix(sample_rows, |_| Ok(()))?;
        }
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
        let snapshot = std::env::var_os("RSRS_RESUME_FACTOR_SNAPSHOT").map(PathBuf::from);
        let next = if snapshot.is_some() {
            std::env::var("RSRS_RESUME_NEXT_LEVEL")
                .ok().and_then(|value| value.parse().ok())
                .ok_or_else(|| SampledCycleError::InvalidPlan("missing resume level position".into()))?
        } else { 0 };
        Self::factorize_workspace_from_checkpoint(workspace, sample_rows, plan, id_method,
            options, rayon_threads, symmetry, snapshot.as_deref().map(|path| (path, next)))
    }

    /// Continue a prepared workspace from a matching factor snapshot and next plan position.
    /// The caller can reopen the compact workspace with a different LRU size or tile width.
    #[allow(clippy::too_many_arguments)]
    pub fn factorize_workspace_from_checkpoint<Workspace>(
        workspace: &mut Workspace,
        sample_rows: usize,
        plan: &FactorizationPlan,
        id_method: IdMethod<Item::Real>,
        options: SampledFactorizationOptions<Item>,
        rayon_threads: usize,
        symmetry: MatrixSymmetry,
        resume: Option<(&std::path::Path, usize)>,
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
        if workspace.available_rows() < sample_rows {
            return Err(SampleError::InsufficientRows {
                requested: sample_rows,
                available: workspace.available_rows(),
            }
            .into());
        }
        if sample_rows < plan.required_sample_rows && options.fail_if_insufficient {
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
                workspace.available_rows(),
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
        let mut checkpoint_segments = crate::factor_segments::State::default();
        let use_segments = segmented_checkpoints_requested()
            .map_err(|error| SampledCycleError::InvalidPlan(error.to_string()))?;
        let resume_next_level = if let Some((path, next_level_position)) = resume {
            let (snapshot,segments) = read_factor_file::<Item>(path)
                .map_err(|error| SampledCycleError::InvalidPlan(error.to_string()))?;
            checkpoint_segments=segments.unwrap_or_default();
            if snapshot.dimension != dimension {
                return Err(SampledCycleError::InvalidPlan(format!(
                    "resume factor snapshot dimension {} differs from workspace dimension {}",
                    snapshot.dimension, dimension
                )));
            }
            if next_level_position > plan.levels.len() {
                return Err(SampledCycleError::InvalidPlan(format!(
                    "resume position {} exceeds the {} planned levels",
                    next_level_position,
                    plan.levels.len()
                )));
            }
            if symmetry == MatrixSymmetry::Hermitian && snapshot.cycles.iter().any(|entry| {
                entry.cycle.version == 1 && entry.cycle.id_factor.update.iter().any(|v| *v != v.conj())
            }) {
                return Err(SampledCycleError::InvalidPlan(
                    "this Hermitian checkpoint contains legacy transpose ID updates; restart factorization from the raw sketches".into()
                ));
            }
            let (restored_cycles, restored_active, restored_diagonal) =
                Self::restore_snapshot_parts(snapshot)?;
            cycles = restored_cycles;
            active = restored_active;
            diagonal = restored_diagonal;
            if runtime_logging {
                eprintln!(
                    "Resuming RSRS factorization at level {} with {} active DOFs and {} prior cycles",
                    plan.levels
                        .get(next_level_position)
                        .map(|level| level.level)
                        .unwrap_or(next_level_position),
                    active.iter().filter(|&&value| value).count(),
                    cycles.len()
                );
            }
            next_level_position
        } else {
            0
        };
        let mut cycle_reports = Vec::new();
        let mut batch_reports = Vec::new();
        let mut level_reports = Vec::new();
        let mut inherited_ranks = HashMap::<usize, Vec<usize>>::new();
        // Tolerance-driven legacy RSRS grows one shared active sample prefix
        // as levels progress. It never shrinks that prefix at a later level.
        let mut active_level_sample_rows = 0usize;
        let tolerance_rank_selection = !matches!(plan.rank_selection, RankSelection::Fixed { .. });
        if resume_next_level > 0 {
            // The portable factors already identify each box's retained and
            // eliminated DOFs. Recover the inherited ranks and growing prefix
            // even for checkpoints written before level-budget row activation.
            let mut previous_active = vec![true; dimension];
            for level in plan.levels.iter().take(resume_next_level) {
                if tolerance_rank_selection {
                    active_level_sample_rows =
                        active_level_sample_rows.max(level.tolerance_budget(
                            &previous_active,
                            &inherited_ranks,
                            plan.parent_rank_policy,
                            options.sample_oversampling,
                        ));
                }
                let parents = level
                    .batches
                    .iter()
                    .flat_map(|batch| &batch.cycles)
                    .filter_map(|cycle| {
                        cycle
                            .parent_id
                            .map(|parent| (&cycle.target_indices, parent))
                    })
                    .flat_map(|(indices, parent)| indices.iter().map(move |&index| (index, parent)))
                    .collect::<HashMap<_, _>>();
                inherited_ranks.clear();
                for entry in cycles.iter().filter(|entry| entry.level == level.level) {
                    let kept = entry.cycle.skeleton_indices();
                    if let Some(parent) = kept.first().and_then(|i| parents.get(i)) {
                        inherited_ranks.entry(*parent).or_default().push(kept.len());
                    }
                    for &i in entry.cycle.redundant_indices() {
                        previous_active[i] = false;
                    }
                }
            }
        }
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
            // Checkpoints store the next plan position, not a numeric tree
            // level: tolerance plans visit levels from root to leaves and
            // their numeric labels can therefore descend.
            if level_position < resume_next_level {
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
            let level_io_before = workspace.io_statistics();
            let level_memory_before = workspace.memory_statistics();
            let resident_memory_before = process_memory_snapshot().resident_bytes;
            let active_before = active.iter().filter(|&&value| value).count();
            let cycles_before = cycles.len();
            let reports_before_level = cycle_reports.len();
            if runtime_logging {
                eprintln!(
                    "[rsrs][begin] level={} step={}/{} active_dofs={} available_rows={} batches={} rayon_threads={} boxes_with_child_ranks={}",
                    planned_level.level, level_position + 1, plan.levels.len(), active_before,
                    sample_rows, planned_level.batches.len(), pool.current_num_threads(), inherited_ranks.len()
                );
            }
            let mut level_budget_required = 0usize;
            let mut level_budget_shortfall = 0usize;
            if tolerance_rank_selection {
                // Determine the level-wide request before processing batches.
                // This gives every cycle at a level the same active prefix,
                // matching the legacy grow-as-you-go tolerance path.
                let required_this_level = planned_level.tolerance_budget(
                    &active,
                    &inherited_ranks,
                    plan.parent_rank_policy,
                    options.sample_oversampling,
                );
                active_level_sample_rows = active_level_sample_rows.max(required_this_level);
                level_budget_required = active_level_sample_rows;
                level_budget_shortfall = active_level_sample_rows.saturating_sub(sample_rows);
                if runtime_logging {
                    let action = if level_budget_shortfall == 0 {
                        "reuse"
                    } else if options.fail_if_insufficient {
                        "request_more"
                    } else {
                        "use_available"
                    };
                    eprintln!(
                        "[rsrs][level-budget] level={} active_dofs={} required_rows={} available_rows={} missing_rows={} action={}",
                        planned_level.level, active_before, level_budget_required, sample_rows,
                        level_budget_shortfall, action
                    );
                }
                if active_level_sample_rows > sample_rows && options.fail_if_insufficient {
                    return Err(SampleError::LevelInsufficientRows {
                        level: planned_level.level,
                        active_dofs: active_before,
                        requested: active_level_sample_rows,
                        available: sample_rows,
                    }
                    .into());
                }
            }
            if options.sample_use == SampleUse::LevelBudget {
                let requested = if tolerance_rank_selection {
                    active_level_sample_rows
                } else {
                    // DOFs can only be removed within a level. The largest
                    // eligible box on entry bounds every later batch prefix.
                    planned_level.batches.iter().flat_map(|batch| &batch.cycles).filter_map(|cycle| {
                        let target = filter_active(&cycle.target_indices, &active);
                        let selection = inherited_ranks.get(&cycle.box_id)
                            .and_then(|ranks| inherited_rank(plan.parent_rank_policy, ranks))
                            .map(crate::interpolative_decomposition::IdRankSelection::Fixed)
                            .unwrap_or_else(|| configured_rank::<Item>(plan.rank_selection));
                        if target.len() < 2 || matches!(selection,
                            crate::interpolative_decomposition::IdRankSelection::Fixed(rank) if rank == 0 || rank >= target.len()) {
                            return None;
                        }
                        let mut near = filter_active(&cycle.near_indices, &active);
                        near.extend_from_slice(&target);
                        near.sort_unstable();
                        near.dedup();
                        Some(active_cycle_sample_budget::<Item>(selection, target.len(), near.len(),
                            cycle.sample_rows, options.sample_oversampling))
                    }).max().unwrap_or(0)
                }.max(1).min(sample_rows);
                let prior = workspace.materialized_rows();
                let activation_start = Instant::now();
                if runtime_logging {
                    eprintln!("[rsrs][workspace] level={} selected_raw_rows={} previous_working_rows={} requested_prefix={} new_cached_rows={} prior_cycles={} active_dofs={}",
                        planned_level.level, sample_rows, prior, requested, requested.saturating_sub(prior), cycles.len(), active_before);
                }
                activate_workspace_rows(
                    workspace,
                    requested,
                    &cycles,
                    &pool,
                    options.maximum_batch_workspace_bytes,
                )?;
                if runtime_logging {
                    eprintln!("[rsrs][workspace-ready] level={} working_rows={} activation_elapsed={:.3}s",
                        planned_level.level, workspace.rows().min(sample_rows), activation_start.elapsed().as_secs_f64());
                }
            }
            let workspace_rows = workspace.rows().min(sample_rows);
            let mut next_inherited_ranks = HashMap::<usize, Vec<usize>>::new();
            for (batch_index, batch) in planned_level.batches.iter().enumerate() {
                let batch_started = Instant::now();
                let cycle_reports_before = cycle_reports.len();
                let active_batch_before = active.iter().filter(|&&value| value).count();
                let mut batch_budget_required = 0usize;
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
                        let cycle_budget = if tolerance_rank_selection {
                            active_level_sample_rows
                        } else {
                            active_cycle_sample_budget::<Item>(
                                rank_selection, target.len(), near.len(),
                                cycle_plan.sample_rows, options.sample_oversampling,
                            )
                        };
                        batch_budget_required = batch_budget_required.max(cycle_budget);
                        let local_sample_rows = match options.sample_use {
                            SampleUse::FullCache => sample_rows,
                            SampleUse::LevelBudget if tolerance_rank_selection => {
                                active_level_sample_rows.min(sample_rows)
                            }
                            SampleUse::LevelBudget => cycle_budget.min(sample_rows),
                        };
                        Some((
                            target,
                            near,
                            rank_selection,
                            local_sample_rows,
                            cycle_plan.parent_id,
                        ))
                    })
                    .collect::<Vec<_>>();
                level_budget_required = level_budget_required.max(batch_budget_required);
                level_budget_shortfall =
                    level_budget_shortfall.max(batch_budget_required.saturating_sub(sample_rows));
                if batch_budget_required > sample_rows && runtime_logging {
                    eprintln!(
                        "[rsrs][budget] level={} required_rows={} available_rows={} mode={:?}",
                        planned_level.level, batch_budget_required, sample_rows, options.sample_use
                    );
                }
                if batch_budget_required > sample_rows && !options.fail_if_insufficient {
                    // The user maximum is a hard cap. Continue with the
                    // available prefix, and make the shortfall explicit in
                    // the level report.
                } else if batch_budget_required > sample_rows {
                    return Err(SampleError::LevelInsufficientRows {
                        level: planned_level.level,
                        active_dofs: active_before,
                        requested: batch_budget_required,
                        available: sample_rows,
                    }
                    .into());
                }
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
                let snapshot_column_limit = effective_snapshot_column_limit::<Item>(
                    &options,
                    max_sample_rows,
                    workspace.has_z(),
                );
                let (task_tiles, task_tile_waves) = schedule_snapshot_tiles(
                    workspace, &task_columns, &task_sample_rows, snapshot_column_limit, &options,
                )?;
                let id_snapshot_tiles = task_tiles.len();
                let id_snapshot_waves = task_tile_waves.len();
                let mut maximum_concurrent_snapshot_tiles = task_tile_waves.iter().map(Vec::len).max().unwrap_or(0);
                let mut maximum_concurrent_snapshot_bytes = task_tile_waves.iter().map(|wave| wave.iter().map(|&i| task_tiles[i].bytes as u64).sum::<u64>()).max().unwrap_or(0);
                let mut maximum_snapshot_columns = task_tiles.iter().map(|t| t.columns.len()).max().unwrap_or(0);
                let mut nullification_worker_seconds = 0.0;
                let mut id_worker_seconds = 0.0;
                let mut block_extraction_worker_seconds = 0.0;
                let id_batch_setup_seconds = batch_started.elapsed().as_secs_f64();
                let id_started = Instant::now();
                let mut prepared = Vec::new();
                for wave in &task_tile_waves {
                    let mut wave_jobs = Vec::new();
                    for &tile_index in wave {
                        let tile = &task_tiles[tile_index];
                        let state = Arc::new(workspace.batch_snapshot(tile.rows, &tile.columns)?);
                        wave_jobs.extend(
                            tile.items.iter()
                                .map(|&task_index| (task_index, Arc::clone(&state))),
                        );
                    }
                    let dense_jobs = wave_jobs.len();
                    let mut kernel_times = vec![(0.0, 0.0); wave_jobs.len()];
                    let mut wave_prepared = pool.install(|| {
                        wave_jobs
                            .into_par_iter()
                            .zip(kernel_times.par_iter_mut())
                            .map(|((task_index, state), times)| {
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
                                    planned_level.level,
                                    dense_jobs,
                                    local_sample_rows.saturating_mul(near.len()).saturating_mul(near.len()),
                                    &worker_workspaces,
                                    |workspace| {
                                        let result = SampledSkeletonizationCycle::prepare_ranked_with_options_and_workspace(
                                            state.as_ref(),
                                            *local_sample_rows,
                                            target,
                                            near,
                                            *rank_selection,
                                            id_method,
                                            options.clone(),
                                            symmetry,
                                            workspace,
                                        );
                                        *times = (workspace.last_nullification_seconds, workspace.last_id_seconds);
                                        result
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
                    for (nullification, id) in kernel_times {
                        nullification_worker_seconds += nullification;
                        id_worker_seconds += id;
                    }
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
                    .map(|(_, cycle, _, _, _, _, _, _)| cycle.sample_id_factor())
                    .collect::<Vec<_>>();
                parallel_update_id_workspace(
                    planned_level.level,
                    &pool,
                    &prepared_cycles,
                    workspace,
                    workspace_rows,
                    options.maximum_batch_workspace_bytes,
                    symmetry == MatrixSymmetry::Hermitian,
                )?;
                let id_update_seconds = id_update_started.elapsed().as_secs_f64();
                let memory_after_id_update = process_memory_snapshot();
                let near_extraction_started = Instant::now();
                // Successful preparations retain their original task index, near columns
                // and row count. If every RAM task succeeded, LU can use the same
                // tile geometry. Each wave still takes a fresh post-ID snapshot.
                let (prepared_tiles, prepared_tile_waves) = if prepared.len() == tasks.len()
                    && workspace.resident_family(SampleFamily::YTest).is_some()
                {
                    (task_tiles, task_tile_waves)
                } else {
                    let columns: Vec<_> = prepared.iter().map(|entry| entry.2.clone()).collect();
                    let rows: Vec<_> = prepared.iter().map(|entry| entry.3).collect();
                    schedule_snapshot_tiles(workspace, &columns, &rows, snapshot_column_limit, &options)?
                };
                let near_snapshot_tiles = prepared_tiles.len();
                let near_snapshot_waves = prepared_tile_waves.len();
                maximum_concurrent_snapshot_tiles = maximum_concurrent_snapshot_tiles.max(prepared_tile_waves.iter().map(Vec::len).max().unwrap_or(0));
                maximum_concurrent_snapshot_bytes = maximum_concurrent_snapshot_bytes.max(prepared_tile_waves.iter().map(|wave| wave.iter().map(|&i| prepared_tiles[i].bytes as u64).sum::<u64>()).max().unwrap_or(0));
                maximum_snapshot_columns = maximum_snapshot_columns.max(prepared_tiles.iter().map(|t| t.columns.len()).max().unwrap_or(0));
                let near_batch_setup_seconds = near_extraction_started.elapsed().as_secs_f64();
                let mut computed = Vec::with_capacity(prepared.len());
                let mut prepared_slots = prepared.into_iter().map(Some).collect::<Vec<_>>();
                for wave in &prepared_tile_waves {
                    let mut wave_jobs = Vec::new();
                    for &tile_index in wave {
                        let tile = &prepared_tiles[tile_index];
                        let state = Arc::new(workspace.batch_snapshot(tile.rows, &tile.columns)?);
                        wave_jobs.extend(tile.items.iter().map(|&prepared_index| {
                            (
                                prepared_slots[prepared_index]
                                    .take()
                                    .expect("a prepared cycle belongs to exactly one tile"),
                                Arc::clone(&state),
                            )
                        }));
                    }
                    let dense_jobs = wave_jobs.len();
                    let mut extraction_times = vec![0.0; wave_jobs.len()];
                    let mut wave_computed = pool.install(|| {
                        wave_jobs
                            .into_par_iter()
                            .zip(extraction_times.par_iter_mut())
                            .map(
                                |(((
                                     task_index,
                                     prepared_cycle,
                                     near,
                                     local_sample_rows,
                                     target_size,
                                     near_size,
                                     id_seconds,
                                     parent_id,
                                 ), state), seconds)| {
                                    let started = Instant::now();
                                    let cycle = with_worker_workspace(
                                        options.reuse_worker_workspaces,
                                        planned_level.level,
                                        dense_jobs,
                                        local_sample_rows.saturating_mul(near.len()).saturating_mul(near.len()),
                                        &worker_workspaces,
                                        |workspace| {
                                            let result = SampledSkeletonizationCycle::finish_after_id_with_workspace(
                                                state.as_ref(),
                                                local_sample_rows,
                                                prepared_cycle,
                                                &near,
                                                options.clone(),
                                                workspace,
                                            );
                                            *seconds = workspace.last_block_extraction_seconds;
                                            result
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
                    block_extraction_worker_seconds += extraction_times.iter().sum::<f64>();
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
                    planned_level.level,
                    &pool,
                    &completed_cycles,
                    workspace,
                    workspace_rows,
                    options.maximum_batch_workspace_bytes,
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
                    id_batch_setup_seconds,
                    near_batch_setup_seconds,
                    id_snapshot_tiles,
                    near_snapshot_tiles,
                    id_snapshot_waves,
                    near_snapshot_waves,
                    maximum_concurrent_snapshot_tiles,
                    maximum_concurrent_snapshot_bytes,
                    maximum_snapshot_columns,
                    nullification_worker_seconds,
                    id_worker_seconds,
                    block_extraction_worker_seconds,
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
                    let mut targets = 0;
                    let mut near_sum = 0;
                    let mut largest_near = 0;
                    let mut skeletons = 0;
                    for cycle in batch_cycles {
                        targets += cycle.target_size;
                        near_sum += cycle.near_size;
                        largest_near = largest_near.max(cycle.near_size);
                        skeletons += cycle.skeleton_size;
                    }
                    let eliminated = active_batch_before - active_batch_after;
                    let rss = if process_memory.peak_resident_bytes > 0 {
                        format!(
                            "  RSS={:.1} MiB  peak_RSS={:.1} MiB",
                            process_memory.resident_bytes as f64 / 1_048_576.0,
                            process_memory.peak_resident_bytes as f64 / 1_048_576.0
                        )
                    } else {
                        String::new()
                    };
                    eprintln!(
                        concat!(
                            "\n[rsrs][batch] level={} batch={}/{}  completed_boxes={}/{} planned",
                            "\n  DOFs      active={}->{}  target={}",
                            "\n            skeleton={}  eliminated={}  near_dofs_summed={}  max_near_dofs_per_box={}",
                            "\n  Rows      max_used={}  workspace_rows={}",
                            "\n  Workers   nullification={:.3}s  ID={:.3}s  block_extraction={:.3}s (summed)",
                            "\n  Planning  ID_setup={:.3}s  block_setup={:.3}s",
                            "\n  Wall      ID_preparation={:.3}s  block_extraction_and_LU={:.3}s",
                            "\n  Updates   after_ID={:.3}s  after_LU={:.3}s (wall)",
                            "\n  Elapsed   batch={:.3}s  level={:.3}s  factorisation={:.3}s",
                            "\n  Storage   retained_factors={:.1} MiB  estimated_peak_snapshot={:.1} MiB{}",
                        ),
                        planned_level.level, batch_index + 1, planned_level.batches.len(),
                        completed_cycles, batch.cycles.len(), active_batch_before, active_batch_after,
                        targets, skeletons, eliminated, near_sum, largest_near, max_sample_rows, workspace_rows,
                        nullification_worker_seconds, id_worker_seconds, block_extraction_worker_seconds,
                        id_batch_setup_seconds, near_batch_setup_seconds,
                        id_seconds, near_extraction_seconds, id_update_seconds, lu_update_seconds,
                        batch_started.elapsed().as_secs_f64(), level_start.elapsed().as_secs_f64(),
                        total_start.elapsed().as_secs_f64(), retained_memory.total_bytes as f64 / 1_048_576.0,
                        maximum_concurrent_snapshot_bytes as f64 / 1_048_576.0,
                        rss,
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
            let level_cycles = &cycle_reports[reports_before_level..];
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
            if tolerance_rank_selection {
                level_budget_required = active_level_sample_rows;
                level_budget_shortfall = active_level_sample_rows.saturating_sub(sample_rows);
            }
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
            let level_io_after = workspace.io_statistics();
            let level_memory_after = workspace.memory_statistics();
            let read_seconds = (level_io_after.read_seconds - level_io_before.read_seconds).max(0.0);
            let write_seconds = (level_io_after.write_seconds - level_io_before.write_seconds).max(0.0);
            let disk_compaction_seconds = (level_io_after.compaction_seconds - level_io_before.compaction_seconds).max(0.0);
            let ram_compaction_seconds = (level_memory_after.compaction_seconds - level_memory_before.compaction_seconds).max(0.0);
            let row_activation_seconds = (level_memory_after.activation_seconds - level_memory_before.activation_seconds).max(0.0);
            let row_replay_seconds = (level_memory_after.replay_seconds - level_memory_before.replay_seconds).max(0.0);
            let elapsed_seconds = level_start.elapsed().as_secs_f64();
            level_reports.push(LevelReport {
                numerical_seconds: (elapsed_seconds - read_seconds - write_seconds - disk_compaction_seconds - ram_compaction_seconds - row_activation_seconds).max(0.0),
                elapsed_without_row_activation_seconds: (elapsed_seconds - row_activation_seconds - row_replay_seconds).max(0.0),
                workspace_read_seconds: read_seconds,
                workspace_write_seconds: write_seconds,
                workspace_compaction_seconds: disk_compaction_seconds,
                checkpoint_seconds: 0.0,
                ram_compaction_seconds, row_activation_seconds, row_replay_seconds,
                resident_memory_before_bytes: resident_memory_before,
                sample_resident_bytes: workspace.resident_bytes(),
                active_sample_rows: workspace.rows(),
                available_sample_rows: workspace.available_rows(),
                level: planned_level.level,
                boxes: cycles.len() - cycles_before,
                batches: planned_level.batches.len(),
                active_dofs_before: active_before,
                active_dofs_after: active.iter().filter(|&&value| value).count(),
                elapsed_seconds,
                maximum_sample_rows_used,
                minimum_sample_rows_required: level_budget_required,
                sample_budget_shortfall: level_budget_shortfall,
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
                checkpoint.next_level = level_position.saturating_add(1);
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
                checkpoint.workspace = workspace.checkpoint_path().map(|path| path.to_string_lossy().into_owned());
                checkpoint.workspace_generation = workspace.checkpoint_generation();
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
                let write_result = if use_segments {
                    checkpoint_segments.prepare(&factor_path)
                        .map_err(|error| SampledCycleError::InvalidPlan(error.to_string()))?;
                    let suffix=FactorSnapshotRef { version:1,dimension,
                        cycles:&cycles[checkpoint_segments.cycles..],active_indices:&[],
                        diagonal:&diagonal[checkpoint_segments.diagonal..] };
                    checkpoint_segments.write(&factor_path,dimension,std::any::type_name::<Item>(),
                        &checkpoint.active_columns,cycles.len(),diagonal.len(),&suffix)
                } else {
                    CheckpointStore::new(&factor_path).write_payload(&FactorSnapshotRef {
                        version:1,dimension,cycles:&cycles,
                        active_indices:&checkpoint.active_columns,diagonal:&diagonal })
                };
                write_result.map_err(|error| {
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
                if let Some(level) = level_reports.last_mut() {
                    level.checkpoint_seconds = checkpoint.checkpoint_seconds;
                }
                if runtime_logging {
                    eprintln!(
                        "[rsrs][checkpoint] level={} active_dofs={} path={}",
                        planned_level.level,
                        checkpoint.active_columns.len(),
                        store.path().display()
                    );
                }
            }
            workspace.level_committed()?;
            if runtime_logging {
                if let Some(level) = level_reports.last() {
                    let level_cycles = &cycle_reports[reports_before_level..];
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
                        "\n[rsrs][level] level={} boxes={} batches={} dofs={}->{}",
                        level.level,
                        level.boxes,
                        level.batches,
                        level.active_dofs_before,
                        level.active_dofs_after
                    );
                    eprintln!(
                        "  target_dofs={}  near_dofs_summed={}  skeleton_dofs={}  eliminated_dofs={}  max_sample_rows={}",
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
                        "  retained_factors={:.1} MiB",
                        level.retained_factor_bytes as f64 / 1_048_576.0
                    );
                    if level.resident_memory_bytes != 0 {
                        eprintln!(
                            "  process_memory  resident={:.1} MiB  peak={:.1} MiB",
                            level.resident_memory_bytes as f64 / 1_048_576.0,
                            level.peak_resident_memory_bytes as f64 / 1_048_576.0,
                        );
                    }
                }
            }
        }

        let active_indices = active
            .iter()
            .enumerate()
            .filter_map(|(index, &is_active)| is_active.then_some(index))
            .collect::<Vec<_>>();
        // The remaining dense block has one unknown per active DOF in each
        // fitted row. A small leaf budget may be insufficient when few boxes
        // compress, or when there were no eligible boxes at all.
        let residual_dimension = active_indices.len();
        if sample_rows < residual_dimension && options.fail_if_insufficient {
            return Err(SampleError::LevelInsufficientRows {
                level: plan.levels.last().map_or(0, |level| level.level.saturating_sub(1)),
                active_dofs: residual_dimension,
                requested: residual_dimension,
                available: sample_rows,
            }.into());
        }
        let final_sample_rows = if options.sample_use == SampleUse::LevelBudget && tolerance_rank_selection {
            active_level_sample_rows.max(residual_dimension).min(sample_rows)
        } else {
            sample_rows
        };
        if final_sample_rows > workspace.rows() {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(rayon_threads.max(1))
                .stack_size(RSRS_THREAD_STACK_BYTES)
                .build()
                .map_err(|error| SampledCycleError::InvalidPlan(error.to_string()))?;
            activate_workspace_rows(
                workspace,
                final_sample_rows,
                &cycles,
                &pool,
                options.maximum_batch_workspace_bytes,
            )?;
        }
        let extraction_started = Instant::now();
        if !active_indices.is_empty() {
            let state = workspace.batch_snapshot(final_sample_rows, &active_indices)?;
            let blocks = crate::dense_execution::scope_at_level(plan.levels.last().map_or(0, |l| l.level.saturating_sub(1)), rayon_threads, 0, || extract_sampled_near_blocks_with_symmetry(
                &state,
                final_sample_rows,
                &active_indices,
                &active_indices,
                options.diagonal_extraction.regularization,
                options.diagonal_extraction.solver,
                symmetry,
            ))?;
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
                    crate::dense_execution::scope_at_level(plan.levels.last().map_or(0, |l| l.level.saturating_sub(1)), rayon_threads, 0, || SquareBlock::from_pivot_method(
                        &final_block,
                        options.diagonal_pivot.method,
                        options.diagonal_pivot.shift,
                    ))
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
            .unwrap_or(0)
            .max(if active_indices.is_empty() { 0 } else { final_sample_rows });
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
            application_schedules: Default::default(),
            checkpoint_segments: if use_segments {Some(checkpoint_segments)} else {None},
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
        let workspace_memory = workspace.memory_statistics();
        let total_seconds = total_start.elapsed().as_secs_f64();
        let io_seconds = checkpoint_io_seconds
            + workspace_io.read_seconds
            + workspace_io.write_seconds
            + workspace_io.compaction_seconds;
        let report = FactorizationReport {
            ram_workspace_policy: format!("{:?}", options.ram_workspace_policy),
            ram_compaction_seconds: workspace_memory.compaction_seconds,
            row_activation_seconds: workspace_memory.activation_seconds,
            row_replay_seconds: workspace_memory.replay_seconds,
            numerical_seconds_excluding_memory_management: (total_seconds - io_seconds - workspace_memory.compaction_seconds - workspace_memory.activation_seconds).max(0.0),
            dimension,
            available_sample_rows: workspace.available_rows(),
            used_sample_rows: workspace.rows().min(sample_rows),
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
    fn joint_batch_ranges(&self) -> &[std::ops::Range<usize>] {
        self.application_schedules.batches.get_or_init(|| {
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
        }).as_slice()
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
            for batch in batches {
                self.apply_left_batch(
                    inverse,
                    &mut result,
                    batch.clone(),
                    CycleFactor::Id,
                    FactorMode::Transpose,
                    false,
                )?;
                self.apply_left_batch(
                    inverse,
                    &mut result,
                    batch.clone(),
                    CycleFactor::Upper,
                    FactorMode::NoTrans,
                    false,
                )?;
            }
            self.apply_diagonal_left(inverse, &mut result, FactorMode::NoTrans, false)?;
            for batch in batches.iter().rev() {
                self.apply_left_batch(
                    inverse,
                    &mut result,
                    batch.clone(),
                    CycleFactor::Lower,
                    FactorMode::NoTrans,
                    false,
                )?;
                self.apply_left_batch(
                    inverse,
                    &mut result,
                    batch.clone(),
                    CycleFactor::Id,
                    FactorMode::NoTrans,
                    false,
                )?;
            }
        } else {
            for batch in batches {
                self.apply_left_batch(
                    inverse,
                    &mut result,
                    batch.clone(),
                    CycleFactor::Id,
                    FactorMode::NoTrans,
                    true,
                )?;
                self.apply_left_batch(
                    inverse,
                    &mut result,
                    batch.clone(),
                    CycleFactor::Lower,
                    FactorMode::NoTrans,
                    true,
                )?;
            }
            self.apply_diagonal_left(inverse, &mut result, FactorMode::NoTrans, true)?;
            for batch in batches.iter().rev() {
                self.apply_left_batch(
                    inverse,
                    &mut result,
                    batch.clone(),
                    CycleFactor::Upper,
                    FactorMode::NoTrans,
                    true,
                )?;
                self.apply_left_batch(
                    inverse,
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
        operation_inverse: bool,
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
        let jobs = batch.len();
        let rhs = target.shape()[1];
        let key = (batch.start, batch.end, factor as u8, mode as u8, inverse, false);
        self.apply_pool.install(|| {
            let input: &DynArray<Item, 2> = target;
            let updates = self.cycles[batch]
                .par_iter()
                .map(|executed| {
                    let width = executed.cycle.skeleton_indices().len() + executed.cycle.redundant_indices().len();
                    let work = rhs.saturating_mul(width).saturating_mul(width);
                    crate::dense_execution::scope_application(operation_inverse, rhs, jobs, work, || match factor {
                    CycleFactor::Id => Ok(executed.cycle.id_left_update(input, mode, inverse)),
                    CycleFactor::Lower => executed.cycle.lower_left_update(input, mode, inverse),
                    CycleFactor::Upper => executed.cycle.upper_left_update(input, mode, inverse),
                })
                })
                .collect::<Result<Vec<_>, SampledCycleError>>()?;
            crate::application_commit::left(&self.application_schedules, key, target, updates,
                self.apply_pool.current_num_threads());
            Ok(())
        })
    }

    fn apply_diagonal_left(
        &self,
        operation_inverse: bool,
        target: &mut DynArray<Item, 2>,
        mode: FactorMode,
        inverse: bool,
    ) -> Result<(), SampledCycleError>
    where
        Item: Send + Sync,
    {
        use rayon::prelude::*;
        let rhs = target.shape()[1];
        let key = (0, 0, 3, mode as u8, inverse, false);
        self.apply_pool.install(|| {
            let input: &DynArray<Item, 2> = target;
            let updates = self.diagonal
                .par_iter()
                .map(|block| {
                    let work = ((block.storage_bytes() as usize) / std::mem::size_of::<Item>()).saturating_mul(rhs);
                    crate::dense_execution::scope_application(operation_inverse, rhs, self.diagonal.len(), work, || block
                        .left_update(input, mode, inverse)
                        .map_err(|error| SampledCycleError::LinearAlgebra(error.to_string())))
                })
                .collect::<Result<Vec<_>, SampledCycleError>>()?;
            crate::application_commit::left(&self.application_schedules, key, target, updates,
                self.apply_pool.current_num_threads());
            Ok(())
        })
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
            for batch in batches {
                self.apply_right_batch(
                    inverse,
                    result,
                    batch.clone(),
                    CycleFactor::Id,
                    FactorMode::NoTrans,
                    false,
                )?;
                self.apply_right_batch(
                    inverse,
                    result,
                    batch.clone(),
                    CycleFactor::Lower,
                    FactorMode::NoTrans,
                    false,
                )?;
            }
            self.apply_diagonal_right(inverse, result, FactorMode::NoTrans, false)?;
            for batch in batches.iter().rev() {
                self.apply_right_batch(
                    inverse,
                    result,
                    batch.clone(),
                    CycleFactor::Upper,
                    FactorMode::NoTrans,
                    false,
                )?;
                self.apply_right_batch(
                    inverse,
                    result,
                    batch.clone(),
                    CycleFactor::Id,
                    FactorMode::Transpose,
                    false,
                )?;
            }
        } else {
            for batch in batches {
                self.apply_right_batch(
                    inverse,
                    result,
                    batch.clone(),
                    CycleFactor::Id,
                    FactorMode::Transpose,
                    true,
                )?;
                self.apply_right_batch(
                    inverse,
                    result,
                    batch.clone(),
                    CycleFactor::Upper,
                    FactorMode::NoTrans,
                    true,
                )?;
            }
            self.apply_diagonal_right(inverse, result, FactorMode::NoTrans, true)?;
            for batch in batches.iter().rev() {
                self.apply_right_batch(
                    inverse,
                    result,
                    batch.clone(),
                    CycleFactor::Lower,
                    FactorMode::NoTrans,
                    true,
                )?;
                self.apply_right_batch(
                    inverse,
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
        operation_inverse: bool,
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
        let jobs = batch.len();
        let rhs = target.shape()[0];
        let key = (batch.start, batch.end, factor as u8, mode as u8, inverse, true);
        self.apply_pool.install(|| {
            let input: &DynArray<Item, 2> = target;
            let updates = self.cycles[batch]
                .par_iter()
                .map(|executed| {
                    let width = executed.cycle.skeleton_indices().len() + executed.cycle.redundant_indices().len();
                    let work = rhs.saturating_mul(width).saturating_mul(width);
                    crate::dense_execution::scope_application(operation_inverse, rhs, jobs, work, || match factor {
                    CycleFactor::Id => Ok(executed.cycle.id_right_update(input, mode, inverse)),
                    CycleFactor::Lower => executed.cycle.lower_right_update(input, mode, inverse),
                    CycleFactor::Upper => executed.cycle.upper_right_update(input, mode, inverse),
                })
                })
                .collect::<Result<Vec<_>, SampledCycleError>>()?;
            crate::application_commit::right(&self.application_schedules, key, target, updates,
                self.apply_pool.current_num_threads());
            Ok(())
        })
    }

    fn apply_diagonal_right(
        &self,
        operation_inverse: bool,
        target: &mut DynArray<Item, 2>,
        mode: FactorMode,
        inverse: bool,
    ) -> Result<(), SampledCycleError>
    where
        Item: Send + Sync,
    {
        use rayon::prelude::*;
        let rhs = target.shape()[0];
        let key = (0, 0, 3, mode as u8, inverse, true);
        self.apply_pool.install(|| {
            let input: &DynArray<Item, 2> = target;
            let updates = self.diagonal
                .par_iter()
                .map(|block| {
                    let work = ((block.storage_bytes() as usize) / std::mem::size_of::<Item>()).saturating_mul(rhs);
                    crate::dense_execution::scope_application(operation_inverse, rhs, self.diagonal.len(), work, || block
                        .right_update(input, mode, inverse)
                        .map_err(|error| SampledCycleError::LinearAlgebra(error.to_string())))
                })
                .collect::<Result<Vec<_>, SampledCycleError>>()?;
            crate::application_commit::right(&self.application_schedules, key, target, updates,
                self.apply_pool.current_num_threads());
            Ok(())
        })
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

    let invert = |items: &[Vec<usize>]| {
        let mut users = HashMap::<usize, Vec<usize>>::new();
        for (i, entries) in items.iter().enumerate() {
            for &entry in entries {
                users.entry(entry).or_default().push(i);
            }
        }
        users
    };
    let column_users = invert(columns_by_item);
    let block_users = invert(storage_blocks_by_item);
    let mut tiles = Vec::new();
    let mut remaining = vec![true; columns_by_item.len()];
    let mut remaining_count = remaining.len();
    while remaining_count > 0 {
        let mut current = Vec::new();
        let mut current_columns = HashSet::new();
        let mut current_blocks = HashSet::new();
        let mut missing: Vec<_> = columns_by_item.iter().map(Vec::len).collect();
        let mut overlap = vec![0; remaining.len()];
        loop {
            let candidate = (0..columns_by_item.len())
                .filter(|&item_index| remaining[item_index])
                .filter_map(|item_index| {
                    let added_columns = missing[item_index];
                    if !current.is_empty()
                        && current_columns.len().saturating_add(added_columns) > column_limit
                    {
                        return None;
                    }
                    Some((item_index, overlap[item_index], added_columns))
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
            for &column in &columns_by_item[item_index] {
                if current_columns.insert(column) {
                    for &i in &column_users[&column] {
                        missing[i] -= 1;
                    }
                }
            }
            for &block in &storage_blocks_by_item[item_index] {
                if current_blocks.insert(block) {
                    for &i in &block_users[&block] {
                        overlap[i] += 1;
                    }
                }
            }
        }
        tiles.push(current);
    }
    tiles
}

struct SnapshotTile {
    items: Vec<usize>,
    columns: Vec<usize>,
    rows: usize,
    bytes: usize,
}

fn schedule_snapshot_tiles<Item: Lapack, Workspace: MutableSampleWorkspace<Item>>(
    workspace: &Workspace,
    columns: &[Vec<usize>],
    rows: &[usize],
    limit: Option<usize>,
    options: &SampledFactorizationOptions<Item>,
) -> Result<(Vec<SnapshotTile>, Vec<Vec<usize>>), SampleError> {
    let blocks = columns
        .iter()
        .map(|cols| workspace.storage_blocks_for_columns(cols))
        .collect::<Result<Vec<_>, _>>()?;
    let items = partition_snapshot_tiles(columns, &blocks, limit);
    let tiles = snapshot_tile_metadata::<Item>(columns, rows, items, workspace.has_z());
    let sizes: Vec<_> = tiles.iter().map(|tile| tile.bytes).collect();
    let waves = partition_tile_waves(
        &sizes,
        options.maximum_batch_workspace_bytes,
        options.tile_scheduling_policy,
    );
    Ok((tiles, waves))
}

fn snapshot_tile_metadata<Item: rlst::RlstScalar>(
    columns_by_item: &[Vec<usize>],
    sample_rows_by_item: &[usize],
    tiles: Vec<Vec<usize>>,
    has_z: bool,
) -> Vec<SnapshotTile> {
    let families = if has_z { 4 } else { 2 };
    tiles
        .into_iter()
        .map(|items| {
            let rows = items
                .iter()
                .map(|&i| sample_rows_by_item[i])
                .max()
                .unwrap_or(0);
            let columns = tile_snapshot_columns(columns_by_item, &items);
            let bytes = rows
                .saturating_mul(columns.len())
                .saturating_mul(families)
                .saturating_mul(std::mem::size_of::<Item>());
            SnapshotTile {
                items,
                columns,
                rows,
                bytes,
            }
        })
        .collect()
}

/// Every tile in a wave observes one immutable pre-update workspace state.
fn partition_tile_waves(
    tile_bytes: &[usize],
    memory_ceiling: Option<usize>,
    policy: TileSchedulingPolicy,
) -> Vec<Vec<usize>> {
    if tile_bytes.is_empty() {
        return Vec::new();
    }
    if policy == TileSchedulingPolicy::MemoryFirst {
        return (0..tile_bytes.len()).map(|tile| vec![tile]).collect();
    }
    let Some(memory_ceiling) = memory_ceiling.filter(|&bytes| bytes > 0) else {
        return vec![(0..tile_bytes.len()).collect()];
    };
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
    fn resident_scatter_preserves_overlapping_complex_updates_and_row_windows() {
        use rlst::base_types::c64;
        let rows = 2048;
        let columns = 16;
        let positions: HashMap<_, _> = (0..columns).map(|i| (100 + i, columns - 1 - i)).collect();
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(3)
            .build()
            .unwrap();
        for count in [3, rows] {
            let mut target = DynArray::<c64, 2>::from_shape([rows + 2, columns]);
            let mut expected = DynArray::<c64, 2>::from_shape([rows + 2, columns]);
            let mut updates = Vec::new();
            for value in [1e16, -1e16, 1.0] {
                let mut indices: Vec<_> = (100..100 + columns).collect();
                indices.push(100); // Duplicate inside a panel as well as between panels.
                let values = DynArray::from_shape_and_vec(
                    [count, indices.len()],
                    vec![c64::new(value, -value); count * indices.len()],
                );
                for (column, global) in indices.iter().enumerate() {
                    for row in 0..count {
                        expected[[row + 1, positions[global]]] += values[[row, column]];
                    }
                }
                updates.push(IndexedRightUpdate { indices, values });
            }
            commit_resident_updates(&pool, &mut target, &positions, 1, count, &updates).unwrap();
            assert_eq!(target.data().unwrap(), expected.data().unwrap());
        }
    }

    #[test]
    fn tiled_updates_use_original_sources_and_preserve_scatter_order() {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(2)
            .build()
            .unwrap();
        // First group requires a common snapshot. Second can stream boxes and
        // shares an additive destination. The five rows give an uneven last tile.
        for pairs in [[(0, 1), (1, 2), (0, 2)], [(0, 3), (1, 3), (1, 2)]] {
            let cycles = pairs.map(|(source, dest)| ([source], [dest]));
            let refs = cycles.iter().collect::<Vec<_>>();
            let mut test = DynArray::<f64, 2>::from_shape([5, 4]);
            let original = |row: usize, col: usize| (10 * row + col + 1) as f64;
            for row in 0..5 {
                for col in 0..4 {
                    test[[row, col]] = original(row, col);
                }
            }
            let mut workspace = InMemorySampleWorkspace::new(SampleBlock {
                y_test: test,
                y_sketch: DynArray::from_shape([5, 4]),
                z_test: None,
                z_sketch: None,
            })
            .unwrap();
            parallel_workspace_right_updates(
                0,
                &pool,
                &mut workspace,
                SampleFamily::YTest,
                5,
                &refs,
                Some(128),
                |c| (&c.0, &c.1),
                |cycle, gathered| {
                    assert!(gathered.shape()[0] < 5);
                    let mut values = DynArray::from_shape(gathered.shape());
                    values.fill_from(gathered);
                    Ok(IndexedRightUpdate {
                        indices: cycle.1.to_vec(),
                        values,
                    })
                },
            )
            .unwrap();
            let result = workspace
                .read_family_columns(SampleFamily::YTest, 5, &[0, 1, 2, 3])
                .unwrap();
            for row in 0..5 {
                for col in 0..4 {
                    let mut expected = original(row, col);
                    for &(src, dst) in &pairs {
                        if dst == col {
                            expected += original(row, src);
                        }
                    }
                    assert_eq!(result[[row, col]], expected);
                }
            }
        }
    }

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
        let metadata = snapshot_tile_metadata::<f64>(&columns, &rows, tiles, false);
        let sizes: Vec<_> = metadata.iter().map(|tile| tile.bytes).collect();
        let bytes_per_tile = 10 * 2 * 2 * std::mem::size_of::<f64>();
        assert_eq!(sizes, vec![bytes_per_tile; 3]);
        assert_eq!(
            partition_tile_waves(
                &sizes,
                Some(2 * bytes_per_tile),
                TileSchedulingPolicy::ParallelismFirst,
            ),
            vec![vec![0, 1], vec![2]]
        );
        assert_eq!(
            partition_tile_waves(
                &sizes,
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
        // The tolerance budget for the second level has base 14; the
        // original 12 identity rows still drive the fixed case.
        let sample_rows = n + 2;
        let mut test = DynArray::<c64, 2>::from_shape([sample_rows, n]);
        for index in 0..n {
            test[[index, index]] = c64::new(1.0, 0.0);
        }
        let mut y = DynArray::<c64, 2>::from_shape([sample_rows, n]);
        let mut z = DynArray::<c64, 2>::from_shape([sample_rows, n]);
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
        let segmented_path = directory.path().join("factor-segmented.json");
        factors.save_snapshot_segmented(&segmented_path).unwrap();
        let (stored, _) = read_factor_file::<c64>(&segmented_path).unwrap();
        assert_eq!(serde_json::to_value(&stored).unwrap(),
            serde_json::to_value(factors.snapshot()).unwrap());
        let segmented = SampledMultilevelFactorization::load_snapshot(&segmented_path,2).unwrap();
        for mode in [
            FactorMode::NoTrans,
            FactorMode::Transpose,
            FactorMode::Adjoint,
            FactorMode::Conjugate,
        ] {
            let expected = factors.apply(&rhs, mode, false).unwrap();
            let actual = restored.apply(&rhs, mode, false).unwrap();
            let disk_actual = restored_from_disk.apply(&rhs, mode, false).unwrap();
            let segmented_actual = segmented.apply(&rhs, mode, false).unwrap();
            for row in 0..n {
                for column in 0..2 {
                    assert!(
                        RlstScalar::abs(expected[[row, column]] - actual[[row, column]]) < 2.0e-9
                    );
                    assert!(
                        RlstScalar::abs(expected[[row, column]] - disk_actual[[row, column]])
                            < 2.0e-9
                    );
                    // LU snapshot restoration uses explicit dense matrices and inverses.
                    // Compare identical restored paths exactly;
                    // compare against the original factor to rounding tolerance.
                    assert_eq!(actual[[row,column]],segmented_actual[[row,column]]);
                    assert!(RlstScalar::abs(expected[[row,column]]-segmented_actual[[row,column]]) < 2.0e-9);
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
            ram_workspace_policy: Default::default(),
            sample_use: crate::configuration::SampleUse::FullCache,
            // This explicit 12-row fixture validates workspace
            // compaction, independently of the production oversampling
            // floor used for dynamically planned cycles.
            sample_oversampling: 0.into(),
            fail_if_insufficient: true,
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
                    ram_workspace_policy: Default::default(),
                    sample_use: crate::configuration::SampleUse::FullCache,
                    sample_oversampling: 0.into(),
                    fail_if_insufficient: true,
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
            // Peak storage includes the original width, even though the
            // final level retains only six active columns.
            (4 * n * n * std::mem::size_of::<c64>()) as u64
        );
        assert_eq!(report.levels.last().unwrap().sample_resident_bytes,
                   (4 * n * 6 * std::mem::size_of::<c64>()) as u64);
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
                sample_rows,
                &tolerance_plan,
                IdMethod::Rrqr,
                SampledFactorizationOptions {
                    ram_workspace_policy: Default::default(),
                    sample_use: crate::configuration::SampleUse::FullCache,
                    sample_oversampling: 0.into(),
                    fail_if_insufficient: true,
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
        // All RAM policies must preserve the actual linear operator, including
        // replay onto newly activated rows and the adjoint-cache convention.
        for adjoint_cache in [false, true] {
            let mut raw = provider.read_block(0, sample_rows).unwrap();
            // A shortened identity prefix cannot see later DOFs. Use dense
            // deterministic complex probes so every active prefix spans the
            // local near fields, as production random sketches do.
            let mix = |mut value: u64| {
                value = (value ^ (value >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
                value = (value ^ (value >> 27)).wrapping_mul(0x94d049bb133111eb);
                (value ^ (value >> 31)) as f64 / u64::MAX as f64 - 0.5
            };
            for row in 0..sample_rows {
                for column in 0..n {
                    let index = (row * n + column) as u64 + 1;
                    raw.y_test[[row, column]] = c64::new(mix(index), mix(index + 12345));
                    raw.z_test.as_mut().unwrap()[[row, column]] = c64::new(mix(index + 999), mix(index + 77777));
                }
            }
            for row in 0..sample_rows {
                for column in 0..n {
                    raw.y_sketch[[row, column]] = (0..n).map(|k| matrix[[column, k]] * raw.y_test[[row, k]]).sum();
                    raw.z_sketch.as_mut().unwrap()[[row, column]] = (0..n).map(|k| matrix[[k, column]] * raw.z_test.as_ref().unwrap()[[row, k]]).sum();
                }
            }
            if adjoint_cache {
                conjugate_in_place(raw.z_test.as_mut().unwrap());
                conjugate_in_place(raw.z_sketch.as_mut().unwrap());
            }
            let policy_provider = InMemorySampleProvider::new(raw,
                if adjoint_cache { ZMode::Adjoint } else { ZMode::Transpose }).unwrap();
            let mut reference = None;
            for policy in [crate::configuration::RamWorkspacePolicy::Compact,
                           crate::configuration::RamWorkspacePolicy::FullWidth,
                           crate::configuration::RamWorkspacePolicy::Legacy] {
                let policy_options = SampledFactorizationOptions {
                    ram_workspace_policy: policy,
                    sample_use: crate::configuration::SampleUse::LevelBudget,
                    sample_oversampling: 0.into(), fail_if_insufficient: true,
                    nullification: NullificationMethod::Projection {
                        solver: RegularizedLeastSquaresMethod::Cholesky, regularization,
                    },
                    near_extraction: extraction, diagonal_extraction: extraction,
                    near_pivot: PivotOptions { method: PivotMethod::Lu, shift: 0.0 },
                    diagonal_pivot: PivotOptions { method: PivotMethod::LuHybrid, shift: 0.0 },
                    snapshot_tile_columns: None, maximum_batch_workspace_bytes: None,
                    tile_scheduling_policy: TileSchedulingPolicy::ParallelismFirst,
                    reuse_worker_workspaces: true, rayon_threads_by_level: None,
                };
                let (candidate, candidate_report) = SampledMultilevelFactorization::factorize_planned_with_report_and_options(
                    &policy_provider, sample_rows, &plan, IdMethod::Rrqr,
                    policy_options, 2, MatrixSymmetry::General).unwrap();
                if policy == crate::configuration::RamWorkspacePolicy::Legacy {
                    assert_eq!(candidate_report.ram_compaction_seconds, 0.0);
                    assert!(candidate_report.row_replay_seconds > 0.0);
                    assert!(candidate_report.levels[0].active_sample_rows < sample_rows);
                }
                let mut actions = Vec::new();
                for mode in [FactorMode::NoTrans, FactorMode::Transpose, FactorMode::Adjoint, FactorMode::Conjugate] {
                    for inverse in [false, true] { actions.push(candidate.apply(&rhs, mode, inverse).unwrap()); }
                }
                if let Some(expected) = reference.as_ref() {
                    let expected: &Vec<DynArray<c64, 2>> = expected;
                    for (actual, expected) in actions.iter().zip(expected) {
                        for (a, b) in actual.data().unwrap().iter().zip(expected.data().unwrap()) {
                            assert!(RlstScalar::abs(*a - *b) < 2.0e-9, "policy {policy:?} changed a factor action");
                        }
                    }
                } else { reference = Some(actions); }
            }
        }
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
    fn reused_worker_workspace_allows_nested_entry() {
        let workspaces = vec![Mutex::new(RegularizedLeastSquaresWorkspace::<f64>::default())];
        let result = with_worker_workspace(true, 0, 1, 1, &workspaces, |_| {
            with_worker_workspace(true, 0, 1, 1, &workspaces, |_| Ok(17))
        });
        assert_eq!(result.unwrap(), 17);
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
