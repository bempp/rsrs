//! Optional adapter from the topology-only Tetraleaf octree to RSRS schedules.
//!
//! Tetraleaf intentionally does not retain application data.  The caller must
//! therefore pass the finest-level Morton key for every matrix row/column in
//! operator order.  This adapter maps those keys back to leaves without
//! reordering or deduplicating operator indices.

use mpi::traits::CommunicatorCollectives;
use rsrs_core::configuration::{ParentRankPolicy, RankSelection};
use rsrs_core::scheduling::{
    build_fixed_rank_plan_with_budget_options, build_fixed_rank_plan_with_options,
    build_tolerance_plan_with_options, BatchingStrategy, FactorizationPlan, FixedRankSamplingMode,
    HierarchyBox, HierarchyLevel,
};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::error::Error;
use std::fmt::{Display, Formatter};
use tetraleaf_octree::{morton, MortonKey, Octree};

/// Failures while joining a topology-only Tetraleaf tree to operator indices.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TetraleafAdapterError {
    /// Distributed data ownership is not yet represented by an RSRS plan.
    MultipleRanks { ranks: usize },
    /// A finest-level input key was not contained in a local leaf.
    MissingLocalLeaf { operator_index: usize },
    /// The requested minimum level is not below the deepest occupied level.
    InvalidMinimumLevel {
        minimum_level: usize,
        maximum_level: usize,
    },
}

impl Display for TetraleafAdapterError {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::MultipleRanks { ranks } => write!(
                formatter,
                "the Tetraleaf RSRS adapter currently requires one MPI rank, got {ranks}"
            ),
            Self::MissingLocalLeaf { operator_index } => write!(
                formatter,
                "operator key at index {operator_index} is not contained in a local Tetraleaf leaf"
            ),
            Self::InvalidMinimumLevel {
                minimum_level,
                maximum_level,
            } => write!(
                formatter,
                "minimum level {minimum_level} must be below maximum occupied level {maximum_level}"
            ),
        }
    }
}

impl Error for TetraleafAdapterError {}

/// Build an RSRS fixed-rank plan from a Tetraleaf topology.
pub fn fixed_rank_plan_from_tetraleaf<C: CommunicatorCollectives>(
    tree: &Octree<'_, C>,
    fine_keys_in_operator_order: &[MortonKey],
    minimum_level: usize,
    rank: usize,
    oversampling: impl Into<rsrs_core::configuration::Oversampling>,
) -> Result<FactorizationPlan, TetraleafAdapterError> {
    fixed_rank_plan_from_tetraleaf_with_options(
        tree,
        fine_keys_in_operator_order,
        minimum_level,
        rank,
        oversampling,
        FixedRankSamplingMode::PerLevel,
        BatchingStrategy::ConservativeDisjointNearFields,
    )
}

/// Build an RSRS fixed-rank plan with explicit sampling and batching policies.
#[allow(clippy::too_many_arguments)]
pub fn fixed_rank_plan_from_tetraleaf_with_options<C: CommunicatorCollectives>(
    tree: &Octree<'_, C>,
    fine_keys_in_operator_order: &[MortonKey],
    minimum_level: usize,
    rank: usize,
    oversampling: impl Into<rsrs_core::configuration::Oversampling>,
    sampling_mode: FixedRankSamplingMode,
    batching_strategy: BatchingStrategy,
) -> Result<FactorizationPlan, TetraleafAdapterError> {
    let levels = hierarchy_from_tetraleaf(tree, fine_keys_in_operator_order, minimum_level)?;
    Ok(build_fixed_rank_plan_with_options(
        fine_keys_in_operator_order.len(),
        &levels,
        rank,
        oversampling,
        sampling_mode,
        batching_strategy,
    ))
}

/// Build a fixed-rank plan while enforcing a minimum sample budget.
#[allow(clippy::too_many_arguments)]
pub fn fixed_rank_plan_from_tetraleaf_with_budget_options<C: CommunicatorCollectives>(
    tree: &Octree<'_, C>,
    fine_keys_in_operator_order: &[MortonKey],
    minimum_level: usize,
    rank: usize,
    oversampling: impl Into<rsrs_core::configuration::Oversampling>,
    minimum_rows: usize,
    sampling_mode: FixedRankSamplingMode,
    batching_strategy: BatchingStrategy,
) -> Result<FactorizationPlan, TetraleafAdapterError> {
    let levels = hierarchy_from_tetraleaf(tree, fine_keys_in_operator_order, minimum_level)?;
    Ok(build_fixed_rank_plan_with_budget_options(
        fine_keys_in_operator_order.len(),
        &levels,
        rank,
        oversampling,
        minimum_rows,
        sampling_mode,
        batching_strategy,
    ))
}

/// Build a tolerance-selected plan from a Tetraleaf topology.
pub fn tolerance_plan_from_tetraleaf_with_options<C: CommunicatorCollectives>(
    tree: &Octree<'_, C>,
    fine_keys_in_operator_order: &[MortonKey],
    minimum_level: usize,
    rank_selection: RankSelection,
    parent_rank_policy: ParentRankPolicy,
    batching_strategy: BatchingStrategy,
) -> Result<FactorizationPlan, TetraleafAdapterError> {
    let levels = hierarchy_from_tetraleaf(tree, fine_keys_in_operator_order, minimum_level)?;
    Ok(build_tolerance_plan_with_options(
        fine_keys_in_operator_order.len(),
        &levels,
        rank_selection,
        parent_rank_policy,
        batching_strategy,
    ))
}

/// Convert Tetraleaf topology to the leaf-to-root hierarchy consumed by RSRS.
pub fn hierarchy_from_tetraleaf<C: CommunicatorCollectives>(
    tree: &Octree<'_, C>,
    fine_keys_in_operator_order: &[MortonKey],
    minimum_level: usize,
) -> Result<Vec<HierarchyLevel>, TetraleafAdapterError> {
    let ranks = tree.comm().size() as usize;
    if ranks != 1 {
        return Err(TetraleafAdapterError::MultipleRanks { ranks });
    }

    let maximum_level = tree.global_max_level();
    if minimum_level >= maximum_level {
        return Err(TetraleafAdapterError::InvalidMinimumLevel {
            minimum_level,
            maximum_level,
        });
    }

    let mut box_points = HashMap::<MortonKey, Vec<usize>>::new();
    for (operator_index, &fine_key) in fine_keys_in_operator_order.iter().enumerate() {
        let leaf = tree
            .local_leaf(fine_key)
            .ok()
            .flatten()
            .ok_or(TetraleafAdapterError::MissingLocalLeaf { operator_index })?;
        box_points.entry(leaf).or_default().push(operator_index);
    }

    let neighbour_map = tree.neighbour_map();
    let mut level_keys = tree.leaf_keys().iter().copied().collect::<BTreeSet<_>>();
    let mut current_level = maximum_level;
    let mut levels = Vec::new();
    while current_level > minimum_level {
        let keys = level_keys.iter().copied().collect::<Vec<_>>();
        let key_ids = keys
            .iter()
            .enumerate()
            .map(|(id, &key)| (key, id))
            .collect::<HashMap<_, _>>();
        let next_keys = next_level_keys(&level_keys, current_level, maximum_level);
        let next_key_ids = next_keys
            .iter()
            .copied()
            .enumerate()
            .map(|(id, key)| (key, id))
            .collect::<HashMap<_, _>>();
        let boxes = keys
            .iter()
            .enumerate()
            .map(|(id, &key)| {
                let mut near_box_ids = neighbour_map
                    .get(&key)
                    .into_iter()
                    .flatten()
                    .copied()
                    .filter(|candidate| {
                        current_level == maximum_level || morton::level(*candidate) == current_level
                    })
                    .filter_map(|candidate| key_ids.get(&candidate).copied())
                    .collect::<Vec<_>>();
                near_box_ids.push(id);
                near_box_ids.sort_unstable();
                near_box_ids.dedup();
                let mut indices = box_points.get(&key).cloned().unwrap_or_default();
                // Preserve every operator row while matching the historical
                // adapter's deterministic index ordering.
                indices.sort_unstable();
                let parent = morton::parent(key);
                let parent_id = parent
                    .and_then(|candidate| next_key_ids.get(&candidate))
                    .or_else(|| next_key_ids.get(&key))
                    .copied();
                HierarchyBox {
                    id,
                    indices,
                    near_box_ids,
                    parent_id,
                    launch: current_level < maximum_level || morton::level(key) == maximum_level,
                }
            })
            .collect();
        levels.push(HierarchyLevel {
            level: current_level,
            boxes,
        });

        let mut next_box_points = BTreeMap::<MortonKey, Vec<usize>>::new();
        for key in &keys {
            let parent = morton::parent(*key);
            let destination =
                if let Some(parent) = parent.filter(|key| next_key_ids.contains_key(key)) {
                    parent
                } else if next_key_ids.contains_key(key) {
                    *key
                } else {
                    continue;
                };
            next_box_points
                .entry(destination)
                .or_default()
                .extend(box_points.get(key).into_iter().flatten().copied());
        }
        box_points = next_box_points.into_iter().collect();
        level_keys = next_keys;
        current_level -= 1;
    }
    Ok(levels)
}

fn next_level_keys(
    level_keys: &BTreeSet<MortonKey>,
    current_level: usize,
    maximum_level: usize,
) -> BTreeSet<MortonKey> {
    level_keys
        .iter()
        .filter_map(|&key| {
            let key_level = morton::level(key);
            if current_level == maximum_level {
                if key_level == maximum_level {
                    morton::parent(key)
                } else {
                    Some(key)
                }
            } else if key_level == current_level - 1 {
                Some(key)
            } else {
                morton::parent(key)
            }
        })
        .filter(|key| current_level == maximum_level || morton::level(*key) == current_level - 1)
        .collect()
}
