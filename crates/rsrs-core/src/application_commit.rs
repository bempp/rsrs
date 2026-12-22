//! Stable destination-owned commits for immutable factor application batches.
use crate::elementary_factor::{
    commit_left_update, commit_right_update, IndexedLeftUpdate, IndexedRightUpdate,
};
use rayon::prelude::*;
use rlst::{dense::array::DynArray, RlstScalar};
use std::{
    collections::HashMap,
    ops::Range,
    sync::{Arc, Mutex, OnceLock},
};

pub(crate) type Key = (usize, usize, u8, u8, bool, bool);

#[derive(Default)]
pub(crate) struct Schedules {
    pub batches: OnceLock<Vec<Range<usize>>>,
    commits: Mutex<HashMap<Key, Arc<Plan>>>,
}

#[derive(Debug)]
struct Plan {
    destinations: Vec<usize>,
    offsets: Vec<usize>,
    contributions: Vec<(usize, usize)>,
}

impl Plan {
    fn new<'a>(indices: impl Iterator<Item = &'a [usize]>) -> Self {
        let mut entries = Vec::new();
        for (panel, indices) in indices.enumerate() {
            entries.extend(
                indices
                    .iter()
                    .enumerate()
                    .map(|(local, &global)| (global, panel, local)),
            );
        }
        // Stable order for overlapping additions, including duplicates inside
        // a factor. All numerical deltas are computed before any target write.
        entries.sort_by_key(|&(global, _, _)| global);
        let mut plan = Self {
            destinations: Vec::new(),
            offsets: Vec::new(),
            contributions: Vec::with_capacity(entries.len()),
        };
        for (global, panel, local) in entries {
            if plan.destinations.last() != Some(&global) {
                plan.destinations.push(global);
                plan.offsets.push(plan.contributions.len());
            }
            plan.contributions.push((panel, local));
        }
        plan.offsets.push(plan.contributions.len());
        plan
    }

    fn range(&self, first: usize, end: usize) -> Range<usize> {
        self.destinations.partition_point(|&d| d < first)
            ..self.destinations.partition_point(|&d| d < end)
    }
}

impl Schedules {
    fn plan<'a>(&self, key: Key, indices: impl Iterator<Item = &'a [usize]>) -> Arc<Plan> {
        let mut plans = self
            .commits
            .lock()
            .expect("factor commit cache lock poisoned");
        plans
            .entry(key)
            .or_insert_with(|| Arc::new(Plan::new(indices)))
            .clone()
    }
}

fn use_plan(work: usize, threads: usize) -> bool {
    static POLICY: OnceLock<String> = OnceLock::new();
    match POLICY
        .get_or_init(|| {
            std::env::var("RSRS_EXPERIMENT_APPLY_COMMIT").unwrap_or_else(|_| "serial".into())
        })
        .as_str()
    {
        "serial" => false,
        "planned" => true,
        "auto" => threads > 1 && work >= 32 * 1024,
        other => panic!("invalid RSRS_EXPERIMENT_APPLY_COMMIT {other:?}"),
    }
}

/// Called inside the factor's application pool, after the immutable read barrier.
pub(crate) fn left<Item: RlstScalar + Send + Sync>(
    schedules: &Schedules,
    key: Key,
    target: &mut DynArray<Item, 2>,
    updates: Vec<IndexedLeftUpdate<Item>>,
    threads: usize,
) {
    let [rows, columns] = target.shape();
    let count: usize = updates.iter().map(|p| p.indices.len()).sum();
    if !use_plan(count.saturating_mul(columns), threads) || target.stride()[0] != 1 || rows == 0 {
        for update in updates {
            commit_left_update(target, update);
        }
        return;
    }
    let plan = schedules.plan(key, updates.iter().map(|p| p.indices.as_slice()));
    commit_left(&plan, target, &updates);
}

fn commit_left<Item: RlstScalar + Send + Sync>(
    plan: &Plan,
    target: &mut DynArray<Item, 2>,
    updates: &[IndexedLeftUpdate<Item>],
) {
    let [rows, columns] = target.shape();
    if rows == 0 || columns == 0 {
        return;
    }
    let stride = target.stride()[1];
    let panels: Vec<_> = updates
        .iter()
        .map(|p| (p.values.data().unwrap(), p.values.stride()[1]))
        .collect();
    // Partition physical storage into disjoint contiguous chunks. A chunk may
    // straddle RHS columns; selected destinations are bounded per column.
    target
        .data_mut()
        .unwrap()
        .par_chunks_mut(2048)
        .enumerate()
        .for_each(|(chunk, output)| {
            let begin = chunk * 2048;
            let end = begin + output.len();
            for column in begin / stride..=((end - 1) / stride).min(columns - 1) {
                let base = column * stride;
                let lo = begin.saturating_sub(base);
                let hi = (end - base).min(rows);
                if lo >= hi {
                    continue;
                }
                for destination in plan.range(lo, hi) {
                    let out = &mut output[base + plan.destinations[destination] - begin];
                    for &(panel, local) in &plan.contributions
                        [plan.offsets[destination]..plan.offsets[destination + 1]]
                    {
                        *out += panels[panel].0[column * panels[panel].1 + local];
                    }
                }
            }
        });
}

pub(crate) fn right<Item: RlstScalar + Send + Sync>(
    schedules: &Schedules,
    key: Key,
    target: &mut DynArray<Item, 2>,
    updates: Vec<IndexedRightUpdate<Item>>,
    threads: usize,
) {
    let rows = target.shape()[0];
    let count: usize = updates.iter().map(|p| p.indices.len()).sum();
    if !use_plan(count.saturating_mul(rows), threads) || target.stride()[0] != 1 || rows == 0 {
        for update in updates {
            commit_right_update(target, update);
        }
        return;
    }
    let plan = schedules.plan(key, updates.iter().map(|p| p.indices.as_slice()));
    commit_right(&plan, target, &updates);
}

fn commit_right<Item: RlstScalar + Send + Sync>(
    plan: &Plan,
    target: &mut DynArray<Item, 2>,
    updates: &[IndexedRightUpdate<Item>],
) {
    let [rows, columns] = target.shape();
    if rows == 0 || columns == 0 {
        return;
    }
    let stride = target.stride()[1];
    let panels: Vec<_> = updates
        .iter()
        .map(|p| (p.values.data().unwrap(), p.values.stride()[1]))
        .collect();
    let chunk_columns = (2048 / stride.max(1)).max(1);
    target
        .data_mut()
        .unwrap()
        .par_chunks_mut(chunk_columns * stride)
        .enumerate()
        .for_each(|(chunk, output)| {
            let begin = chunk * chunk_columns;
            for destination in plan.range(begin, (begin + chunk_columns).min(columns)) {
                let local_column = plan.destinations[destination] - begin;
                let out = &mut output[local_column * stride..local_column * stride + rows];
                for &(panel, local) in
                    &plan.contributions[plan.offsets[destination]..plan.offsets[destination + 1]]
                {
                    let source =
                        &panels[panel].0[local * panels[panel].1..local * panels[panel].1 + rows];
                    for (dst, &src) in out.iter_mut().zip(source) {
                        *dst += src;
                    }
                }
            }
        });
}

#[cfg(test)]
mod tests {
    use super::*;
    use rlst::c64;

    #[test]
    fn planned_commits_match_serial_with_overlapping_complex_destinations() {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .unwrap();
        for rhs in [1, 6, 30] {
            let indices = [vec![2, 4100, 2, 8170], vec![8170, 17, 2]];
            let plan = Plan::new(indices.iter().map(Vec::as_slice));
            let mut left = DynArray::<c64, 2>::from_shape([8193, rhs]);
            let mut right = DynArray::<c64, 2>::from_shape([rhs, 8193]);
            left.data_mut().unwrap().fill(c64::new(1e-3, -2e-3));
            right.data_mut().unwrap().fill(c64::new(1e-3, -2e-3));
            let mut expected_left = DynArray::<c64, 2>::from_shape([8193, rhs]);
            let mut expected_right = DynArray::<c64, 2>::from_shape([rhs, 8193]);
            expected_left
                .data_mut()
                .unwrap()
                .copy_from_slice(left.data().unwrap());
            expected_right
                .data_mut()
                .unwrap()
                .copy_from_slice(right.data().unwrap());
            let mut lu = Vec::new();
            let mut ru = Vec::new();
            for (panel, ids) in indices.iter().enumerate() {
                let mut l = DynArray::<c64, 2>::from_shape([ids.len(), rhs]);
                let mut r = DynArray::<c64, 2>::from_shape([rhs, ids.len()]);
                for (local, &global) in ids.iter().enumerate() {
                    for col in 0..rhs {
                        let value = c64::new(
                            (panel + local + col) as f64 * 0.13,
                            (local + 2 * col) as f64 * -0.27,
                        );
                        l[[local, col]] = value;
                        r[[col, local]] = value;
                        expected_left[[global, col]] += value;
                        expected_right[[col, global]] += value;
                    }
                }
                lu.push(IndexedLeftUpdate {
                    indices: ids.clone(),
                    values: l,
                });
                ru.push(IndexedRightUpdate {
                    indices: ids.clone(),
                    values: r,
                });
            }
            pool.install(|| {
                commit_left(&plan, &mut left, &lu);
                commit_right(&plan, &mut right, &ru);
            });
            assert_eq!(left.data().unwrap(), expected_left.data().unwrap());
            assert_eq!(right.data().unwrap(), expected_right.data().unwrap());
        }
    }
}
