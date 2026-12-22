//! Mutable sample workspaces used during multilevel RSRS factorization.
//!
//! A joint batch reads one immutable snapshot, computes compact deltas in
//! parallel, and scatters those deltas only after every cycle has finished
//! reading.  This preserves historical joint-batch semantics while allowing
//! the mutable matrices to live either in RAM or in a bounded block cache.

use crate::sampled_id::{SampleBlock, SampleError, SampleProvider, ZMode};
use rlst::{dense::array::DynArray, RlstScalar};
use std::{collections::HashMap, sync::Arc};
use crate::configuration::RamWorkspacePolicy;
use std::time::Instant;

#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct WorkspaceMemoryStatistics {
    /// Physical RAM copying during column compaction, excluding replay.
    pub compaction_seconds: f64,
    /// Prefix activation bookkeeping, excluding mathematical replay.
    pub activation_seconds: f64,
    /// Replaying completed transformations onto newly activated raw rows.
    pub replay_seconds: f64,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct WorkspaceMemoryContext {
    pub process_resident_bytes: u64,
    pub retained_factor_bytes: u64,
    pub estimated_next_batch_bytes: u64,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct WorkspaceMemoryState {
    pub cache_budget_bytes: u64,
    pub total_memory_target_bytes: u64,
    pub safety_reserve_bytes: u64,
    pub estimated_next_batch_bytes: u64,
}

/// I/O performed by a mutable sample workspace. In-memory workspaces report
/// zeros; disk-backed workspaces use this to separate storage overhead from
/// numerical factorization time.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct WorkspaceIoStatistics {
    pub read_seconds: f64,
    pub write_seconds: f64,
    pub compaction_seconds: f64,
    pub read_blocks: usize,
    pub write_blocks: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SampleFamily {
    YTest,
    YSketch,
    ZTest,
    ZSketch,
}

/// Mutable storage contract required by production sampled factorization.
pub trait MutableSampleWorkspace<Item: RlstScalar> {
    fn rows(&self) -> usize;
    fn materialized_rows(&self) -> usize {
        self.rows()
    }
    fn available_rows(&self) -> usize {
        self.rows()
    }

    /// Materialize a level prefix. A lazy store replays only newly activated
    /// raw rows; eager stores already carry all transformed rows.
    fn activate_prefix<F>(&mut self, _requested: usize, _replay: F) -> Result<(), SampleError>
    where
        Self: Sized,
        F: FnOnce(&mut Self) -> Result<(), SampleError>,
    {
        Ok(())
    }
    fn dimension(&self) -> usize;
    fn has_z(&self) -> bool;

    /// Return stable backing-store block identifiers touched by these global
    /// columns. The default treats every global column as its own block, which
    /// still lets in-memory workspaces exploit exact column overlap. HDF5/LRU
    /// workspaces override this with their physical column-block mapping.
    fn storage_blocks_for_columns(
        &self,
        global_columns: &[usize],
    ) -> Result<Vec<usize>, SampleError> {
        let mut blocks = global_columns.to_vec();
        blocks.sort_unstable();
        blocks.dedup();
        Ok(blocks)
    }

    /// Borrow the complete resident family and its column map for a read-only
    /// update group. A disk-backed workspace serves bounded windows instead.
    fn resident_family(
        &self,
        _family: SampleFamily,
    ) -> Option<(&DynArray<Item, 2>, &HashMap<usize, usize>)> {
        None
    }

    /// Expose a disjointly writable, column-major RAM family after all batch readers finish.
    /// Stores which manage their own dirty blocks use their windowed write method.
    fn resident_family_mut(
        &mut self,
        _family: SampleFamily,
    ) -> Option<(&mut DynArray<Item, 2>, &HashMap<usize, usize>)> {
        None
    }

    fn read_family_columns(
        &mut self,
        family: SampleFamily,
        rows: usize,
        global_columns: &[usize],
    ) -> Result<DynArray<Item, 2>, SampleError>;

    fn add_family_columns(
        &mut self,
        family: SampleFamily,
        rows: usize,
        global_columns: &[usize],
        values: &DynArray<Item, 2>,
    ) -> Result<(), SampleError>;

    /// Existing external workspaces can continue to serve prefix-only reads and writes.
    fn supports_row_windows(&self) -> bool {
        false
    }

    fn read_family_window(
        &mut self,
        family: SampleFamily,
        start: usize,
        rows: usize,
        columns: &[usize],
    ) -> Result<DynArray<Item, 2>, SampleError> {
        if start != 0 {
            return Err(SampleError::InvalidShape(
                "workspace requires a row prefix".into(),
            ));
        }
        self.read_family_columns(family, rows, columns)
    }

    fn add_family_window(
        &mut self,
        family: SampleFamily,
        start: usize,
        rows: usize,
        columns: &[usize],
        values: &DynArray<Item, 2>,
    ) -> Result<(), SampleError> {
        if start != 0 {
            return Err(SampleError::InvalidShape(
                "workspace requires a row prefix".into(),
            ));
        }
        self.add_family_columns(family, rows, columns, values)
    }

    /// Commit a wave of deltas in the original per-column addition order.
    /// Storage implementations may group these by physical block.
    fn add_family_windows(
        &mut self,
        family: SampleFamily,
        start: usize,
        rows: usize,
        updates: &[(&[usize], &DynArray<Item, 2>)],
    ) -> Result<(), SampleError> {
        for &(columns, values) in updates {
            self.add_family_window(family, start, rows, columns, values)?;
        }
        Ok(())
    }

    /// Publish a self-contained compact checkpoint and release resident
    /// blocks. In-memory workspaces intentionally keep their original layout.
    fn finish_level(
        &mut self,
        _level: usize,
        _active_global_columns: &[usize],
    ) -> Result<(), SampleError> {
        Ok(())
    }

    /// Location of the last compacted workspace for restart with a different storage budget.
    fn checkpoint_path(&self) -> Option<&std::path::Path> {
        None
    }

    /// Generation of the last published working checkpoint, if this workspace persists one.
    fn checkpoint_generation(&self) -> Option<u64> {
        None
    }

    /// Release superseded checkpoints after the level's factor and metadata writes succeed.
    fn level_committed(&mut self) -> Result<(), SampleError> {
        Ok(())
    }

    /// Current resident mutable sample storage, for reporting only.
    fn resident_bytes(&self) -> u64;

    fn peak_resident_bytes(&self) -> u64 {
        self.resident_bytes()
    }

    fn io_statistics(&self) -> WorkspaceIoStatistics {
        WorkspaceIoStatistics::default()
    }

    fn memory_statistics(&self) -> WorkspaceMemoryStatistics {
        WorkspaceMemoryStatistics::default()
    }

    fn release_resident(&mut self) -> Result<(), SampleError> {
        Ok(())
    }

    fn rebalance_memory(
        &mut self,
        _context: WorkspaceMemoryContext,
    ) -> Result<Option<WorkspaceMemoryState>, SampleError> {
        Ok(None)
    }

    /// Read-only batch view. Resident workspaces may share a wider backing
    /// allocation while limiting the accessible sample prefix.
    fn batch_snapshot(
        &mut self,
        rows: usize,
        columns: &[usize],
    ) -> Result<SampleSnapshot<Item>, SampleError> {
        self.snapshot(rows, columns)
    }

    fn snapshot(
        &mut self,
        rows: usize,
        global_columns: &[usize],
    ) -> Result<SampleSnapshot<Item>, SampleError> {
        if rows > self.rows() {
            return Err(SampleError::InsufficientRows {
                requested: rows,
                available: self.rows(),
            });
        }
        let y_test = self.read_family_columns(SampleFamily::YTest, rows, global_columns)?;
        let y_sketch = self.read_family_columns(SampleFamily::YSketch, rows, global_columns)?;
        let (z_test, z_sketch) = if self.has_z() {
            (
                Some(self.read_family_columns(SampleFamily::ZTest, rows, global_columns)?),
                Some(self.read_family_columns(SampleFamily::ZSketch, rows, global_columns)?),
            )
        } else {
            (None, None)
        };
        SampleSnapshot::new(
            self.dimension(),
            global_columns.to_vec(),
            SampleBlock {
                y_test,
                y_sketch,
                z_test,
                z_sketch,
            },
        )
    }
}

pub struct InMemorySampleWorkspace<Item: RlstScalar> {
    policy: RamWorkspacePolicy,
    active_rows: usize,
    row_offset: usize,
    memory_statistics: WorkspaceMemoryStatistics,
    peak_resident_bytes: u64,
    block: Arc<SampleBlock<Item>>,
    operator_dimension: usize,
    /// Global operator columns retained by the compact resident matrices.
    /// RSRS continues to address columns globally; this map translates them
    /// to the compact local arrays after each level.
    active_columns: Vec<usize>,
    global_to_local: Arc<HashMap<usize, usize>>,
}

impl<Item: RlstScalar> InMemorySampleWorkspace<Item> {
    pub fn new(block: SampleBlock<Item>) -> Result<Self, SampleError> {
        Self::with_policy(block, RamWorkspacePolicy::Compact)
    }

    pub fn with_policy(block: SampleBlock<Item>, policy: RamWorkspacePolicy) -> Result<Self, SampleError> {
        block.validate()?;
        let active_rows = if policy == RamWorkspacePolicy::Legacy { 0 } else { block.rows() };
        let bytes = |matrix: &DynArray<Item, 2>| (matrix.shape()[0] * matrix.shape()[1] * std::mem::size_of::<Item>()) as u64;
        let peak_resident_bytes = bytes(&block.y_test) + bytes(&block.y_sketch)
            + block.z_test.as_ref().map_or(0, bytes) + block.z_sketch.as_ref().map_or(0, bytes);
        let operator_dimension = block.dimension();
        let active_columns = (0..operator_dimension).collect::<Vec<_>>();
        let global_to_local = active_columns
            .iter()
            .enumerate()
            .map(|(local, &global)| (global, local))
            .collect();
        Ok(Self {
            policy, active_rows, row_offset: 0,
            memory_statistics: WorkspaceMemoryStatistics::default(),
            peak_resident_bytes,
            block: Arc::new(block),
            operator_dimension,
            active_columns,
            global_to_local: Arc::new(global_to_local),
        })
    }

    pub fn block(&self) -> &SampleBlock<Item> {
        &self.block
    }

    fn family(&self, family: SampleFamily) -> Result<&DynArray<Item, 2>, SampleError> {
        match family {
            SampleFamily::YTest => Ok(&self.block.y_test),
            SampleFamily::YSketch => Ok(&self.block.y_sketch),
            SampleFamily::ZTest => self.block.z_test.as_ref().ok_or_else(|| {
                SampleError::InvalidShape("Z test requested from a Y-only workspace".into())
            }),
            SampleFamily::ZSketch => self.block.z_sketch.as_ref().ok_or_else(|| {
                SampleError::InvalidShape("Z sketch requested from a Y-only workspace".into())
            }),
        }
    }

    fn local_column(&self, global: usize) -> Result<usize, SampleError> {
        self.global_to_local.get(&global).copied().ok_or_else(|| {
            SampleError::InvalidShape(format!(
                "global sample column {global} is not active in the in-memory workspace"
            ))
        })
    }

    fn compact_array(source: &DynArray<Item, 2>, active_local: &[usize]) -> DynArray<Item, 2> {
        let rows = source.shape()[0];
        let source = source.data().expect("owned workspace is contiguous");
        let mut data = Vec::with_capacity(rows * active_local.len());
        for &column in active_local {
            data.extend_from_slice(&source[column * rows..(column + 1) * rows]);
        }
        DynArray::from_shape_and_vec([rows, active_local.len()], data)
    }
}

impl<Item: RlstScalar> MutableSampleWorkspace<Item> for InMemorySampleWorkspace<Item> {
    fn rows(&self) -> usize {
        self.active_rows
    }

    fn available_rows(&self) -> usize { self.block.rows() }

    fn activate_prefix<F>(&mut self, requested: usize, replay: F) -> Result<(), SampleError>
    where F: FnOnce(&mut Self) -> Result<(), SampleError> {
        if requested > self.available_rows() {
            return Err(SampleError::InsufficientRows { requested, available: self.available_rows() });
        }
        if self.policy != RamWorkspacePolicy::Legacy || requested <= self.active_rows {
            return Ok(());
        }
        let started = Instant::now();
        let previous = self.active_rows;
        if previous == 0 {
            self.active_rows = requested;
            self.memory_statistics.activation_seconds += started.elapsed().as_secs_f64();
            return Ok(());
        }
        // Expose the raw suffix as a row window in the original allocation.
        // Prefix and suffix never alias; already-transformed rows stay untouched.
        self.row_offset = previous;
        self.active_rows = requested - previous;
        let replay_started = Instant::now();
        let result = replay(self);
        let replay_seconds = replay_started.elapsed().as_secs_f64();
        self.row_offset = 0;
        self.active_rows = if result.is_ok() { requested } else { previous };
        self.memory_statistics.replay_seconds += replay_seconds;
        self.memory_statistics.activation_seconds += (started.elapsed().as_secs_f64() - replay_seconds).max(0.0);
        // As with failed numerical factorisation, a failed replay invalidates
        // the mutable suffix; callers must restart from the immutable cache.
        result
    }
    fn dimension(&self) -> usize {
        self.operator_dimension
    }
    fn has_z(&self) -> bool {
        self.block.has_z()
    }

    fn supports_row_windows(&self) -> bool {
        true
    }

    fn resident_family(
        &self,
        family: SampleFamily,
    ) -> Option<(&DynArray<Item, 2>, &HashMap<usize, usize>)> {
        if self.row_offset != 0 { return None; }
        Some((self.family(family).ok()?, &self.global_to_local))
    }

    fn resident_family_mut(
        &mut self,
        family: SampleFamily,
    ) -> Option<(&mut DynArray<Item, 2>, &HashMap<usize, usize>)> {
        if self.row_offset != 0 { return None; }
        let block = Arc::make_mut(&mut self.block);
        let array = match family {
            SampleFamily::YTest => &mut block.y_test,
            SampleFamily::YSketch => &mut block.y_sketch,
            SampleFamily::ZTest => block.z_test.as_mut()?,
            SampleFamily::ZSketch => block.z_sketch.as_mut()?,
        };
        Some((array, &self.global_to_local))
    }

    fn batch_snapshot(
        &mut self,
        rows: usize,
        columns: &[usize],
    ) -> Result<SampleSnapshot<Item>, SampleError> {
        if self.row_offset != 0 { return self.snapshot(rows, columns); }
        if rows > self.rows() {
            return Err(SampleError::InsufficientRows {
                requested: rows,
                available: self.rows(),
            });
        }
        for &column in columns {
            self.local_column(column)?;
        }
        Ok(SampleSnapshot {
            dimension: self.dimension(),
            rows,
            global_to_local: Arc::clone(&self.global_to_local),
            block: Arc::clone(&self.block),
        })
    }

    fn read_family_columns(
        &mut self,
        family: SampleFamily,
        rows: usize,
        global_columns: &[usize],
    ) -> Result<DynArray<Item, 2>, SampleError> {
        self.read_family_window(family, 0, rows, global_columns)
    }

    fn read_family_window(
        &mut self,
        family: SampleFamily,
        start: usize,
        rows: usize,
        global_columns: &[usize],
    ) -> Result<DynArray<Item, 2>, SampleError> {
        if start > self.rows() || rows > self.rows() - start {
            return Err(SampleError::InvalidShape("read exceeds active RAM row window".into()));
        }
        let source = self.family(family)?;
        if start > source.shape()[0] || rows > source.shape()[0] - start {
            return Err(SampleError::InvalidShape(
                "sample workspace read is outside the resident matrix".into(),
            ));
        }
        let leading_dimension = source.stride()[1];
        let source = source.data().expect("owned workspace is contiguous");
        let mut data = Vec::with_capacity(rows * global_columns.len());
        for &global in global_columns {
            let offset = self.local_column(global)? * leading_dimension + self.row_offset + start;
            data.extend_from_slice(&source[offset..offset + rows]);
        }
        Ok(DynArray::from_shape_and_vec(
            [rows, global_columns.len()],
            data,
        ))
    }

    fn add_family_columns(
        &mut self,
        family: SampleFamily,
        rows: usize,
        global_columns: &[usize],
        values: &DynArray<Item, 2>,
    ) -> Result<(), SampleError> {
        self.add_family_window(family, 0, rows, global_columns, values)
    }

    fn add_family_window(
        &mut self,
        family: SampleFamily,
        start: usize,
        rows: usize,
        global_columns: &[usize],
        values: &DynArray<Item, 2>,
    ) -> Result<(), SampleError> {
        if values.shape() != [rows, global_columns.len()] {
            return Err(SampleError::InvalidShape(format!(
                "sample delta shape {:?} does not match [{rows}, {}]",
                values.shape(),
                global_columns.len()
            )));
        }
        let local_columns = global_columns
            .iter()
            .map(|&global| self.local_column(global))
            .collect::<Result<Vec<_>, _>>()?;
        if start > self.rows() || rows > self.rows() - start {
            return Err(SampleError::InvalidShape("update exceeds active RAM row window".into()));
        }
        let row_offset = self.row_offset;
        let block = Arc::make_mut(&mut self.block);
        let target = match family {
            SampleFamily::YTest => &mut block.y_test,
            SampleFamily::YSketch => &mut block.y_sketch,
            SampleFamily::ZTest => block.z_test.as_mut().ok_or_else(|| SampleError::InvalidShape("Z test missing".into()))?,
            SampleFamily::ZSketch => block.z_sketch.as_mut().ok_or_else(|| SampleError::InvalidShape("Z sketch missing".into()))?,
        };
        if start > target.shape()[0] || rows > target.shape()[0] - start {
            return Err(SampleError::InvalidShape(
                "sample workspace scatter is outside the resident matrix".into(),
            ));
        }
        for (local, &target_local) in local_columns.iter().enumerate() {
            for row in 0..rows {
                target[[row_offset + start + row, target_local]] += values[[row, local]];
            }
        }
        Ok(())
    }

    fn finish_level(
        &mut self,
        _level: usize,
        active_global_columns: &[usize],
    ) -> Result<(), SampleError> {
        if self.policy != RamWorkspacePolicy::Compact { return Ok(()); }
        let started = Instant::now();
        let active_set = active_global_columns
            .iter()
            .copied()
            .collect::<std::collections::HashSet<_>>();
        let active_local = self
            .active_columns
            .iter()
            .enumerate()
            .filter_map(|(local, &global)| active_set.contains(&global).then_some(local))
            .collect::<Vec<_>>();
        if active_local.len() != active_set.len() {
            return Err(SampleError::InvalidShape(
                "in-memory compaction requested an unknown or duplicate active column".into(),
            ));
        }
        if active_local.len() == self.active_columns.len() {
            return Ok(());
        }
        let block = Arc::make_mut(&mut self.block);
        block.y_test = Self::compact_array(&block.y_test, &active_local);
        block.y_sketch = Self::compact_array(&block.y_sketch, &active_local);
        if let Some(array) = block.z_test.take() {
            block.z_test = Some(Self::compact_array(&array, &active_local));
        }
        if let Some(array) = block.z_sketch.take() {
            block.z_sketch = Some(Self::compact_array(&array, &active_local));
        }
        self.active_columns = self
            .active_columns
            .iter()
            .copied()
            .filter(|global| active_set.contains(global))
            .collect();
        self.global_to_local = Arc::new(
            self.active_columns
                .iter()
                .enumerate()
                .map(|(local, &global)| (global, local))
                .collect(),
        );
        self.memory_statistics.compaction_seconds += started.elapsed().as_secs_f64();
        Ok(())
    }

    fn memory_statistics(&self) -> WorkspaceMemoryStatistics { self.memory_statistics }

    fn peak_resident_bytes(&self) -> u64 { self.peak_resident_bytes }

    fn resident_bytes(&self) -> u64 {
        let bytes = |matrix: &DynArray<Item, 2>| {
            (matrix.shape()[0] * matrix.shape()[1] * std::mem::size_of::<Item>()) as u64
        };
        bytes(&self.block.y_test)
            + bytes(&self.block.y_sketch)
            + self.block.z_test.as_ref().map_or(0, bytes)
            + self.block.z_sketch.as_ref().map_or(0, bytes)
    }
}

/// Immutable compact batch view. Global factor indices are translated to the
/// snapshot's local columns when the ID/near routines request data.
pub struct SampleSnapshot<Item: RlstScalar> {
    dimension: usize,
    rows: usize,
    global_to_local: Arc<HashMap<usize, usize>>,
    block: Arc<SampleBlock<Item>>,
}

impl<Item: RlstScalar> SampleSnapshot<Item> {
    pub fn new(
        dimension: usize,
        global_columns: Vec<usize>,
        block: SampleBlock<Item>,
    ) -> Result<Self, SampleError> {
        block.validate()?;
        if block.dimension() != global_columns.len() {
            return Err(SampleError::InvalidShape(
                "snapshot column metadata does not match its matrices".into(),
            ));
        }
        let mut global_to_local = HashMap::with_capacity(global_columns.len());
        for (local, global) in global_columns.into_iter().enumerate() {
            if global >= dimension || global_to_local.insert(global, local).is_some() {
                return Err(SampleError::InvalidShape(
                    "snapshot global columns are invalid or duplicated".into(),
                ));
            }
        }
        Ok(Self {
            dimension,
            rows: block.rows(),
            global_to_local: Arc::new(global_to_local),
            block: Arc::new(block),
        })
    }
}

impl<Item: RlstScalar> SampleProvider<Item> for SampleSnapshot<Item> {
    type Error = SampleError;
    fn available_rows(&self) -> usize {
        self.rows
    }
    fn dimension(&self) -> usize {
        self.dimension
    }
    fn z_mode(&self) -> ZMode {
        ZMode::Transpose
    }
    fn compact_resident_block(&self) -> Option<(&SampleBlock<Item>, &HashMap<usize, usize>)> {
        Some((&self.block, &self.global_to_local))
    }
    fn read_block(&self, _first: usize, _rows: usize) -> Result<SampleBlock<Item>, Self::Error> {
        Err(SampleError::Provider(
            "a compact snapshot only supports indexed column reads".into(),
        ))
    }
    fn read_columns(
        &self,
        first: usize,
        rows: usize,
        global_columns: &[usize],
    ) -> Result<SampleBlock<Item>, Self::Error> {
        if first.saturating_add(rows) > self.rows {
            return Err(SampleError::InsufficientRows {
                requested: first.saturating_add(rows),
                available: self.rows,
            });
        }
        let locals = global_columns
            .iter()
            .map(|column| {
                self.global_to_local.get(column).copied().ok_or_else(|| {
                    SampleError::Provider(format!(
                        "global column {column} is absent from the batch snapshot"
                    ))
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        let copy = |source: &DynArray<Item, 2>| {
            let stride = source.stride()[1];
            let input = source.data().expect("snapshot is contiguous");
            let mut data = Vec::with_capacity(rows * locals.len());
            for &local in &locals {
                let start = local * stride + first;
                data.extend_from_slice(&input[start..start + rows]);
            }
            DynArray::from_shape_and_vec([rows, locals.len()], data)
        };
        Ok(SampleBlock {
            y_test: copy(&self.block.y_test),
            y_sketch: copy(&self.block.y_sketch),
            z_test: self.block.z_test.as_ref().map(copy),
            z_sketch: self.block.z_sketch.as_ref().map(copy),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn legacy_prefix_growth_preserves_complex_prefix_and_original_column_stride() {
        use rlst::c64;
        let matrix = || DynArray::from_shape_and_vec([6, 4],
            (0..24).map(|i| c64::new(i as f64, -(i as f64))).collect());
        let raw = SampleBlock { y_test: matrix(), y_sketch: matrix(),
                               z_test: Some(matrix()), z_sketch: Some(matrix()) };
        let mut ram = InMemorySampleWorkspace::with_policy(raw.clone(), RamWorkspacePolicy::Legacy).unwrap();
        let bytes = ram.resident_bytes();
        assert_eq!(ram.rows(), 0);
        assert_eq!(ram.available_rows(), 6);
        ram.activate_prefix(2, |_| panic!("initial prefix has no previous factors")).unwrap();
        let delta = DynArray::from_shape_and_vec([2, 1], vec![c64::new(7., 3.); 2]);
        for family in [SampleFamily::YTest, SampleFamily::YSketch, SampleFamily::ZTest, SampleFamily::ZSketch] {
            ram.add_family_columns(family, 2, &[1], &delta).unwrap();
        }
        ram.finish_level(4, &[0, 3]).unwrap();
        assert_eq!(ram.resident_bytes(), bytes);
        ram.activate_prefix(4, |suffix| {
            assert_eq!(suffix.rows(), 2);
            assert!(suffix.resident_family(SampleFamily::YTest).is_none());
            let before = suffix.read_family_columns(SampleFamily::YTest, 2, &[1])?;
            assert_eq!(before[[0, 0]], raw.y_test[[2, 1]]);
            let snapshot = suffix.batch_snapshot(2, &[1, 3])?;
            assert_eq!(snapshot.read_columns(0, 2, &[1])?.y_test[[1, 0]], raw.y_test[[3, 1]]);
            for family in [SampleFamily::YTest, SampleFamily::YSketch, SampleFamily::ZTest, SampleFamily::ZSketch] {
                suffix.add_family_columns(family, 2, &[1], &delta)?;
            }
            suffix.finish_level(4, &[0, 3])?;
            Ok(())
        }).unwrap();
        assert_eq!(ram.rows(), 4);
        assert_eq!(ram.block().y_test.stride(), [1, 6]);
        for family in [SampleFamily::YTest, SampleFamily::YSketch, SampleFamily::ZTest, SampleFamily::ZSketch] {
            let values = ram.read_family_columns(family, 4, &[1]).unwrap();
            for row in 0..4 { assert_eq!(values[[row, 0]], raw.y_test[[row, 1]] + c64::new(7., 3.)); }
        }
        assert_eq!(ram.block().y_test[[4, 1]], raw.y_test[[4, 1]]);
        assert_eq!(ram.block().y_test[[5, 1]], raw.y_test[[5, 1]]);
        assert!(ram.read_family_columns(SampleFamily::YTest, 5, &[1]).is_err());
        ram.activate_prefix(3, |_| panic!("prefix must not shrink or replay")).unwrap();
        assert_eq!(ram.rows(), 4);
        assert_eq!(ram.memory_statistics().compaction_seconds, 0.0);
        assert!(ram.activate_prefix(7, |_| Ok(())).is_err());
    }

    #[test]
    fn real_full_width_policy_preserves_allocations_while_compact_discards_columns() {
        let matrix = || DynArray::from_shape_and_vec([3, 4], (0..12).map(|i| i as f64).collect());
        let block = SampleBlock { y_test: matrix(), y_sketch: matrix(), z_test: None, z_sketch: None };
        let mut compact = InMemorySampleWorkspace::new(block.clone()).unwrap();
        let mut full = InMemorySampleWorkspace::with_policy(block, RamWorkspacePolicy::FullWidth).unwrap();
        let initial = full.resident_bytes();
        compact.finish_level(3, &[1, 3]).unwrap();
        full.finish_level(3, &[1, 3]).unwrap();
        assert_eq!(compact.resident_bytes(), initial / 2);
        assert_eq!(full.resident_bytes(), initial);
        assert_eq!(compact.peak_resident_bytes(), initial);
        let expected = full.read_family_columns(SampleFamily::YTest, 3, &[1, 3]).unwrap();
        let actual = compact.read_family_columns(SampleFamily::YTest, 3, &[1, 3]).unwrap();
        assert_eq!(expected.data(), actual.data());
        assert!(compact.read_family_columns(SampleFamily::YTest, 3, &[0]).is_err());
        assert!(full.read_family_columns(SampleFamily::YTest, 3, &[0]).is_ok());
    }

    #[test]
    fn shared_batch_snapshot_preserves_complex_values_across_updates_and_compaction() {
        use rlst::base_types::c64;
        let matrix = || {
            DynArray::from_shape_and_vec(
                [5, 4],
                (0..20).map(|i| c64::new(i as f64, -(i as f64))).collect(),
            )
        };
        let mut ram = InMemorySampleWorkspace::new(SampleBlock {
            y_test: matrix(),
            y_sketch: matrix(),
            z_test: None,
            z_sketch: None,
        })
        .unwrap();
        let snapshot = ram.batch_snapshot(3, &[3, 1]).unwrap();
        let delta = DynArray::from_shape_and_vec([2, 1], vec![c64::new(1., 2.); 2]);
        ram.add_family_window(SampleFamily::YTest, 1, 2, &[3], &delta)
            .unwrap();
        ram.finish_level(4, &[1, 3]).unwrap();
        let before = snapshot.read_columns(1, 2, &[3, 1]).unwrap().y_test;
        let after = ram
            .read_family_window(SampleFamily::YTest, 1, 2, &[3, 1])
            .unwrap();
        assert_eq!(before.stride(), [1, 2]);
        assert_eq!(after.stride(), [1, 2]);
        assert_eq!(before[[0, 0]], c64::new(16., -16.));
        assert_eq!(after[[0, 0]], c64::new(17., -14.));
        assert_eq!(before[[1, 1]], after[[1, 1]]);
        assert!(snapshot.read_columns(2, 2, &[3]).is_err());
    }
}
