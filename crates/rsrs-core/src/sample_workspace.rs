//! Mutable sample workspaces used during multilevel RSRS factorization.
//!
//! A joint batch reads one immutable snapshot, computes compact deltas in
//! parallel, and scatters those deltas only after every cycle has finished
//! reading.  This preserves historical joint-batch semantics while allowing
//! the mutable matrices to live either in RAM or in a bounded block cache.

use crate::sampled_id::{SampleBlock, SampleError, SampleProvider, ZMode};
use rlst::{dense::array::DynArray, RlstScalar};
use std::collections::HashMap;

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

    fn release_resident(&mut self) -> Result<(), SampleError> {
        Ok(())
    }

    fn rebalance_memory(
        &mut self,
        _context: WorkspaceMemoryContext,
    ) -> Result<Option<WorkspaceMemoryState>, SampleError> {
        Ok(None)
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
    block: SampleBlock<Item>,
    operator_dimension: usize,
    /// Global operator columns retained by the compact resident matrices.
    /// RSRS continues to address columns globally; this map translates them
    /// to the compact local arrays after each level.
    active_columns: Vec<usize>,
    global_to_local: HashMap<usize, usize>,
}

impl<Item: RlstScalar> InMemorySampleWorkspace<Item> {
    pub fn new(block: SampleBlock<Item>) -> Result<Self, SampleError> {
        block.validate()?;
        let operator_dimension = block.dimension();
        let active_columns = (0..operator_dimension).collect::<Vec<_>>();
        let global_to_local = active_columns
            .iter()
            .enumerate()
            .map(|(local, &global)| (global, local))
            .collect();
        Ok(Self {
            block,
            operator_dimension,
            active_columns,
            global_to_local,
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

    fn family_mut(&mut self, family: SampleFamily) -> Result<&mut DynArray<Item, 2>, SampleError> {
        match family {
            SampleFamily::YTest => Ok(&mut self.block.y_test),
            SampleFamily::YSketch => Ok(&mut self.block.y_sketch),
            SampleFamily::ZTest => self.block.z_test.as_mut().ok_or_else(|| {
                SampleError::InvalidShape("Z test requested from a Y-only workspace".into())
            }),
            SampleFamily::ZSketch => self.block.z_sketch.as_mut().ok_or_else(|| {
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
        let mut compact = DynArray::<Item, 2>::from_shape([rows, active_local.len()]);
        for row in 0..rows {
            for (local, &old_local) in active_local.iter().enumerate() {
                compact[[row, local]] = source[[row, old_local]];
            }
        }
        compact
    }
}

impl<Item: RlstScalar> MutableSampleWorkspace<Item> for InMemorySampleWorkspace<Item> {
    fn rows(&self) -> usize {
        self.block.rows()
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
        let source = self.family(family)?;
        if start > source.shape()[0] || rows > source.shape()[0] - start {
            return Err(SampleError::InvalidShape(
                "sample workspace read is outside the resident matrix".into(),
            ));
        }
        let mut result = DynArray::<Item, 2>::from_shape([rows, global_columns.len()]);
        for row in 0..rows {
            for (local, &global) in global_columns.iter().enumerate() {
                result[[row, local]] = source[[start + row, self.local_column(global)?]];
            }
        }
        Ok(result)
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
        let target = self.family_mut(family)?;
        if start > target.shape()[0] || rows > target.shape()[0] - start {
            return Err(SampleError::InvalidShape(
                "sample workspace scatter is outside the resident matrix".into(),
            ));
        }
        for row in 0..rows {
            for (local, &target_local) in local_columns.iter().enumerate() {
                target[[start + row, target_local]] += values[[row, local]];
            }
        }
        Ok(())
    }

    fn finish_level(
        &mut self,
        _level: usize,
        active_global_columns: &[usize],
    ) -> Result<(), SampleError> {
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
        self.block.y_test = Self::compact_array(&self.block.y_test, &active_local);
        self.block.y_sketch = Self::compact_array(&self.block.y_sketch, &active_local);
        if let Some(array) = self.block.z_test.take() {
            self.block.z_test = Some(Self::compact_array(&array, &active_local));
        }
        if let Some(array) = self.block.z_sketch.take() {
            self.block.z_sketch = Some(Self::compact_array(&array, &active_local));
        }
        self.active_columns = self
            .active_columns
            .iter()
            .copied()
            .filter(|global| active_set.contains(global))
            .collect();
        self.global_to_local = self
            .active_columns
            .iter()
            .enumerate()
            .map(|(local, &global)| (global, local))
            .collect();
        Ok(())
    }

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
    global_to_local: HashMap<usize, usize>,
    block: SampleBlock<Item>,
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
            global_to_local,
            block,
        })
    }
}

impl<Item: RlstScalar> SampleProvider<Item> for SampleSnapshot<Item> {
    type Error = SampleError;
    fn available_rows(&self) -> usize {
        self.block.rows()
    }
    fn dimension(&self) -> usize {
        self.dimension
    }
    fn z_mode(&self) -> ZMode {
        ZMode::Transpose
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
        if first.saturating_add(rows) > self.block.rows() {
            return Err(SampleError::InsufficientRows {
                requested: first.saturating_add(rows),
                available: self.block.rows(),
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
            let mut result = DynArray::<Item, 2>::from_shape([rows, locals.len()]);
            for row in 0..rows {
                for (column, &local) in locals.iter().enumerate() {
                    result[[row, column]] = source[[first + row, local]];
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
}
