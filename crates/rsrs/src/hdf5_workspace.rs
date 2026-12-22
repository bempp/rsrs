//! Production HDF5/LRU mutable sample workspace.

use num_complex::Complex64;
use rlst::{dense::array::DynArray, RlstScalar};
use rsrs_core::{
    configuration::AdaptiveWorkspaceConfiguration,
    sample_workspace::{MutableSampleWorkspace, SampleFamily, WorkspaceIoStatistics},
    sampled_id::SampleError,
};
use rsrs_samples::{
    hdf5_working_cache::Hdf5WorkingStore,
    working_cache::{
        ActiveColumnMap, BlockKey, LruSketchCache, ResidentSketchBlock, SketchBlock,
        SketchBlockStore, WorkingCacheError, WorkingFamily,
    },
    ScalarKind,
};
use std::{collections::BTreeMap, path::Path};

fn sample_error(error: WorkingCacheError) -> SampleError {
    SampleError::Provider(error.to_string())
}

fn working_family(family: SampleFamily) -> WorkingFamily {
    match family {
        SampleFamily::YTest => WorkingFamily::YTest,
        SampleFamily::YSketch => WorkingFamily::YSketch,
        SampleFamily::ZTest => WorkingFamily::ZTest,
        SampleFamily::ZSketch => WorkingFamily::ZSketch,
    }
}

type GroupedColumns = BTreeMap<usize, Vec<(usize, usize, usize)>>;

struct ResidentPanel<Item: RlstScalar> {
    global_columns: Vec<usize>,
    values: DynArray<Item, 2>,
}

// This conversion happens once on admission and once on dirty writeback.
// On cache hits each sample window is contiguous within a requested column.
impl<Item: RlstScalar> ResidentSketchBlock<Item> for ResidentPanel<Item> {
    fn from_storage(block: SketchBlock<Item>) -> Self {
        let rows = block.rows;
        let columns = block.global_columns.len();
        let mut values = DynArray::from_shape([rows, columns]);
        let output = values.data_mut().expect("owned panel is contiguous");
        for first in (0..rows).step_by(32) {
            for col_start in (0..columns).step_by(32) {
                for column in col_start..(col_start + 32).min(columns) {
                    for row in first..(first + 32).min(rows) {
                        output[column * rows + row] = block.values[row * columns + column];
                    }
                }
            }
        }
        Self {
            global_columns: block.global_columns,
            values,
        }
    }

    fn bytes(&self) -> usize {
        self.values.number_of_elements() * std::mem::size_of::<Item>()
            + self.global_columns.len() * std::mem::size_of::<usize>()
    }

    fn write_to<S: SketchBlockStore<Item>>(
        &self,
        store: &mut S,
        key: BlockKey,
    ) -> Result<(), WorkingCacheError> {
        let [rows, columns] = self.values.shape();
        let mut values = vec![Item::zero(); rows * columns];
        let input = self.values.data().expect("owned panel is contiguous");
        for first in (0..rows).step_by(32) {
            for col_start in (0..columns).step_by(32) {
                for column in col_start..(col_start + 32).min(columns) {
                    for row in first..(first + 32).min(rows) {
                        values[row * columns + column] = input[column * rows + row];
                    }
                }
            }
        }
        store.store_block(
            key,
            &SketchBlock {
                rows,
                global_columns: self.global_columns.clone(),
                values,
            },
        )
    }
}

pub struct Hdf5SampleWorkspace<Item: RlstScalar>
where
    Hdf5WorkingStore: SketchBlockStore<Item>,
{
    cache: LruSketchCache<Item, Hdf5WorkingStore, ResidentPanel<Item>>,
    active: ActiveColumnMap,
    rows: usize,
    available_rows: usize,
    initial_raw_prefix: bool,
    extension_directory: Option<tempfile::TempDir>,
    dimension: usize,
    block_columns: usize,
    has_z: bool,
    adaptive: Option<AdaptiveWorkspaceConfiguration>,
    checkpoint_retention: Option<usize>,
}

impl<Item> Hdf5SampleWorkspace<Item>
where
    Item: RlstScalar,
    Hdf5WorkingStore: SketchBlockStore<Item>,
{
    fn from_store(store: Hdf5WorkingStore, budget_bytes: usize) -> Result<Self, WorkingCacheError> {
        let rows = store.rows();
        let dimension = store.operator_dimension();
        let block_columns = store.block_columns();
        let has_z = store.has_z();
        let active = ActiveColumnMap::new(store.active_columns().to_vec())?;
        let initial_raw_prefix = store.current_path() == store.raw_path();
        Ok(Self {
            cache: LruSketchCache::with_resident_layout(store, budget_bytes),
            active,
            rows,
            available_rows: rows,
            initial_raw_prefix,
            extension_directory: None,
            dimension,
            block_columns,
            has_z,
            adaptive: None,
            checkpoint_retention: None,
        })
    }

    pub fn current_checkpoint(&self) -> &Path {
        self.cache.store().current_path()
    }

    pub fn raw_cache(&self) -> &Path {
        self.cache.store().raw_path()
    }

    pub fn resident_blocks(&self) -> usize {
        self.cache.resident_blocks()
    }

    pub fn configure_adaptive_memory(&mut self, configuration: AdaptiveWorkspaceConfiguration) {
        self.adaptive = Some(configuration);
    }

    /// Retain at most this many compact checkpoints. `None` keeps all
    /// checkpoints; `Some(1)` is the disk-minimising resumable mode.
    pub fn set_checkpoint_retention(&mut self, retention: Option<usize>) {
        self.checkpoint_retention = retention.filter(|&count| count > 0);
    }

    fn grouped_columns(&self, global_columns: &[usize]) -> Result<GroupedColumns, SampleError> {
        let mut grouped = BTreeMap::<usize, Vec<(usize, usize, usize)>>::new();
        for (output, &global) in global_columns.iter().enumerate() {
            let local = self.active.local(global).ok_or_else(|| {
                SampleError::Provider(format!("global sample column {global} is not active"))
            })?;
            grouped
                .entry(local / self.block_columns)
                .or_default()
                .push((output, global, local % self.block_columns));
        }
        Ok(grouped)
    }
}

impl Hdf5SampleWorkspace<f64> {
    pub fn create_real(
        raw_path: impl AsRef<Path>,
        workspace: impl AsRef<Path>,
        rows: usize,
        block_columns: usize,
        budget_bytes: usize,
    ) -> Result<Self, WorkingCacheError> {
        let store = Hdf5WorkingStore::create(raw_path, workspace, rows, block_columns)?;
        if store.scalar_kind() != ScalarKind::Real64 {
            return Err(WorkingCacheError::InvalidBlock(
                "real workspace requested for a complex cache".into(),
            ));
        }
        Self::from_store(store, budget_bytes)
    }

    pub fn open_real_checkpoint(
        raw_path: impl AsRef<Path>,
        workspace: impl AsRef<Path>,
        current_path: impl AsRef<Path>,
        rows: usize,
        block_columns: usize,
        budget_bytes: usize,
    ) -> Result<Self, WorkingCacheError> {
        let store = Hdf5WorkingStore::open_checkpoint(
            raw_path,
            workspace,
            current_path,
            rows,
            block_columns,
        )?;
        if store.scalar_kind() != ScalarKind::Real64 {
            return Err(WorkingCacheError::InvalidBlock(
                "real workspace requested for a complex checkpoint".into(),
            ));
        }
        let mut result = Self::from_store(store, budget_bytes)?;
        result.available_rows = rows;
        Ok(result)
    }
}

impl Hdf5SampleWorkspace<Complex64> {
    pub fn create_complex(
        raw_path: impl AsRef<Path>,
        workspace: impl AsRef<Path>,
        rows: usize,
        block_columns: usize,
        budget_bytes: usize,
    ) -> Result<Self, WorkingCacheError> {
        let store = Hdf5WorkingStore::create(raw_path, workspace, rows, block_columns)?;
        if store.scalar_kind() != ScalarKind::Complex64 {
            return Err(WorkingCacheError::InvalidBlock(
                "complex workspace requested for a real cache".into(),
            ));
        }
        Self::from_store(store, budget_bytes)
    }

    pub fn open_complex_checkpoint(
        raw_path: impl AsRef<Path>,
        workspace: impl AsRef<Path>,
        current_path: impl AsRef<Path>,
        rows: usize,
        block_columns: usize,
        budget_bytes: usize,
    ) -> Result<Self, WorkingCacheError> {
        let store = Hdf5WorkingStore::open_checkpoint(
            raw_path,
            workspace,
            current_path,
            rows,
            block_columns,
        )?;
        if store.scalar_kind() != ScalarKind::Complex64 {
            return Err(WorkingCacheError::InvalidBlock(
                "complex workspace requested for a real checkpoint".into(),
            ));
        }
        let mut result = Self::from_store(store, budget_bytes)?;
        result.available_rows = rows;
        Ok(result)
    }
}

impl<Item> MutableSampleWorkspace<Item> for Hdf5SampleWorkspace<Item>
where
    Item: RlstScalar,
    Hdf5WorkingStore: SketchBlockStore<Item>,
{
    fn rows(&self) -> usize {
        self.rows
    }

    fn materialized_rows(&self) -> usize {
        if self.initial_raw_prefix {
            0
        } else {
            self.rows
        }
    }

    fn available_rows(&self) -> usize {
        self.available_rows
    }

    fn activate_prefix<F>(&mut self, requested: usize, replay: F) -> Result<(), SampleError>
    where
        F: FnOnce(&mut Self) -> Result<(), SampleError>,
    {
        if requested > self.available_rows {
            return Err(SampleError::InsufficientRows {
                requested,
                available: self.available_rows,
            });
        }
        if self.initial_raw_prefix {
            self.cache
                .store_mut()
                .select_raw_rows(0, requested)
                .map_err(sample_error)?;
            self.rows = requested;
            self.initial_raw_prefix = false;
        } else if requested > self.rows {
            self.cache.release_resident().map_err(sample_error)?;
            let base = self.cache.store();
            let directory = tempfile::Builder::new()
                .prefix("row-replay-")
                .tempdir_in(base.workspace_directory())
                .map_err(|error| SampleError::Provider(error.to_string()))?;
            let mut store = Hdf5WorkingStore::create(
                base.raw_path(),
                directory.path(),
                requested,
                self.block_columns,
            )
            .map_err(sample_error)?;
            store
                .select_raw_rows(self.rows, requested - self.rows)
                .map_err(sample_error)?;
            let mut suffix =
                Self::from_store(store, self.cache.budget_bytes()).map_err(sample_error)?;
            suffix.set_checkpoint_retention(Some(1));
            replay(&mut suffix)?;
            self.cache
                .store_mut()
                .attach_compact_suffix(suffix.cache.store())
                .map_err(sample_error)?;
            self.rows = requested;
            self.extension_directory = Some(directory);
        }
        Ok(())
    }

    fn io_statistics(&self) -> WorkspaceIoStatistics {
        let (read_seconds, write_seconds, compaction_seconds, read_blocks, write_blocks) =
            self.cache.io_statistics();
        WorkspaceIoStatistics {
            read_seconds,
            write_seconds,
            compaction_seconds,
            read_blocks,
            write_blocks,
        }
    }
    fn dimension(&self) -> usize {
        self.dimension
    }
    fn has_z(&self) -> bool {
        self.has_z
    }

    fn storage_blocks_for_columns(
        &self,
        global_columns: &[usize],
    ) -> Result<Vec<usize>, SampleError> {
        let mut blocks = global_columns
            .iter()
            .map(|&global| {
                self.active
                    .local(global)
                    .map(|local| local / self.block_columns)
                    .ok_or_else(|| {
                        SampleError::Provider(format!(
                            "global sample column {global} is not active"
                        ))
                    })
            })
            .collect::<Result<Vec<_>, _>>()?;
        blocks.sort_unstable();
        blocks.dedup();
        Ok(blocks)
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
        self.initial_raw_prefix = false;
        if start > self.rows || rows > self.rows - start {
            return Err(SampleError::InsufficientRows {
                requested: start.saturating_add(rows),
                available: self.rows,
            });
        }
        let grouped = self.grouped_columns(global_columns)?;
        let mut result = DynArray::<Item, 2>::from_shape([rows, global_columns.len()]);
        for (block_id, requested) in grouped {
            let key = BlockKey {
                family: working_family(family),
                block: block_id,
            };
            self.cache
                .with_block(key, |block| {
                    let stride = block.values.stride()[1];
                    let data = block.values.data().expect("resident panel is contiguous");
                    let out = result.data_mut().expect("gather output is contiguous");
                    for &(output, global, local) in &requested {
                        if block.global_columns.get(local) != Some(&global) {
                            return Err(SampleError::Provider(format!(
                                "invalid local position for column {global} in block {block_id}"
                            )));
                        }
                        let offset = local * stride + start;
                        out[output * rows..(output + 1) * rows]
                            .copy_from_slice(&data[offset..offset + rows]);
                    }
                    Ok::<_, SampleError>(())
                })
                .map_err(sample_error)??;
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
        self.add_family_windows(family, start, rows, &[(global_columns, values)])
    }

    fn add_family_windows(
        &mut self,
        family: SampleFamily,
        start: usize,
        rows: usize,
        updates: &[(&[usize], &DynArray<Item, 2>)],
    ) -> Result<(), SampleError> {
        self.initial_raw_prefix = false;
        if start > self.rows || rows > self.rows - start {
            return Err(SampleError::InvalidShape("LRU scatter exceeds row window".into()));
        }
        // A physical cache block is acquired once per wave. Push additions
        // in plan order, including duplicate destination columns.
        let mut grouped = BTreeMap::<usize, Vec<(usize, usize, &[Item])>>::new();
        for &(columns, values) in updates {
            if values.shape() != [rows, columns.len()] {
                return Err(SampleError::InvalidShape(format!(
                    "LRU scatter shape {:?} does not match [{rows}, {}]",
                    values.shape(), columns.len()
                )));
            }
            let input = values.data().expect("delta is contiguous");
            let stride = values.stride()[1];
            for (col, &global) in columns.iter().enumerate() {
                let local = self.active.local(global).ok_or_else(|| {
                    SampleError::Provider(format!("global sample column {global} is not active"))
                })?;
                grouped.entry(local / self.block_columns).or_default().push((
                    global, local % self.block_columns,
                    &input[col * stride..col * stride + rows],
                ));
            }
        }
        for (block_id, requested) in grouped {
            let key = BlockKey { family: working_family(family), block: block_id };
            self.cache.with_block_mut(key, |block| {
                let stride = block.values.stride()[1];
                let data = block.values.data_mut().expect("resident panel is contiguous");
                for (global, local, delta) in requested {
                    if block.global_columns.get(local) != Some(&global) {
                        return Err(SampleError::Provider(format!(
                            "invalid local position for column {global} in block {block_id}"
                        )));
                    }
                    let offset = local * stride + start;
                    for (dest, delta) in data[offset..offset + rows].iter_mut().zip(delta) {
                        *dest += *delta;
                    }
                }
                Ok::<_, SampleError>(())
            }).map_err(sample_error)??;
        }
        Ok(())
    }

    fn finish_level(
        &mut self,
        level: usize,
        active_global_columns: &[usize],
    ) -> Result<(), SampleError> {
        self.cache
            .finish_level(level, active_global_columns)
            .map_err(sample_error)?;
        self.extension_directory = None;
        self.initial_raw_prefix = false;
        self.active = ActiveColumnMap::new(self.cache.store().active_columns().to_vec())
            .map_err(sample_error)?;
        Ok(())
    }

    fn checkpoint_path(&self) -> Option<&Path> {
        Some(self.current_checkpoint())
    }

    fn checkpoint_generation(&self) -> Option<u64> {
        Some(self.cache.store().generation())
    }

    fn level_committed(&mut self) -> Result<(), SampleError> {
        self.cache
            .store()
            .prune_checkpoints(self.checkpoint_retention)
            .map_err(sample_error)
    }

    fn resident_bytes(&self) -> u64 {
        self.cache.resident_bytes() as u64
    }

    fn peak_resident_bytes(&self) -> u64 {
        self.cache.peak_resident_bytes() as u64
    }

    fn release_resident(&mut self) -> Result<(), SampleError> {
        self.cache.release_resident().map_err(sample_error)
    }

    fn rebalance_memory(
        &mut self,
        context: rsrs_core::sample_workspace::WorkspaceMemoryContext,
    ) -> Result<Option<rsrs_core::sample_workspace::WorkspaceMemoryState>, SampleError> {
        let Some(configuration) = &self.adaptive else {
            return Ok(None);
        };
        if configuration.total_memory_bytes == 0 {
            return Err(SampleError::Provider(
                "adaptive workspace total_memory_bytes must be positive".into(),
            ));
        }
        let non_cache_resident = context
            .process_resident_bytes
            .saturating_sub(self.cache.resident_bytes() as u64);
        let available = (configuration.total_memory_bytes as u64)
            .saturating_sub(configuration.safety_reserve_bytes as u64)
            .saturating_sub(non_cache_resident)
            .saturating_sub(context.estimated_next_batch_bytes);
        let maximum = configuration.maximum_cache_bytes.unwrap_or(usize::MAX) as u64;
        let selected = available
            .max(configuration.minimum_cache_bytes as u64)
            .min(maximum)
            .max(1);
        self.cache
            .set_budget_bytes(selected as usize)
            .map_err(sample_error)?;
        Ok(Some(rsrs_core::sample_workspace::WorkspaceMemoryState {
            cache_budget_bytes: selected,
            total_memory_target_bytes: configuration.total_memory_bytes as u64,
            safety_reserve_bytes: configuration.safety_reserve_bytes as u64,
            estimated_next_batch_bytes: context.estimated_next_batch_bytes,
        }))
    }
}
