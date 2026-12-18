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
        ActiveColumnMap, BlockKey, LruSketchCache, SketchBlockStore, WorkingCacheError,
        WorkingFamily,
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

pub struct Hdf5SampleWorkspace<Item>
where
    Hdf5WorkingStore: SketchBlockStore<Item>,
{
    cache: LruSketchCache<Item, Hdf5WorkingStore>,
    active: ActiveColumnMap,
    rows: usize,
    dimension: usize,
    block_columns: usize,
    has_z: bool,
    adaptive: Option<AdaptiveWorkspaceConfiguration>,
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
        Ok(Self {
            cache: LruSketchCache::new(store, budget_bytes),
            active,
            rows,
            dimension,
            block_columns,
            has_z,
            adaptive: None,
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
        self.cache.store_mut().set_checkpoint_retention(retention);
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
        Self::from_store(store, budget_bytes)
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
        Self::from_store(store, budget_bytes)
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

    fn read_family_columns(
        &mut self,
        family: SampleFamily,
        rows: usize,
        global_columns: &[usize],
    ) -> Result<DynArray<Item, 2>, SampleError> {
        if rows > self.rows {
            return Err(SampleError::InsufficientRows {
                requested: rows,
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
                    for (output, global, local) in &requested {
                        if block.global_columns.get(*local) != Some(global) {
                            return Err(SampleError::Provider(format!(
                                "column {global} is absent from resident block {block_id} at local position {local}"
                            )));
                        }
                        for row in 0..rows {
                            result[[row, *output]] =
                                block.values[row * block.global_columns.len() + *local];
                        }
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
        if values.shape() != [rows, global_columns.len()] || rows > self.rows {
            return Err(SampleError::InvalidShape(format!(
                "LRU scatter shape {:?} does not match [{rows}, {}]",
                values.shape(),
                global_columns.len()
            )));
        }
        let grouped = self.grouped_columns(global_columns)?;
        for (block_id, requested) in grouped {
            let key = BlockKey {
                family: working_family(family),
                block: block_id,
            };
            self.cache
                .with_block_mut(key, |block| {
                    let width = block.global_columns.len();
                    for (input, global, local) in &requested {
                        if block.global_columns.get(*local) != Some(global) {
                            return Err(SampleError::Provider(format!(
                                "column {global} is absent from resident block {block_id} at local position {local}"
                            )));
                        }
                        for row in 0..rows {
                            block.values[row * width + *local] += values[[row, *input]];
                        }
                    }
                    Ok::<_, SampleError>(())
                })
                .map_err(sample_error)??;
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
        self.active = ActiveColumnMap::new(self.cache.store().active_columns().to_vec())
            .map_err(sample_error)?;
        Ok(())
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
