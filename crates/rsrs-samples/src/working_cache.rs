//! Bounded copy-on-write block cache for transformed RSRS sketches.
//!
//! The immutable sample cache implements [`SketchBlockStore::load_block`].
//! Dirty evictions are written only to the per-run overlay. At a level
//! boundary the caller flushes the cache and asks the backing store to create
//! a compact checkpoint containing the new active global columns.

use std::{collections::HashMap, error::Error, fmt, hash::Hash, mem::size_of};

/// Mapping stored in every compact checkpoint. RSRS factors retain global
/// indices; the mutable sketch backend resolves them to compact local columns.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ActiveColumnMap {
    global_columns: Vec<usize>,
    global_to_local: HashMap<usize, usize>,
}

impl ActiveColumnMap {
    pub fn new(global_columns: Vec<usize>) -> Result<Self, WorkingCacheError> {
        let mut global_to_local = HashMap::with_capacity(global_columns.len());
        for (local, &global) in global_columns.iter().enumerate() {
            if global_to_local.insert(global, local).is_some() {
                return Err(WorkingCacheError::InvalidBlock(format!(
                    "global column {global} occurs more than once"
                )));
            }
        }
        Ok(Self {
            global_columns,
            global_to_local,
        })
    }

    pub fn global_columns(&self) -> &[usize] {
        &self.global_columns
    }

    pub fn local(&self, global: usize) -> Option<usize> {
        self.global_to_local.get(&global).copied()
    }

    pub fn locals(&self, globals: &[usize]) -> Result<Vec<usize>, WorkingCacheError> {
        globals
            .iter()
            .map(|&global| {
                self.local(global).ok_or_else(|| {
                    WorkingCacheError::InvalidBlock(format!("global column {global} is not active"))
                })
            })
            .collect()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum WorkingFamily {
    YTest,
    YSketch,
    ZTest,
    ZSketch,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BlockKey {
    pub family: WorkingFamily,
    pub block: usize,
}

/// One column block. Values are row-major `(sample_row, local_column)` and
/// `global_columns` keeps the block independent of any particular octree.
#[derive(Debug, Clone, PartialEq)]
pub struct SketchBlock<Item> {
    pub rows: usize,
    pub global_columns: Vec<usize>,
    pub values: Vec<Item>,
}

impl<Item> SketchBlock<Item> {
    pub fn validate(&self) -> Result<(), WorkingCacheError> {
        if self.values.len() != self.rows.saturating_mul(self.global_columns.len()) {
            return Err(WorkingCacheError::InvalidBlock(format!(
                "{} values do not match shape [{}, {}]",
                self.values.len(),
                self.rows,
                self.global_columns.len()
            )));
        }
        Ok(())
    }

    pub fn bytes(&self) -> usize {
        self.values.len().saturating_mul(size_of::<Item>())
            + self.global_columns.len().saturating_mul(size_of::<usize>())
    }
}

#[derive(Debug)]
pub enum WorkingCacheError {
    Backend(String),
    InvalidBlock(String),
    BudgetTooSmall { required: usize, budget: usize },
}

impl fmt::Display for WorkingCacheError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Backend(message) | Self::InvalidBlock(message) => message.fmt(formatter),
            Self::BudgetTooSmall { required, budget } => write!(
                formatter,
                "one sketch block requires {required} bytes but the LRU budget is {budget} bytes"
            ),
        }
    }
}

impl Error for WorkingCacheError {}

/// Disk/storage contract for the LRU. `store_block` writes to the mutable
/// per-run overlay, never to the immutable raw cache.
pub trait SketchBlockStore<Item> {
    fn load_block(&mut self, key: BlockKey) -> Result<SketchBlock<Item>, WorkingCacheError>;
    fn store_block(
        &mut self,
        key: BlockKey,
        block: &SketchBlock<Item>,
    ) -> Result<(), WorkingCacheError>;

    /// Atomically create the next self-contained checkpoint after all dirty
    /// blocks have been flushed. The returned generation identifies the new
    /// checkpoint used as the next level's immutable base.
    fn compact_level(
        &mut self,
        level: usize,
        active_global_columns: &[usize],
    ) -> Result<u64, WorkingCacheError>;
}

/// Representation retained between accesses. The storage API always sees
/// row-major sketch blocks, including when a numerical backend packs panels.
pub trait ResidentSketchBlock<Item>: Sized {
    fn from_storage(block: SketchBlock<Item>) -> Self;
    fn bytes(&self) -> usize;
    fn write_to<S: SketchBlockStore<Item>>(
        &self,
        store: &mut S,
        key: BlockKey,
    ) -> Result<(), WorkingCacheError>;
}

impl<Item> ResidentSketchBlock<Item> for SketchBlock<Item> {
    fn from_storage(block: Self) -> Self {
        block
    }
    fn bytes(&self) -> usize {
        SketchBlock::bytes(self)
    }
    fn write_to<S: SketchBlockStore<Item>>(
        &self,
        store: &mut S,
        key: BlockKey,
    ) -> Result<(), WorkingCacheError> {
        store.store_block(key, self)
    }
}

struct ResidentBlock<Block> {
    block: Block,
    dirty: bool,
    last_access: u64,
}

/// Byte-bounded LRU retaining only blocks used by the current factorization.
pub struct LruSketchCache<Item, Store, Block = SketchBlock<Item>> {
    scalar: std::marker::PhantomData<Item>,
    store: Store,
    budget_bytes: usize,
    resident_bytes: usize,
    peak_resident_bytes: usize,
    clock: u64,
    blocks: HashMap<BlockKey, ResidentBlock<Block>>,
    read_seconds: f64,
    write_seconds: f64,
    compaction_seconds: f64,
    read_blocks: usize,
    write_blocks: usize,
}

impl<Item, Store> LruSketchCache<Item, Store>
where
    Store: SketchBlockStore<Item>,
{
    pub fn new(store: Store, budget_bytes: usize) -> Self {
        Self::with_resident_layout(store, budget_bytes)
    }
}

impl<Item, Store: SketchBlockStore<Item>, Block: ResidentSketchBlock<Item>>
    LruSketchCache<Item, Store, Block>
{
    pub fn with_resident_layout(store: Store, budget_bytes: usize) -> Self {
        Self {
            scalar: std::marker::PhantomData,
            store,
            budget_bytes,
            resident_bytes: 0,
            peak_resident_bytes: 0,
            clock: 0,
            blocks: HashMap::new(),
            read_seconds: 0.0,
            write_seconds: 0.0,
            compaction_seconds: 0.0,
            read_blocks: 0,
            write_blocks: 0,
        }
    }

    pub fn resident_bytes(&self) -> usize {
        self.resident_bytes
    }

    pub fn resident_blocks(&self) -> usize {
        self.blocks.len()
    }

    pub fn peak_resident_bytes(&self) -> usize {
        self.peak_resident_bytes
    }

    pub fn budget_bytes(&self) -> usize {
        self.budget_bytes
    }

    pub fn io_statistics(&self) -> (f64, f64, f64, usize, usize) {
        (
            self.read_seconds,
            self.write_seconds,
            self.compaction_seconds,
            self.read_blocks,
            self.write_blocks,
        )
    }

    pub fn set_budget_bytes(&mut self, budget_bytes: usize) -> Result<(), WorkingCacheError> {
        if budget_bytes == 0 {
            return Err(WorkingCacheError::BudgetTooSmall {
                required: 1,
                budget: 0,
            });
        }
        self.budget_bytes = budget_bytes;
        self.evict_until(0)
    }

    pub fn store(&self) -> &Store {
        &self.store
    }

    pub fn store_mut(&mut self) -> &mut Store {
        &mut self.store
    }

    fn touch(&mut self, key: BlockKey) {
        self.clock = self.clock.wrapping_add(1);
        if let Some(resident) = self.blocks.get_mut(&key) {
            resident.last_access = self.clock;
        }
    }

    fn ensure_resident(&mut self, key: BlockKey) -> Result<(), WorkingCacheError> {
        if self.blocks.contains_key(&key) {
            self.touch(key);
            return Ok(());
        }
        let started = std::time::Instant::now();
        let block = self.store.load_block(key)?;
        self.read_seconds += started.elapsed().as_secs_f64();
        self.read_blocks += 1;
        block.validate()?;
        let bytes = block.bytes();
        if bytes > self.budget_bytes {
            return Err(WorkingCacheError::BudgetTooSmall {
                required: bytes,
                budget: self.budget_bytes,
            });
        }
        self.evict_until(bytes)?;
        self.clock = self.clock.wrapping_add(1);
        self.resident_bytes += bytes;
        self.peak_resident_bytes = self.peak_resident_bytes.max(self.resident_bytes);
        self.blocks.insert(
            key,
            ResidentBlock {
                block: Block::from_storage(block),
                dirty: false,
                last_access: self.clock,
            },
        );
        Ok(())
    }

    fn evict_until(&mut self, incoming_bytes: usize) -> Result<(), WorkingCacheError> {
        while self.resident_bytes.saturating_add(incoming_bytes) > self.budget_bytes {
            let key = self
                .blocks
                .iter()
                .min_by_key(|(_, resident)| resident.last_access)
                .map(|(key, _)| *key)
                .ok_or(WorkingCacheError::BudgetTooSmall {
                    required: incoming_bytes,
                    budget: self.budget_bytes,
                })?;
            self.evict(key)?;
        }
        Ok(())
    }

    fn evict(&mut self, key: BlockKey) -> Result<(), WorkingCacheError> {
        let resident = self
            .blocks
            .get(&key)
            .expect("an LRU key selected from the map must exist");
        if resident.dirty {
            let started = std::time::Instant::now();
            resident.block.write_to(&mut self.store, key)?;
            self.write_seconds += started.elapsed().as_secs_f64();
            self.write_blocks += 1;
        }
        self.resident_bytes = self.resident_bytes.saturating_sub(resident.block.bytes());
        self.blocks.remove(&key);
        Ok(())
    }

    pub fn with_block<ResultValue>(
        &mut self,
        key: BlockKey,
        operation: impl FnOnce(&Block) -> ResultValue,
    ) -> Result<ResultValue, WorkingCacheError> {
        self.ensure_resident(key)?;
        Ok(operation(
            &self.blocks.get(&key).expect("block is resident").block,
        ))
    }

    pub fn with_block_mut<ResultValue>(
        &mut self,
        key: BlockKey,
        operation: impl FnOnce(&mut Block) -> ResultValue,
    ) -> Result<ResultValue, WorkingCacheError> {
        self.ensure_resident(key)?;
        let resident = self.blocks.get_mut(&key).expect("block is resident");
        resident.dirty = true;
        Ok(operation(&mut resident.block))
    }

    pub fn flush(&mut self) -> Result<(), WorkingCacheError> {
        for (key, resident) in &mut self.blocks {
            if resident.dirty {
                let started = std::time::Instant::now();
                resident.block.write_to(&mut self.store, *key)?;
                self.write_seconds += started.elapsed().as_secs_f64();
                self.write_blocks += 1;
                resident.dirty = false;
            }
        }
        Ok(())
    }

    /// Complete a level, switch the backing store to the compact checkpoint,
    /// and release every resident block. No transformed data is lost because
    /// dirty blocks are flushed before compaction.
    pub fn finish_level(
        &mut self,
        level: usize,
        active_global_columns: &[usize],
    ) -> Result<u64, WorkingCacheError> {
        self.flush()?;
        let started = std::time::Instant::now();
        let generation = self.store.compact_level(level, active_global_columns)?;
        self.compaction_seconds += started.elapsed().as_secs_f64();
        self.blocks.clear();
        self.resident_bytes = 0;
        Ok(generation)
    }

    /// Flush any last dirty blocks and release all resident memory without
    /// creating another level checkpoint.
    pub fn release_resident(&mut self) -> Result<(), WorkingCacheError> {
        self.flush()?;
        self.blocks.clear();
        self.resident_bytes = 0;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Default)]
    struct MemoryStore {
        raw: HashMap<BlockKey, SketchBlock<f64>>,
        checkpoint: HashMap<BlockKey, SketchBlock<f64>>,
        overlay: HashMap<BlockKey, SketchBlock<f64>>,
        writes: Vec<BlockKey>,
        generations: u64,
    }

    impl SketchBlockStore<f64> for MemoryStore {
        fn load_block(&mut self, key: BlockKey) -> Result<SketchBlock<f64>, WorkingCacheError> {
            self.overlay
                .get(&key)
                .or_else(|| self.checkpoint.get(&key))
                .or_else(|| self.raw.get(&key))
                .cloned()
                .ok_or_else(|| WorkingCacheError::Backend("missing block".into()))
        }

        fn store_block(
            &mut self,
            key: BlockKey,
            block: &SketchBlock<f64>,
        ) -> Result<(), WorkingCacheError> {
            self.overlay.insert(key, block.clone());
            self.writes.push(key);
            Ok(())
        }

        fn compact_level(
            &mut self,
            _level: usize,
            active: &[usize],
        ) -> Result<u64, WorkingCacheError> {
            let mut next = if self.checkpoint.is_empty() {
                self.raw.clone()
            } else {
                self.checkpoint.clone()
            };
            for (key, value) in self.overlay.drain() {
                next.insert(key, value);
            }
            for block in next.values_mut() {
                let keep = block
                    .global_columns
                    .iter()
                    .enumerate()
                    .filter(|(_, column)| active.contains(column))
                    .map(|(local, _)| local)
                    .collect::<Vec<_>>();
                let mut values = Vec::with_capacity(block.rows * keep.len());
                for row in 0..block.rows {
                    for &column in &keep {
                        values.push(block.values[row * block.global_columns.len() + column]);
                    }
                }
                block.global_columns = keep
                    .iter()
                    .map(|&column| block.global_columns[column])
                    .collect();
                block.values = values;
            }
            self.checkpoint = next;
            self.generations += 1;
            Ok(self.generations)
        }
    }

    fn block(start: usize, value: f64) -> SketchBlock<f64> {
        SketchBlock {
            rows: 2,
            global_columns: vec![start, start + 1],
            values: vec![value; 4],
        }
    }

    #[test]
    fn dirty_lru_eviction_writes_only_to_the_overlay() {
        let y0 = BlockKey {
            family: WorkingFamily::YSketch,
            block: 0,
        };
        let y1 = BlockKey {
            family: WorkingFamily::YSketch,
            block: 1,
        };
        let mut store = MemoryStore::default();
        store.raw.insert(y0, block(0, 1.0));
        store.raw.insert(y1, block(2, 2.0));
        let one_block = store.raw[&y0].bytes();
        let mut cache = LruSketchCache::new(store, one_block);
        cache
            .with_block_mut(y0, |block| block.values[0] = 9.0)
            .unwrap();
        cache.with_block(y1, |_| ()).unwrap();
        assert_eq!(cache.store().writes, vec![y0]);
        assert_eq!(cache.store().raw[&y0].values[0], 1.0);
        assert_eq!(cache.store().overlay[&y0].values[0], 9.0);
    }

    #[test]
    fn level_completion_flushes_compacts_and_releases_ram() {
        let y0 = BlockKey {
            family: WorkingFamily::YSketch,
            block: 0,
        };
        let mut store = MemoryStore::default();
        store.raw.insert(y0, block(0, 1.0));
        let mut cache = LruSketchCache::new(store, 1024);
        cache
            .with_block_mut(y0, |block| block.values[3] = 7.0)
            .unwrap();
        assert!(cache.resident_bytes() > 0);
        assert_eq!(cache.finish_level(5, &[1]).unwrap(), 1);
        assert_eq!(cache.resident_bytes(), 0);
        assert_eq!(cache.resident_blocks(), 0);
        assert_eq!(cache.store().raw[&y0].global_columns, vec![0, 1]);
        assert_eq!(cache.store().raw[&y0].values, vec![1.0; 4]);
        assert_eq!(cache.store().checkpoint[&y0].global_columns, vec![1]);
        assert_eq!(cache.store().checkpoint[&y0].values, vec![1.0, 7.0]);
    }

    #[test]
    fn active_column_map_resolves_global_indices_after_compaction() {
        let map = ActiveColumnMap::new(vec![2, 5, 9]).unwrap();
        assert_eq!(map.locals(&[9, 2]).unwrap(), vec![2, 0]);
        assert!(map.locals(&[7]).is_err());
        assert!(ActiveColumnMap::new(vec![2, 2]).is_err());
    }

    #[test]
    fn shrinking_budget_evicts_to_the_new_limit() {
        let mut store = MemoryStore::default();
        for index in 0..3 {
            store.raw.insert(
                BlockKey {
                    family: WorkingFamily::YTest,
                    block: index,
                },
                block(2 * index, index as f64),
            );
        }
        let one_block = store.raw.values().next().unwrap().bytes();
        let mut cache = LruSketchCache::new(store, 3 * one_block);
        for index in 0..3 {
            cache
                .with_block(
                    BlockKey {
                        family: WorkingFamily::YTest,
                        block: index,
                    },
                    |_| (),
                )
                .unwrap();
        }
        cache.set_budget_bytes(one_block).unwrap();
        assert_eq!(cache.budget_bytes(), one_block);
        assert!(cache.resident_bytes() <= one_block);
        assert_eq!(cache.resident_blocks(), 1);
    }
}
