//! HDF5 backing store for [`crate::working_cache::LruSketchCache`].
//!
//! The raw cache is opened read-only. Dirty blocks are written to a per-run
//! overlay. `compact_level` merges that overlay with the preceding immutable
//! base into a new compact checkpoint and atomically publishes it.

use crate::{
    generate_complex_indexed, generate_real_indexed,
    working_cache::{BlockKey, SketchBlock, SketchBlockStore, WorkingCacheError, WorkingFamily},
    SampleCacheMetadata, ScalarKind,
};
use hdf5::File;
use ndarray::{s, Array2, ArrayView2};
use num_complex::Complex64;
use std::{
    collections::HashSet,
    fs,
    path::{Path, PathBuf},
};

fn backend(error: impl std::fmt::Display) -> WorkingCacheError {
    WorkingCacheError::Backend(error.to_string())
}

fn family_name(family: WorkingFamily) -> &'static str {
    match family {
        WorkingFamily::YTest => "y_test",
        WorkingFamily::YSketch => "y_sketch",
        WorkingFamily::ZTest => "z_test",
        WorkingFamily::ZSketch => "z_sketch",
    }
}

fn is_z(family: WorkingFamily) -> bool {
    matches!(family, WorkingFamily::ZTest | WorkingFamily::ZSketch)
}

fn is_test(family: WorkingFamily) -> bool {
    matches!(family, WorkingFamily::YTest | WorkingFamily::ZTest)
}

const FAMILIES: [WorkingFamily; 4] = [
    WorkingFamily::YTest,
    WorkingFamily::YSketch,
    WorkingFamily::ZTest,
    WorkingFamily::ZSketch,
];

/// One run's mutable HDF5 state. `current` is either the original raw cache or
/// the most recent self-contained checkpoint; `overlay` contains only dirty
/// blocks from the level currently being processed.
pub struct Hdf5WorkingStore {
    raw_path: PathBuf,
    workspace: PathBuf,
    current_path: PathBuf,
    overlay_path: PathBuf,
    current: File,
    overlay: File,
    rows: usize,
    raw_row_offset: usize,
    // An activated suffix is already replayed and compacted to the same columns
    // as current. The next level checkpoint coalesces the two row segments.
    extension: Option<(File, usize)>,
    block_columns: usize,
    active_columns: Vec<usize>,
    has_z: bool,
    scalar_kind: ScalarKind,
    metadata: SampleCacheMetadata,
    current_is_raw: bool,
    generation: u64,
    /// Number of compact checkpoints to retain. `None` keeps all history;
    /// `Some(1)` keeps only the current checkpoint.
    checkpoint_retention: Option<usize>,
}

impl Hdf5WorkingStore {
    pub fn create(
        raw_path: impl AsRef<Path>,
        workspace: impl AsRef<Path>,
        rows: usize,
        block_columns: usize,
    ) -> Result<Self, WorkingCacheError> {
        if block_columns == 0 {
            return Err(WorkingCacheError::InvalidBlock(
                "HDF5 block width must be positive".into(),
            ));
        }
        let raw_path = raw_path.as_ref().to_path_buf();
        let workspace = workspace.as_ref().to_path_buf();
        fs::create_dir_all(&workspace).map_err(backend)?;
        let raw_cache = crate::hdf5_store::Hdf5SketchCache::open(&raw_path).map_err(backend)?;
        let metadata = raw_cache.metadata().clone();
        let current = File::open(&raw_path).map_err(backend)?;
        let y_shape = current.dataset("sketches/y/real").map_err(backend)?.shape();
        if y_shape.len() != 2 || rows > y_shape[0] {
            return Err(WorkingCacheError::InvalidBlock(format!(
                "requested {rows} rows from raw sketch shape {y_shape:?}"
            )));
        }
        let has_z = current.dataset("sketches/z/real").is_ok();
        let scalar_kind = if current.dataset("sketches/y/imag").is_ok() {
            ScalarKind::Complex64
        } else {
            ScalarKind::Real64
        };
        let overlay_path = workspace.join("working_overlay_generation_0.h5");
        let overlay = File::create(&overlay_path).map_err(backend)?;
        overlay.create_group("blocks").map_err(backend)?;
        for family in FAMILIES {
            if is_z(family) && !has_z {
                continue;
            }
            overlay
                .create_group(&format!("blocks/{}", family_name(family)))
                .map_err(backend)?;
        }
        Ok(Self {
            raw_path: raw_path.clone(),
            workspace,
            current_path: raw_path,
            overlay_path,
            current,
            overlay,
            rows,
            raw_row_offset: 0,
            extension: None,
            block_columns,
            active_columns: (0..y_shape[1]).collect(),
            has_z,
            scalar_kind,
            metadata,
            current_is_raw: true,
            generation: 0,
            checkpoint_retention: None,
        })
    }

    /// Reopen a previously published compacted workspace generation.
    ///
    /// The raw cache remains the immutable source of metadata and scalar
    /// type; `current_path` supplies the transformed active-column payload.
    /// A new overlay is created so resumed work cannot mutate the checkpoint
    /// that was used for recovery.
    pub fn open_checkpoint(
        raw_path: impl AsRef<Path>,
        workspace: impl AsRef<Path>,
        current_path: impl AsRef<Path>,
        rows: usize,
        block_columns: usize,
    ) -> Result<Self, WorkingCacheError> {
        let mut store = Self::create(raw_path, workspace, rows, block_columns)?;
        let current_path = current_path.as_ref().to_path_buf();
        let current = File::open(&current_path).map_err(backend)?;
        let globals = current
            .dataset("global_columns")
            .map_err(backend)?
            .read_1d::<u64>()
            .map_err(backend)?
            .iter()
            .map(|&value| value as usize)
            .collect::<Vec<_>>();
        if globals.is_empty() {
            return Err(WorkingCacheError::InvalidBlock(
                "checkpoint workspace contains no active columns".into(),
            ));
        }
        if globals
            .iter()
            .any(|&column| column >= store.metadata.operator_dimension)
        {
            return Err(WorkingCacheError::InvalidBlock(
                "checkpoint workspace contains an out-of-range global column".into(),
            ));
        }
        let shape = current
            .dataset("working/y_test/real")
            .map_err(backend)?
            .shape();
        if shape.len() != 2 || shape[1] != globals.len() || shape[0] > rows {
            return Err(WorkingCacheError::InvalidBlock(format!(
                "checkpoint workspace shape {shape:?} does not match [{rows}, {}]",
                globals.len()
            )));
        }
        store.rows = shape[0];
        store.current = current;
        store.current_path = current_path;
        store.active_columns = globals;
        store.current_is_raw = false;
        // Never reuse an already published generation, including a workspace
        // left behind by an interruption before its manifest was committed.
        store.generation = fs::read_dir(&store.workspace)
            .map_err(backend)?
            .filter_map(Result::ok)
            .filter_map(|entry| Self::checkpoint_generation(&entry.path()))
            .max()
            .unwrap_or(1);
        store.reset_overlay()?;
        Ok(store)
    }

    pub fn workspace_directory(&self) -> &Path {
        &self.workspace
    }

    /// Select a contiguous piece of the immutable cache before any updates.
    pub fn select_raw_rows(&mut self, start: usize, count: usize) -> Result<(), WorkingCacheError> {
        if !self.current_is_raw || start.checked_add(count).is_none_or(|end| end > self.rows) {
            return Err(WorkingCacheError::InvalidBlock(
                "invalid initial raw sample window".into(),
            ));
        }
        self.raw_row_offset = start;
        self.rows = count;
        Ok(())
    }

    pub fn attach_compact_suffix(&mut self, suffix: &Self) -> Result<(), WorkingCacheError> {
        if self.current_is_raw
            || suffix.current_is_raw
            || self.extension.is_some()
            || self.active_columns != suffix.active_columns
            || self.raw_path != suffix.raw_path
            || self.rows != suffix.raw_row_offset
        {
            return Err(WorkingCacheError::InvalidBlock(
                "incompatible replayed sample suffix".into(),
            ));
        }
        self.extension = Some((suffix.current.clone(), self.rows));
        self.rows += suffix.rows;
        Ok(())
    }

    fn read_part(
        &self,
        path: &str,
        columns: std::ops::Range<usize>,
    ) -> Result<Vec<f64>, WorkingCacheError> {
        let start = if self.current_is_raw {
            self.raw_row_offset
        } else {
            0
        };
        let base_rows = self.extension.as_ref().map_or(self.rows, |(_, base)| *base);
        let mut values = self
            .current
            .dataset(path)
            .map_err(backend)?
            .read_slice_2d::<f64, _>(s![start..start + base_rows, columns.clone()])
            .map_err(backend)?
            .into_raw_vec();
        if let Some((suffix, _)) = &self.extension {
            let extra = suffix
                .dataset(path)
                .map_err(backend)?
                .read_slice_2d::<f64, _>(s![.., columns])
                .map_err(backend)?;
            values.extend(extra.into_raw_vec());
        }
        Ok(values)
    }

    pub fn raw_path(&self) -> &Path {
        &self.raw_path
    }

    pub fn generation(&self) -> u64 {
        self.generation
    }

    pub fn current_path(&self) -> &Path {
        &self.current_path
    }

    pub fn operator_dimension(&self) -> usize {
        self.metadata.operator_dimension
    }

    pub fn active_columns(&self) -> &[usize] {
        &self.active_columns
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn block_columns(&self) -> usize {
        self.block_columns
    }

    pub fn has_z(&self) -> bool {
        self.has_z
    }

    pub fn scalar_kind(&self) -> ScalarKind {
        self.scalar_kind
    }

    pub fn set_checkpoint_retention(&mut self, retention: Option<usize>) {
        self.checkpoint_retention = retention.filter(|&value| value > 0);
    }

    fn block_range(&self, block: usize) -> Result<std::ops::Range<usize>, WorkingCacheError> {
        let first = block
            .checked_mul(self.block_columns)
            .ok_or_else(|| WorkingCacheError::InvalidBlock("block index overflow".into()))?;
        if first >= self.active_columns.len() {
            return Err(WorkingCacheError::InvalidBlock(format!(
                "block {block} starts beyond {} active columns",
                self.active_columns.len()
            )));
        }
        Ok(first..(first + self.block_columns).min(self.active_columns.len()))
    }

    fn overlay_group(&self, key: BlockKey) -> String {
        format!("blocks/{}/{}", family_name(key.family), key.block)
    }

    fn reset_overlay(&mut self) -> Result<(), WorkingCacheError> {
        let old_path = self.overlay_path.clone();
        let new_path = self
            .workspace
            .join(format!("working_overlay_generation_{}.h5", self.generation));
        let replacement = File::create(&new_path).map_err(backend)?;
        let old = std::mem::replace(&mut self.overlay, replacement);
        drop(old);
        if old_path != new_path {
            let _ = fs::remove_file(old_path);
        }
        self.overlay_path = new_path;
        self.overlay.create_group("blocks").map_err(backend)?;
        for family in FAMILIES {
            if is_z(family) && !self.has_z {
                continue;
            }
            self.overlay
                .create_group(&format!("blocks/{}", family_name(family)))
                .map_err(backend)?;
        }
        Ok(())
    }

    fn validate_family(&self, family: WorkingFamily) -> Result<(), WorkingCacheError> {
        if is_z(family) && !self.has_z {
            return Err(WorkingCacheError::InvalidBlock(
                "Z block requested from a Y-only cache".into(),
            ));
        }
        Ok(())
    }

    fn read_real(&self, key: BlockKey) -> Result<SketchBlock<f64>, WorkingCacheError> {
        self.validate_family(key.family)?;
        let group = self.overlay_group(key);
        if self.overlay.link_exists(&group) {
            let group = self.overlay.group(&group).map_err(backend)?;
            let globals = group
                .dataset("global_columns")
                .map_err(backend)?
                .read_1d::<u64>()
                .map_err(backend)?
                .iter()
                .map(|&value| value as usize)
                .collect::<Vec<_>>();
            let values = group
                .dataset("real")
                .map_err(backend)?
                .read_2d::<f64>()
                .map_err(backend)?
                .into_raw_vec();
            return Ok(SketchBlock {
                rows: self.rows,
                global_columns: globals,
                values,
            });
        }
        let range = self.block_range(key.block)?;
        let globals = self.active_columns[range.clone()].to_vec();
        let values = if self.current_is_raw && is_test(key.family) {
            let recipe = match key.family {
                WorkingFamily::YTest => &self.metadata.y_test,
                WorkingFamily::ZTest => self.metadata.z_test.as_ref().ok_or_else(|| {
                    WorkingCacheError::InvalidBlock("Z test requested from Y-only cache".into())
                })?,
                _ => unreachable!(),
            };
            generate_real_indexed(
                &recipe.generator,
                self.raw_row_offset..self.raw_row_offset + self.rows,
                globals.iter().copied(),
                self.metadata.operator_dimension,
            )
            .map_err(backend)?
        } else {
            let path = if self.current_is_raw {
                match key.family {
                    WorkingFamily::YSketch => "sketches/y/real".to_string(),
                    WorkingFamily::ZSketch => "sketches/z/real".to_string(),
                    _ => unreachable!(),
                }
            } else {
                format!("working/{}/real", family_name(key.family))
            };
            self.read_part(&path, range)?
        };
        Ok(SketchBlock {
            rows: self.rows,
            global_columns: globals,
            values,
        })
    }

    fn read_complex(&self, key: BlockKey) -> Result<SketchBlock<Complex64>, WorkingCacheError> {
        self.validate_family(key.family)?;
        let group = self.overlay_group(key);
        if self.overlay.link_exists(&group) {
            let group = self.overlay.group(&group).map_err(backend)?;
            let globals = group
                .dataset("global_columns")
                .map_err(backend)?
                .read_1d::<u64>()
                .map_err(backend)?
                .iter()
                .map(|&value| value as usize)
                .collect::<Vec<_>>();
            let real = group
                .dataset("real")
                .map_err(backend)?
                .read_2d::<f64>()
                .map_err(backend)?
                .into_raw_vec();
            let imag = group
                .dataset("imag")
                .map_err(backend)?
                .read_2d::<f64>()
                .map_err(backend)?
                .into_raw_vec();
            let values = real
                .into_iter()
                .zip(imag)
                .map(|(re, im)| Complex64::new(re, im))
                .collect();
            return Ok(SketchBlock {
                rows: self.rows,
                global_columns: globals,
                values,
            });
        }
        let range = self.block_range(key.block)?;
        let globals = self.active_columns[range.clone()].to_vec();
        let mut values = if self.current_is_raw && is_test(key.family) {
            let recipe = match key.family {
                WorkingFamily::YTest => &self.metadata.y_test,
                WorkingFamily::ZTest => self.metadata.z_test.as_ref().ok_or_else(|| {
                    WorkingCacheError::InvalidBlock("Z test requested from Y-only cache".into())
                })?,
                _ => unreachable!(),
            };
            generate_complex_indexed(
                &recipe.generator,
                self.raw_row_offset..self.raw_row_offset + self.rows,
                globals.iter().copied(),
                self.metadata.operator_dimension,
            )
            .map_err(backend)?
        } else {
            let root = if self.current_is_raw {
                match key.family {
                    WorkingFamily::YSketch => "sketches/y".to_string(),
                    WorkingFamily::ZSketch => "sketches/z".to_string(),
                    _ => unreachable!(),
                }
            } else {
                format!("working/{}", family_name(key.family))
            };
            let read = |part: &str| self.read_part(&format!("{root}/{part}"), range.clone());
            read("real")?
                .into_iter()
                .zip(read("imag")?)
                .map(|(re, im)| Complex64::new(re, im))
                .collect()
        };
        // Core factorization updates always use transpose-form Z samples.
        // Convert a raw adjoint cache exactly once, when a block first enters
        // the run workspace. Overlay and checkpoint blocks are already in the
        // internal representation and must not be conjugated again.
        if self.current_is_raw
            && is_z(key.family)
            && matches!(self.metadata.z_mode, Some(crate::ZMode::Adjoint))
        {
            for value in &mut values {
                *value = value.conj();
            }
        }
        Ok(SketchBlock {
            rows: self.rows,
            global_columns: globals,
            values,
        })
    }

    fn replace_overlay_group(&self, key: BlockKey) -> Result<hdf5::Group, WorkingCacheError> {
        let path = self.overlay_group(key);
        if self.overlay.link_exists(&path) {
            self.overlay.unlink(&path).map_err(backend)?;
        }
        self.overlay.create_group(&path).map_err(backend)
    }

    fn write_real_block(
        &self,
        key: BlockKey,
        block: &SketchBlock<f64>,
    ) -> Result<(), WorkingCacheError> {
        block.validate()?;
        let group = self.replace_overlay_group(key)?;
        let globals = block
            .global_columns
            .iter()
            .map(|&value| value as u64)
            .collect::<Vec<_>>();
        group
            .new_dataset_builder()
            .with_data(&globals)
            .create("global_columns")
            .map_err(backend)?;
        let values = ArrayView2::from_shape(
            (block.rows, block.global_columns.len()),
            block.values.as_slice(),
        )
        .map_err(backend)?;
        group
            .new_dataset_builder()
            .with_data(&values)
            .create("real")
            .map_err(backend)?;
        Ok(())
    }

    fn write_complex_block(
        &self,
        key: BlockKey,
        block: &SketchBlock<Complex64>,
    ) -> Result<(), WorkingCacheError> {
        block.validate()?;
        let group = self.replace_overlay_group(key)?;
        let globals = block
            .global_columns
            .iter()
            .map(|&value| value as u64)
            .collect::<Vec<_>>();
        group
            .new_dataset_builder()
            .with_data(&globals)
            .create("global_columns")
            .map_err(backend)?;
        let real = Array2::from_shape_vec(
            (block.rows, block.global_columns.len()),
            block.values.iter().map(|value| value.re).collect(),
        )
        .map_err(backend)?;
        let imag = Array2::from_shape_vec(
            (block.rows, block.global_columns.len()),
            block.values.iter().map(|value| value.im).collect(),
        )
        .map_err(backend)?;
        group
            .new_dataset_builder()
            .with_data(&real)
            .create("real")
            .map_err(backend)?;
        group
            .new_dataset_builder()
            .with_data(&imag)
            .create("imag")
            .map_err(backend)?;
        Ok(())
    }

    fn checkpoint_file(&self, level: usize, generation: u64) -> PathBuf {
        self.workspace.join(format!(
            "checkpoint_level_{level}_generation_{generation}.h5"
        ))
    }

    fn checkpoint_generation(path: &Path) -> Option<u64> {
        let name = path.file_name()?.to_str()?.strip_prefix("checkpoint_level_")?;
        name.strip_suffix(".h5")?.rsplit_once("_generation_")?.1.parse().ok()
    }

    pub fn prune_checkpoints(&self, retention: Option<usize>) -> Result<(), WorkingCacheError> {
        let Some(retain) = retention else {
            return Ok(());
        };
        let mut files = fs::read_dir(&self.workspace)
            .map_err(backend)?
            .filter_map(Result::ok)
            .map(|entry| entry.path())
            .filter(|path| {
                path.file_name()
                    .and_then(|name| name.to_str())
                    .map(|name| name.starts_with("checkpoint_level_") && name.ends_with(".h5"))
                    .unwrap_or(false)
            })
            .collect::<Vec<_>>();
        files.sort_by_key(|path| Self::checkpoint_generation(path).unwrap_or(0));
        let remove_count = files.len().saturating_sub(retain);
        for path in files.into_iter().take(remove_count) {
            fs::remove_file(path).map_err(backend)?;
        }
        Ok(())
    }

    fn prepare_checkpoint(
        &self,
        path: &Path,
        columns: &[usize],
    ) -> Result<File, WorkingCacheError> {
        let file = File::create(path).map_err(backend)?;
        file.create_group("working").map_err(backend)?;
        for family in FAMILIES {
            if is_z(family) && !self.has_z {
                continue;
            }
            let group = file
                .create_group(&format!("working/{}", family_name(family)))
                .map_err(backend)?;
            // Mutable blocks are read over their active row prefix. Larger
            // row chunks reduce HDF5 metadata and per-chunk I/O overhead.
            // Keep each split-complex chunk near 512 KiB or smaller.
            let chunk = (
                self.rows.clamp(1, (65536 / self.block_columns.max(1)).max(1)),
                if columns.is_empty() || self.block_columns == 0 {
                    1
                } else {
                    columns.len().min(self.block_columns)
                },
            );
            group
                .new_dataset::<f64>()
                .shape((self.rows, columns.len()))
                .chunk(chunk)
                .create("real")
                .map_err(backend)?;
            if self.scalar_kind == ScalarKind::Complex64 {
                group
                    .new_dataset::<f64>()
                    .shape((self.rows, columns.len()))
                    .chunk(chunk)
                    .create("imag")
                    .map_err(backend)?;
            }
        }
        file.new_dataset_builder()
            .with_data(
                &columns
                    .iter()
                    .map(|&value| value as u64)
                    .collect::<Vec<_>>(),
            )
            .create("global_columns")
            .map_err(backend)?;
        Ok(file)
    }

    fn compact_real(&mut self, level: usize, active: &[usize]) -> Result<u64, WorkingCacheError> {
        let active_set = active.iter().copied().collect::<HashSet<_>>();
        let ordered = self
            .active_columns
            .iter()
            .copied()
            .filter(|column| active_set.contains(column))
            .collect::<Vec<_>>();
        if ordered.len() != active_set.len() {
            return Err(WorkingCacheError::InvalidBlock(
                "active checkpoint contains an unknown global column".into(),
            ));
        }
        let generation = self.generation + 1;
        let temporary = self
            .workspace
            .join(format!(".checkpoint_{generation}.tmp.h5"));
        let file = self.prepare_checkpoint(&temporary, &ordered)?;
        for family in FAMILIES {
            if is_z(family) && !self.has_z {
                continue;
            }
            let output = file
                .dataset(&format!("working/{}/real", family_name(family)))
                .map_err(backend)?;
            let mut output_column = 0;
            let blocks = self.active_columns.len().div_ceil(self.block_columns);
            for block_id in 0..blocks {
                let block = <Self as SketchBlockStore<f64>>::load_block(
                    self,
                    BlockKey {
                        family,
                        block: block_id,
                    },
                )?;
                let keep = block
                    .global_columns
                    .iter()
                    .enumerate()
                    .filter(|(_, column)| active_set.contains(column))
                    .map(|(local, _)| local)
                    .collect::<Vec<_>>();
                if keep.is_empty() {
                    continue;
                }
                let mut values = Vec::with_capacity(self.rows * keep.len());
                for row in 0..self.rows {
                    for &column in &keep {
                        values.push(block.values[row * block.global_columns.len() + column]);
                    }
                }
                let values =
                    Array2::from_shape_vec((self.rows, keep.len()), values).map_err(backend)?;
                output
                    .write_slice(&values, s![.., output_column..output_column + keep.len()])
                    .map_err(backend)?;
                output_column += keep.len();
            }
            debug_assert_eq!(output_column, ordered.len());
        }
        drop(file);
        let published = self.checkpoint_file(level, generation);
        fs::rename(&temporary, &published).map_err(backend)?;
        self.current = File::open(&published).map_err(backend)?;
        self.current_path = published;
        self.active_columns = ordered;
        self.current_is_raw = false;
        self.extension = None;
        self.generation = generation;
        self.reset_overlay()?;
        self.prune_checkpoints(self.checkpoint_retention)?;
        Ok(generation)
    }

    fn compact_complex(
        &mut self,
        level: usize,
        active: &[usize],
    ) -> Result<u64, WorkingCacheError> {
        let active_set = active.iter().copied().collect::<HashSet<_>>();
        let ordered = self
            .active_columns
            .iter()
            .copied()
            .filter(|column| active_set.contains(column))
            .collect::<Vec<_>>();
        if ordered.len() != active_set.len() {
            return Err(WorkingCacheError::InvalidBlock(
                "active checkpoint contains an unknown global column".into(),
            ));
        }
        let generation = self.generation + 1;
        let temporary = self
            .workspace
            .join(format!(".checkpoint_{generation}.tmp.h5"));
        let file = self.prepare_checkpoint(&temporary, &ordered)?;
        for family in FAMILIES {
            if is_z(family) && !self.has_z {
                continue;
            }
            let output_real = file
                .dataset(&format!("working/{}/real", family_name(family)))
                .map_err(backend)?;
            let output_imag = file
                .dataset(&format!("working/{}/imag", family_name(family)))
                .map_err(backend)?;
            let mut output_column = 0;
            let blocks = self.active_columns.len().div_ceil(self.block_columns);
            for block_id in 0..blocks {
                let block = <Self as SketchBlockStore<Complex64>>::load_block(
                    self,
                    BlockKey {
                        family,
                        block: block_id,
                    },
                )?;
                let keep = block
                    .global_columns
                    .iter()
                    .enumerate()
                    .filter(|(_, column)| active_set.contains(column))
                    .map(|(local, _)| local)
                    .collect::<Vec<_>>();
                if keep.is_empty() {
                    continue;
                }
                let mut real = Vec::with_capacity(self.rows * keep.len());
                let mut imag = Vec::with_capacity(self.rows * keep.len());
                for row in 0..self.rows {
                    for &column in &keep {
                        let value = block.values[row * block.global_columns.len() + column];
                        real.push(value.re);
                        imag.push(value.im);
                    }
                }
                let real =
                    Array2::from_shape_vec((self.rows, keep.len()), real).map_err(backend)?;
                let imag =
                    Array2::from_shape_vec((self.rows, keep.len()), imag).map_err(backend)?;
                output_real
                    .write_slice(&real, s![.., output_column..output_column + keep.len()])
                    .map_err(backend)?;
                output_imag
                    .write_slice(&imag, s![.., output_column..output_column + keep.len()])
                    .map_err(backend)?;
                output_column += keep.len();
            }
            debug_assert_eq!(output_column, ordered.len());
        }
        drop(file);
        let published = self.checkpoint_file(level, generation);
        fs::rename(&temporary, &published).map_err(backend)?;
        self.current = File::open(&published).map_err(backend)?;
        self.current_path = published;
        self.active_columns = ordered;
        self.current_is_raw = false;
        self.extension = None;
        self.generation = generation;
        self.reset_overlay()?;
        self.prune_checkpoints(self.checkpoint_retention)?;
        Ok(generation)
    }
}

impl SketchBlockStore<f64> for Hdf5WorkingStore {
    fn load_block(&mut self, key: BlockKey) -> Result<SketchBlock<f64>, WorkingCacheError> {
        self.read_real(key)
    }
    fn store_block(
        &mut self,
        key: BlockKey,
        block: &SketchBlock<f64>,
    ) -> Result<(), WorkingCacheError> {
        self.write_real_block(key, block)
    }
    fn compact_level(&mut self, level: usize, active: &[usize]) -> Result<u64, WorkingCacheError> {
        self.compact_real(level, active)
    }
}

impl SketchBlockStore<Complex64> for Hdf5WorkingStore {
    fn load_block(&mut self, key: BlockKey) -> Result<SketchBlock<Complex64>, WorkingCacheError> {
        self.read_complex(key)
    }
    fn store_block(
        &mut self,
        key: BlockKey,
        block: &SketchBlock<Complex64>,
    ) -> Result<(), WorkingCacheError> {
        self.write_complex_block(key, block)
    }
    fn compact_level(&mut self, level: usize, active: &[usize]) -> Result<u64, WorkingCacheError> {
        self.compact_complex(level, active)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        working_cache::LruSketchCache, GeneratorSpec, TestDistribution, TestFamily,
        TestMatrixRecipe, FORMAT_VERSION,
    };
    use hdf5::types::VarLenUnicode;
    use std::{collections::BTreeMap, str::FromStr};

    fn raw_cache(path: &Path) -> Vec<f64> {
        let file = File::create(path).unwrap();
        file.create_group("sketches").unwrap();
        let y = file.create_group("sketches/y").unwrap();
        let values = (0..18).map(|value| value as f64).collect::<Vec<_>>();
        let array = Array2::from_shape_vec((3, 6), values.clone()).unwrap();
        y.new_dataset_builder()
            .with_data(&array)
            .create("real")
            .unwrap();
        let metadata = SampleCacheMetadata {
            format_version: FORMAT_VERSION,
            scalar_kind: ScalarKind::Real64,
            operator_dimension: 6,
            y_test: TestMatrixRecipe {
                rows: 3,
                columns: 6,
                generator: GeneratorSpec::new(17, TestFamily::Y, TestDistribution::Gaussian),
            },
            z_test: None,
            z_mode: None,
            operator_fingerprint: [1; 32],
            annotations: BTreeMap::new(),
        };
        file.new_attr::<VarLenUnicode>()
            .create("cache_kind")
            .unwrap()
            .write_scalar(&VarLenUnicode::from_str("rsrs_sketch_cache").unwrap())
            .unwrap();
        file.new_attr::<VarLenUnicode>()
            .create("metadata_json")
            .unwrap()
            .write_scalar(
                &VarLenUnicode::from_str(&serde_json::to_string(&metadata).unwrap()).unwrap(),
            )
            .unwrap();
        file.new_attr::<u64>()
            .create("committed_rows")
            .unwrap()
            .write_scalar(&3)
            .unwrap();
        values
    }

    #[test]
    fn resumed_generation_survives_retention() {
        let directory = tempfile::tempdir().unwrap();
        let raw = directory.path().join("raw.h5");
        raw_cache(&raw);
        let work = directory.path().join("run");
        let store = Hdf5WorkingStore::create(&raw, &work, 3, 2).unwrap();
        let mut cache = LruSketchCache::<f64, _>::new(store, 8192);
        for level in [6, 5, 4] {
            cache.finish_level(level, &[1, 2, 5]).unwrap();
        }
        let saved = cache.store().current_path().to_owned();
        drop(cache);
        let store = Hdf5WorkingStore::open_checkpoint(&raw, &work, saved, 3, 2).unwrap();
        let mut resumed = LruSketchCache::<f64, _>::new(store, 8192);
        resumed.finish_level(3, &[1, 5]).unwrap();
        resumed.store().prune_checkpoints(Some(1)).unwrap();
        assert_eq!(resumed.store().generation(), 4);
        assert!(resumed.store().current_path().is_file());
    }

    #[test]
    fn hdf5_overlay_preserves_raw_cache_and_publishes_compact_checkpoint() {
        let directory = tempfile::tempdir().unwrap();
        let raw_path = directory.path().join("raw.h5");
        let original = raw_cache(&raw_path);
        let store =
            Hdf5WorkingStore::create(&raw_path, directory.path().join("run"), 3, 2).unwrap();
        let one_block_bytes = 3 * 2 * std::mem::size_of::<f64>() + 2 * std::mem::size_of::<usize>();
        let mut cache = LruSketchCache::<f64, _>::new(store, one_block_bytes);
        let first = BlockKey {
            family: WorkingFamily::YSketch,
            block: 0,
        };
        let second = BlockKey {
            family: WorkingFamily::YSketch,
            block: 1,
        };
        cache
            .with_block_mut(first, |block| block.values[0] = 100.0)
            .unwrap();
        cache.with_block(second, |_| ()).unwrap();
        assert_eq!(
            File::open(&raw_path)
                .unwrap()
                .dataset("sketches/y/real")
                .unwrap()
                .read_2d::<f64>()
                .unwrap()
                .into_raw_vec(),
            original
        );

        cache.finish_level(4, &[1, 2, 5]).unwrap();
        assert_eq!(cache.resident_bytes(), 0);
        let checkpoint = File::open(cache.store().current_path()).unwrap();
        assert_eq!(
            checkpoint
                .dataset("global_columns")
                .unwrap()
                .read_1d::<u64>()
                .unwrap()
                .to_vec(),
            vec![1, 2, 5]
        );
        let compact = checkpoint
            .dataset("working/y_sketch/real")
            .unwrap()
            .read_2d::<f64>()
            .unwrap();
        assert_eq!(compact.shape(), &[3, 3]);
        // Column zero was modified, but it was not retained. The selected
        // columns therefore match the immutable raw source exactly.
        assert_eq!(
            compact.into_raw_vec(),
            vec![1.0, 2.0, 5.0, 7.0, 8.0, 11.0, 13.0, 14.0, 17.0]
        );
        let expected_test =
            generate_real_indexed(&cache.store().metadata.y_test.generator, 0..3, [1, 2, 5], 6)
                .unwrap();
        assert_eq!(
            checkpoint
                .dataset("working/y_test/real")
                .unwrap()
                .read_2d::<f64>()
                .unwrap()
                .into_raw_vec(),
            expected_test
        );
    }
}
