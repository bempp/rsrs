//! Checkpoint and sample-request contracts for resumable RSRS runs.
//!
//! This module deliberately contains only the durable control state.  Matrix
//! payloads remain in the sample workspace (for example the HDF5 working
//! cache) and are published before the JSON checkpoint is atomically renamed.
//! The existing one-shot factorization path is unaffected until a caller opts
//! into the streaming driver.

use serde::{de::DeserializeOwned, Deserialize, Serialize};
use std::{
    fs, io,
    io::{BufReader, BufWriter, Write},
    path::{Path, PathBuf},
};

pub const STREAMING_CHECKPOINT_VERSION: u32 = 1;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SampleRequest {
    /// Number of new Y rows required by the current active workspace.
    pub y_rows: usize,
    /// Number of new Z rows required by the current active workspace.
    pub z_rows: usize,
    /// Global columns for which Python should generate tests.  Empty means
    /// the provider may use the complete active set recorded in the checkpoint.
    #[serde(default)]
    pub active_columns: Vec<usize>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct StreamingCheckpoint {
    pub schema_version: u32,
    pub case_fingerprint: String,
    pub dimension: usize,
    pub completed_level: usize,
    /// Zero-based index into the execution plan for the next level.
    /// completed_level is a tree depth, which decreases as this index increases.
    #[serde(default)]
    pub next_level: usize,
    pub active_columns: Vec<usize>,
    pub available_y_rows: usize,
    pub available_z_rows: usize,
    pub consumed_y_rows: usize,
    pub consumed_z_rows: usize,
    pub sampling_seconds: f64,
    pub factorization_seconds: f64,
    pub checkpoint_seconds: f64,
    /// Resident and high-water process memory observed at this checkpoint.
    #[serde(default)]
    pub resident_memory_bytes: u64,
    #[serde(default)]
    pub peak_resident_memory_bytes: u64,
    /// Relative path or URI of the immutable/raw sample source.
    #[serde(default)]
    pub sample_source: Option<String>,
    /// Relative path of the mutable transformed workspace containing payloads.
    #[serde(default)]
    pub workspace: Option<String>,
    /// Relative path of the factor snapshot corresponding to `completed_level`.
    #[serde(default)]
    pub factor_snapshot: Option<String>,
    /// Generation identifier of the compacted workspace paired with the
    /// factor snapshot. This prevents mixing states from different levels.
    #[serde(default)]
    pub workspace_generation: Option<u64>,
}

impl StreamingCheckpoint {
    pub fn new(dimension: usize, case_fingerprint: impl Into<String>) -> Self {
        Self {
            schema_version: STREAMING_CHECKPOINT_VERSION,
            case_fingerprint: case_fingerprint.into(),
            dimension,
            ..Self::default()
        }
    }

    pub fn validate(&self) -> io::Result<()> {
        if self.schema_version != STREAMING_CHECKPOINT_VERSION {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "unsupported RSRS streaming checkpoint version {}",
                    self.schema_version
                ),
            ));
        }
        if self
            .active_columns
            .iter()
            .any(|&column| column >= self.dimension)
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "checkpoint active column is outside the operator dimension",
            ));
        }
        Ok(())
    }
}

/// Atomically publishes a checkpoint next to the transformed workspace.
pub struct CheckpointStore {
    path: PathBuf,
}

impl CheckpointStore {
    pub fn new(path: impl AsRef<Path>) -> Self {
        Self {
            path: path.as_ref().to_path_buf(),
        }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn write(&self, checkpoint: &StreamingCheckpoint) -> io::Result<()> {
        checkpoint.validate()?;
        self.write_payload(checkpoint)
    }

    /// Atomically write an arbitrary serde payload next to the workspace.
    /// Factor snapshots use this same path so a checkpoint never exposes a
    /// partially-written factor collection.
    pub fn write_payload<T: Serialize>(&self, payload: &T) -> io::Result<()> {
        if let Some(parent) = self.path.parent() {
            fs::create_dir_all(parent)?;
        }
        let temporary = self.path.with_extension("json.tmp");
        {
            let mut writer = BufWriter::new(fs::File::create(&temporary)?);
            serde_json::to_writer(&mut writer, payload)?;
            writer.flush()?;
        }
        fs::rename(temporary, &self.path)
    }

    pub fn read(&self) -> io::Result<StreamingCheckpoint> {
        let checkpoint: StreamingCheckpoint = self.read_payload()?;
        checkpoint.validate()?;
        Ok(checkpoint)
    }

    pub fn read_payload<T: DeserializeOwned>(&self) -> io::Result<T> {
        let reader = BufReader::new(fs::File::open(&self.path)?);
        serde_json::from_reader(reader)
            .map_err(|error| io::Error::new(io::ErrorKind::InvalidData, error))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn snapshot_coefficients_round_trip_bit_for_bit() {
        let directory = tempfile::tempdir().unwrap();
        let store = CheckpointStore::new(directory.path().join("coefficients.json"));
        let coefficients = [0.40925716288050773_f64, -0.15409122646343953_f64];
        store.write_payload(&coefficients).unwrap();
        let restored: [f64; 2] = store.read_payload().unwrap();
        assert_eq!(coefficients.map(f64::to_bits), restored.map(f64::to_bits));
    }

    #[test]
    fn checkpoint_round_trip_is_atomic_and_validated() {
        let directory = tempfile::tempdir().unwrap();
        let store = CheckpointStore::new(directory.path().join("checkpoint.json"));
        let mut checkpoint = StreamingCheckpoint::new(10, "case");
        checkpoint.completed_level = 3;
        checkpoint.next_level = 1;
        checkpoint.active_columns = vec![0, 4, 9];
        checkpoint.available_y_rows = 20;
        checkpoint.available_z_rows = 20;
        checkpoint.factor_snapshot = Some("case.level3.factor.json".to_string());
        checkpoint.workspace_generation = Some(7);
        store.write(&checkpoint).unwrap();
        let restored = store.read().unwrap();
        assert_eq!(restored.completed_level, 3);
        assert_eq!(restored.next_level, 1);
        assert_eq!(
            restored.factor_snapshot.as_deref(),
            Some("case.level3.factor.json")
        );
        assert_eq!(restored.workspace_generation, Some(7));
        assert!(!store.path().with_extension("json.tmp").exists());
    }

    #[test]
    fn invalid_active_column_is_rejected() {
        let mut checkpoint = StreamingCheckpoint::new(3, "case");
        checkpoint.active_columns = vec![3];
        assert!(checkpoint.validate().is_err());
    }
}
