//! Durable immutable factor payloads, published through a small atomic manifest.
use bincode::Options;
use serde::{de::DeserializeOwned, Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    fs, io,
    io::{Read, Write},
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
};

const FORMAT: &str = "rsrs-factor-segments-v1";
static TEMPORARY_ID: AtomicU64 = AtomicU64::new(0);

#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct Segment {
    name: String,
    sha256: String,
    bytes: u64,
    cycles: usize,
    diagonal: usize,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct Manifest {
    // Keep the format marker first so legacy JSON snapshots can be recognized
    // without parsing their potentially very large numerical payload twice.
    format: String,
    version: u32,
    pub dimension: usize,
    scalar: String,
    endianness: String,
    layout: String,
    pub active_indices: Vec<usize>,
    pub cycles: usize,
    pub diagonal: usize,
    segments: Vec<Segment>,
}

#[derive(Clone, Debug, Default)]
pub(crate) struct State {
    directory: PathBuf,
    pub cycles: usize,
    pub diagonal: usize,
    segments: Vec<Segment>,
}

fn invalid(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message.into())
}

fn options() -> impl Options {
    bincode::DefaultOptions::new()
        .with_fixint_encoding()
        .with_little_endian()
}

pub(crate) fn atomic_write(
    path: &Path,
    write: impl FnOnce(&mut fs::File) -> io::Result<()>,
) -> io::Result<()> {
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    fs::create_dir_all(parent)?;
    let temporary = parent.join(format!(
        ".rsrs-{}-{}.tmp",
        std::process::id(),
        TEMPORARY_ID.fetch_add(1, Ordering::Relaxed)
    ));
    let result = (|| {
        let mut file = fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&temporary)?;
        write(&mut file)?;
        file.sync_all()?;
        fs::rename(&temporary, path)?;
        #[cfg(unix)]
        fs::File::open(parent)?.sync_all()?;
        Ok(())
    })();
    if result.is_err() {
        let _ = fs::remove_file(&temporary);
    }
    result
}

fn digest(path: &Path) -> io::Result<(String, u64)> {
    let mut file = fs::File::open(path)?;
    let mut hash = Sha256::new();
    let mut buffer = [0u8; 65536];
    let mut bytes = 0;
    loop {
        let n = file.read(&mut buffer)?;
        if n == 0 {
            break;
        }
        hash.update(&buffer[..n]);
        bytes += n as u64;
    }
    Ok((format!("{:x}", hash.finalize()), bytes))
}

pub(crate) fn is_segmented(path: &Path) -> io::Result<bool> {
    let mut bytes = [0u8; 128];
    let n = fs::File::open(path)?.read(&mut bytes)?;
    Ok(String::from_utf8_lossy(&bytes[..n]).contains(FORMAT))
}

impl State {
    pub fn prepare(&mut self, path: &Path) -> io::Result<()> {
        let parent = path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        fs::create_dir_all(parent)?;
        let directory = fs::canonicalize(parent)?.join("factor-segments");
        if self.directory != directory {
            *self = Self {
                directory,
                ..Self::default()
            };
        }
        fs::create_dir_all(&self.directory)?;
        Ok(())
    }

    pub fn write<T: Serialize>(
        &mut self,
        path: &Path,
        dimension: usize,
        scalar: &str,
        active: &[usize],
        cycles: usize,
        diagonal: usize,
        suffix: &T,
    ) -> io::Result<()> {
        if cycles < self.cycles || diagonal < self.diagonal {
            return Err(invalid("factor segment counts moved backwards"));
        }
        let mut next = self.clone();
        if cycles != self.cycles || diagonal != self.diagonal || self.segments.is_empty() {
            let staged = self.directory.join(format!(
                "stage-{}-{}.bin",
                std::process::id(),
                TEMPORARY_ID.fetch_add(1, Ordering::Relaxed)
            ));
            atomic_write(&staged, |file| {
                let mut writer = io::BufWriter::new(file);
                options()
                    .serialize_into(&mut writer, suffix)
                    .map_err(|e| invalid(e.to_string()))?;
                writer.flush()
            })?;
            let (sha256, bytes) = digest(&staged)?;
            let name = format!("{sha256}.bin");
            let destination = self.directory.join(&name);
            if destination.exists() {
                if digest(&destination)? != (sha256.clone(), bytes) {
                    return Err(invalid("existing immutable factor segment is corrupt"));
                }
                fs::remove_file(&staged)?;
            } else {
                fs::rename(&staged, &destination)?;
                #[cfg(unix)]
                fs::File::open(&self.directory)?.sync_all()?;
            }
            next.segments.push(Segment {
                name,
                sha256,
                bytes,
                cycles: cycles - self.cycles,
                diagonal: diagonal - self.diagonal,
            });
        }
        next.cycles = cycles;
        next.diagonal = diagonal;
        let manifest = Manifest {
            format: FORMAT.into(),
            version: 1,
            dimension,
            scalar: scalar.into(),
            endianness: "little".into(),
            layout: "column-major".into(),
            active_indices: active.to_vec(),
            cycles,
            diagonal,
            segments: next.segments.clone(),
        };
        atomic_write(path, |file| {
            let mut writer = io::BufWriter::new(file);
            serde_json::to_writer(&mut writer, &manifest)?;
            writer.flush()
        })?;
        // Advance only after the manifest commit succeeded. An interruption
        // can leave an unreferenced segment, never a partial committed factor.
        *self = next;
        Ok(())
    }

    pub fn read<T: DeserializeOwned>(
        path: &Path,
        scalar: &str,
        mut accept: impl FnMut(T, usize, usize) -> io::Result<()>,
    ) -> io::Result<(Self, Manifest)> {
        let manifest: Manifest = serde_json::from_reader(io::BufReader::new(fs::File::open(path)?))
            .map_err(|e| invalid(e.to_string()))?;
        if manifest.format != FORMAT
            || manifest.version != 1
            || manifest.scalar != scalar
            || manifest.endianness != "little"
            || manifest.layout != "column-major"
        {
            return Err(invalid("unsupported factor segment format or scalar type"));
        }
        if manifest
            .active_indices
            .iter()
            .any(|&i| i >= manifest.dimension)
        {
            return Err(invalid("factor manifest has an invalid active index"));
        }
        let parent = path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        let mut state = Self {
            directory: fs::canonicalize(parent)?.join("factor-segments"),
            ..Self::default()
        };
        let mut cycles = 0usize;
        let mut diagonal = 0usize;
        for segment in &manifest.segments {
            // Payload paths are fixed children, never absolute paths or links
            // selected by a relative parent traversal in the manifest.
            if segment.name != format!("{}.bin", segment.sha256)
                || segment.sha256.len() != 64
                || !segment.sha256.bytes().all(|b| b.is_ascii_hexdigit())
            {
                return Err(invalid("invalid factor segment filename"));
            }
            let payload = state.directory.join(&segment.name);
            if fs::symlink_metadata(&payload)?.file_type().is_symlink() {
                return Err(invalid("factor segment must not be a symbolic link"));
            }
            if digest(&payload)? != (segment.sha256.clone(), segment.bytes) {
                return Err(invalid(format!(
                    "factor segment checksum mismatch: {}",
                    segment.name
                )));
            }
            let reader = io::BufReader::new(fs::File::open(payload)?);
            let value = options()
                .with_limit(segment.bytes)
                .deserialize_from(reader)
                .map_err(|e| invalid(e.to_string()))?;
            accept(value, segment.cycles, segment.diagonal)?;
            cycles = cycles
                .checked_add(segment.cycles)
                .ok_or_else(|| invalid("cycle count overflow"))?;
            diagonal = diagonal
                .checked_add(segment.diagonal)
                .ok_or_else(|| invalid("diagonal count overflow"))?;
        }
        if cycles != manifest.cycles || diagonal != manifest.diagonal {
            return Err(invalid("factor segment counts do not match the manifest"));
        }
        state.cycles = cycles;
        state.diagonal = diagonal;
        state.segments = manifest.segments.clone();
        Ok((state, manifest))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn immutable_segments_append_and_detect_corruption() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("factor.json");
        let mut state = State::default();
        state.prepare(&path).unwrap();
        state
            .write(
                &path,
                4,
                "f64",
                &[0, 1],
                1,
                0,
                &vec![0.40925716288050773f64],
            )
            .unwrap();
        let first = fs::read(state.directory.join(&state.segments[0].name)).unwrap();
        state
            .write(&path, 4, "f64", &[1], 2, 0, &vec![-0.15409122646343953f64])
            .unwrap();
        assert_eq!(
            fs::read(state.directory.join(&state.segments[0].name)).unwrap(),
            first
        );
        let mut restored = Vec::new();
        State::read::<Vec<f64>>(&path, "f64", |mut p, _, _| {
            restored.append(&mut p);
            Ok(())
        })
        .unwrap();
        assert_eq!(restored[0].to_bits(), 0.40925716288050773f64.to_bits());
        fs::write(state.directory.join(&state.segments[1].name), b"corrupt").unwrap();
        assert!(State::read::<Vec<f64>>(&path, "f64", |_, _, _| Ok(())).is_err());
    }

    #[test]
    fn uncommitted_orphan_and_partial_manifest_do_not_change_checkpoint() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("factor.json");
        let mut state = State::default();
        state.prepare(&path).unwrap();
        state
            .write(&path, 2, "f64", &[0], 1, 0, &vec![1f64])
            .unwrap();
        fs::write(state.directory.join("uncommitted.bin"), b"not committed").unwrap();
        fs::write(dir.path().join("factor.json.tmp"), b"{partial").unwrap();
        let (_, manifest) = State::read::<Vec<f64>>(&path, "f64", |_, _, _| Ok(())).unwrap();
        assert_eq!(manifest.cycles, 1);
        assert!(State::read::<Vec<f32>>(&path, "f32", |_, _, _| Ok(())).is_err());
    }

    #[test]
    fn failed_manifest_publication_preserves_committed_state() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("factor.json");
        let mut state = State::default();
        state.prepare(&path).unwrap();
        state
            .write(&path, 2, "f64", &[0], 1, 0, &vec![1f64])
            .unwrap();
        let committed = fs::read(&path).unwrap();
        let blocked = dir.path().join("blocked.json");
        fs::create_dir(&blocked).unwrap();
        assert!(state
            .write(&blocked, 2, "f64", &[], 2, 0, &vec![2f64])
            .is_err());
        assert_eq!(state.cycles, 1);
        assert_eq!(fs::read(&path).unwrap(), committed);
        let mut values = Vec::new();
        State::read::<Vec<f64>>(&path, "f64", |mut p, _, _| {
            values.append(&mut p);
            Ok(())
        })
        .unwrap();
        assert_eq!(values, vec![1.]);
        state
            .write(&path, 2, "f64", &[], 2, 0, &vec![2f64])
            .unwrap();
        let mut values = Vec::new();
        State::read::<Vec<f64>>(&path, "f64", |mut p, _, _| {
            values.append(&mut p);
            Ok(())
        })
        .unwrap();
        assert_eq!(values, vec![1., 2.]);
    }
}
