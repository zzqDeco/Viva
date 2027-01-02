//! Pure-Rust Git `PACK` v2 Binary Packfile Engine (matching `source-pack.js`).
//!
//! Implements:
//! - Exact pure-Rust FIPS 180-4 SHA-1 (`sha1_digest`, `sha1_hex`, `git_object_id`)
//! - Git `PACK` version 2 binary writer (`write_git_pack`) and reader (`read_git_pack`):
//!   - 4-byte magic `b"PACK"`
//!   - 4-byte big-endian version (`2`)
//!   - 4-byte big-endian object count
//!   - Git variable-length type+size header (`OBJ_COMMIT = 1`, `OBJ_TREE = 2`, `OBJ_BLOB = 3`,
//!     `OBJ_TAG = 4`)
//!   - `flate2` zlib-compressed object payloads with exact `Decompress::total_in()` framing
//!   - 20-byte FIPS 180-4 SHA-1 pack checksum trailer verified on every read
//! - Content-addressed project bundle export & import (`pack_project_files`,
//!   `unpack_project_files`, and `ProjectWorkspace` `.pack` methods).

use anyhow::{Context, Result, bail};
use flate2::{Compression, Decompress, FlushDecompress, Status, write::ZlibEncoder};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};
use std::io::Write;
use std::path::Path;

const PACK_MAGIC: &[u8; 4] = b"PACK";
const PACK_VERSION: u32 = 2;
const PACK_MANIFEST_FORMAT: &str = "viva-git-pack-v2";
const MAX_OBJECT_BYTES: u64 = 256 * 1024 * 1024;

/// Standard Git packfile object type tags.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum GitObjectType {
    Commit = 1,
    Tree = 2,
    Blob = 3,
    Tag = 4,
}

impl GitObjectType {
    pub fn as_git_str(self) -> &'static str {
        match self {
            Self::Commit => "commit",
            Self::Tree => "tree",
            Self::Blob => "blob",
            Self::Tag => "tag",
        }
    }

    pub fn from_type_code(code: u8) -> Result<Self> {
        match code {
            1 => Ok(Self::Commit),
            2 => Ok(Self::Tree),
            3 => Ok(Self::Blob),
            4 => Ok(Self::Tag),
            other => bail!("Unsupported Git PACK object type code {other}"),
        }
    }
}

/// One uncompressed object stored inside a Git `PACK` v2 bundle.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GitPackObject {
    pub obj_type: GitObjectType,
    pub data: Vec<u8>,
}

impl GitPackObject {
    pub fn blob(data: impl Into<Vec<u8>>) -> Self {
        Self {
            obj_type: GitObjectType::Blob,
            data: data.into(),
        }
    }

    /// Computes the canonical Git SHA-1 object ID (`sha1("<type> <len>\0" || data)`).
    pub fn oid(&self) -> [u8; 20] {
        git_object_id(self.obj_type, &self.data)
    }

    pub fn oid_hex(&self) -> String {
        hex::encode(self.oid())
    }
}

/// Decoded and cryptographically verified Git `PACK` v2 bundle.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GitPackBundle {
    pub version: u32,
    pub objects: Vec<GitPackObject>,
    pub checksum: [u8; 20],
}

impl GitPackBundle {
    pub fn checksum_hex(&self) -> String {
        hex::encode(self.checksum)
    }
}

/// Entry inside the JSON index blob of a Viva `.pack` project snapshot bundle.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PackManifestEntry {
    pub path: String,
    pub oid: String,
    pub size: usize,
}

/// Index manifest stored as the first `OBJ_BLOB` inside a workspace `.pack` bundle.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PackManifestIndex {
    pub format: String,
    pub message: String,
    pub timestamp_unix: u64,
    pub files: Vec<PackManifestEntry>,
}

/// Summary returned when exporting a workspace `.pack` bundle.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GitPackSummary {
    pub pack_checksum_sha1: String,
    pub object_count: usize,
    pub file_count: usize,
    pub pack_bytes: usize,
}

/// Summary returned when importing a workspace `.pack` bundle.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GitPackImportReport {
    pub pack_checksum_sha1: String,
    pub message: String,
    pub restored_files: Vec<String>,
    pub object_count: usize,
}

/// Unpacked project snapshot returned by [`unpack_project_files`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UnpackedProjectBundle {
    pub pack_checksum_sha1: String,
    pub manifest: PackManifestIndex,
    pub files: BTreeMap<String, Vec<u8>>,
    pub object_count: usize,
}

// ===========================================================================
// Pure-Rust FIPS 180-4 SHA-1 Implementation
// ===========================================================================

/// Incremental FIPS 180-4 SHA-1 hasher.
#[derive(Debug, Clone)]
pub struct Sha1Hasher {
    state: [u32; 5],
    buffer: [u8; 64],
    buf_len: usize,
    total_bytes: u64,
}

impl Default for Sha1Hasher {
    fn default() -> Self {
        Self::new()
    }
}

impl Sha1Hasher {
    pub fn new() -> Self {
        Self {
            state: [0x67452301, 0xEFCDAB89, 0x98BADCFE, 0x10325476, 0xC3D2E1F0],
            buffer: [0u8; 64],
            buf_len: 0,
            total_bytes: 0,
        }
    }

    pub fn update(&mut self, mut input: &[u8]) {
        self.total_bytes = self.total_bytes.wrapping_add(input.len() as u64);

        if self.buf_len > 0 {
            let take = (64 - self.buf_len).min(input.len());
            self.buffer[self.buf_len..self.buf_len + take].copy_from_slice(&input[..take]);
            self.buf_len += take;
            input = &input[take..];
            if self.buf_len == 64 {
                let block = self.buffer;
                self.compress(&block);
                self.buf_len = 0;
            }
        }

        while input.len() >= 64 {
            let mut block = [0u8; 64];
            block.copy_from_slice(&input[..64]);
            self.compress(&block);
            input = &input[64..];
        }

        if !input.is_empty() {
            self.buffer[..input.len()].copy_from_slice(input);
            self.buf_len = input.len();
        }
    }

    pub fn finalize(mut self) -> [u8; 20] {
        let bit_len = self.total_bytes.wrapping_mul(8);
        self.buffer[self.buf_len] = 0x80;
        self.buf_len += 1;

        if self.buf_len > 56 {
            self.buffer[self.buf_len..64].fill(0);
            let block = self.buffer;
            self.compress(&block);
            self.buf_len = 0;
        }

        self.buffer[self.buf_len..56].fill(0);
        self.buffer[56..64].copy_from_slice(&bit_len.to_be_bytes());
        let block = self.buffer;
        self.compress(&block);

        let mut out = [0u8; 20];
        for (chunk, &word) in out.as_chunks_mut::<4>().0.iter_mut().zip(self.state.iter()) {
            chunk.copy_from_slice(&word.to_be_bytes());
        }
        out
    }

    fn compress(&mut self, block: &[u8; 64]) {
        let mut w = [0u32; 80];
        for (i, chunk) in block.as_chunks::<4>().0.iter().enumerate() {
            w[i] = u32::from_be_bytes(*chunk);
        }
        for t in 16..80 {
            w[t] = (w[t - 3] ^ w[t - 8] ^ w[t - 14] ^ w[t - 16]).rotate_left(1);
        }

        let mut a = self.state[0];
        let mut b = self.state[1];
        let mut c = self.state[2];
        let mut d = self.state[3];
        let mut e = self.state[4];

        for (t, &wt) in w.iter().enumerate() {
            let (f, k) = match t {
                0..=19 => ((b & c) | ((!b) & d), 0x5A827999_u32),
                20..=39 => (b ^ c ^ d, 0x6ED9EBA1_u32),
                40..=59 => ((b & c) | (b & d) | (c & d), 0x8F1BBCDC_u32),
                _ => (b ^ c ^ d, 0xCA62C1D6_u32),
            };
            let temp = a
                .rotate_left(5)
                .wrapping_add(f)
                .wrapping_add(e)
                .wrapping_add(k)
                .wrapping_add(wt);
            e = d;
            d = c;
            c = b.rotate_left(30);
            b = a;
            a = temp;
        }

        self.state[0] = self.state[0].wrapping_add(a);
        self.state[1] = self.state[1].wrapping_add(b);
        self.state[2] = self.state[2].wrapping_add(c);
        self.state[3] = self.state[3].wrapping_add(d);
        self.state[4] = self.state[4].wrapping_add(e);
    }
}

/// Computes the exact 20-byte FIPS 180-4 SHA-1 digest of `data`.
pub fn sha1_digest(data: &[u8]) -> [u8; 20] {
    let mut h = Sha1Hasher::new();
    h.update(data);
    h.finalize()
}

/// Computes the lowercase 40-character hex FIPS 180-4 SHA-1 digest of `data`.
pub fn sha1_hex(data: &[u8]) -> String {
    hex::encode(sha1_digest(data))
}

/// Computes the canonical Git object SHA-1 OID (`sha1("<type> <len>\0" || payload)`).
pub fn git_object_id(obj_type: GitObjectType, payload: &[u8]) -> [u8; 20] {
    let mut h = Sha1Hasher::new();
    let header = format!("{} {}\0", obj_type.as_git_str(), payload.len());
    h.update(header.as_bytes());
    h.update(payload);
    h.finalize()
}

// ===========================================================================
// Git PACK v2 Binary Writer & Reader
// ===========================================================================

/// Writes a valid Git `PACK` version 2 binary packfile with zlib-compressed objects and a trailing
/// 20-byte FIPS 180-4 SHA-1 pack checksum.
pub fn write_git_pack(objects: &[GitPackObject]) -> Result<Vec<u8>> {
    let obj_count =
        u32::try_from(objects.len()).context("Git PACK object count exceeds u32::MAX")?;

    let mut pack = Vec::with_capacity(12 + objects.len() * 64 + 20);
    pack.extend_from_slice(PACK_MAGIC);
    pack.extend_from_slice(&PACK_VERSION.to_be_bytes());
    pack.extend_from_slice(&obj_count.to_be_bytes());

    for obj in objects {
        encode_object_header(obj.obj_type, obj.data.len() as u64, &mut pack);
        let mut encoder = ZlibEncoder::new(Vec::new(), Compression::default());
        encoder.write_all(&obj.data)?;
        let compressed = encoder.finish()?;
        pack.extend_from_slice(&compressed);
    }

    let checksum = sha1_digest(&pack);
    pack.extend_from_slice(&checksum);
    Ok(pack)
}

/// Reads and cryptographically verifies a Git `PACK` version 2 binary packfile.
///
/// Validates:
/// - Minimum length (12-byte header + 20-byte SHA-1 trailer)
/// - Magic `b"PACK"` and version `2`
/// - Exact 20-byte FIPS 180-4 SHA-1 pack checksum trailer
/// - Variable-length type+size header for every object
/// - Exact zlib decompression length & framing with no trailing garbage before the trailer
pub fn read_git_pack(bytes: &[u8]) -> Result<GitPackBundle> {
    if bytes.len() < 32 {
        bail!(
            "Invalid Git PACK file: length {} is smaller than 32-byte header+trailer minimum",
            bytes.len()
        );
    }
    if &bytes[0..4] != PACK_MAGIC {
        bail!("Invalid Git PACK header magic (expected 'PACK')");
    }
    let version = u32::from_be_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
    if version != PACK_VERSION {
        bail!("Unsupported Git PACK version {version}, expected {PACK_VERSION}");
    }
    let obj_count = u32::from_be_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;

    let payload_end = bytes.len() - 20;
    let mut expected_checksum = [0u8; 20];
    expected_checksum.copy_from_slice(&bytes[payload_end..]);
    let actual_checksum = sha1_digest(&bytes[..payload_end]);
    if actual_checksum != expected_checksum {
        bail!(
            "Git PACK SHA-1 checksum mismatch: expected {}, computed {}",
            hex::encode(expected_checksum),
            hex::encode(actual_checksum)
        );
    }

    let mut cursor = 12usize;
    let mut objects = Vec::with_capacity(obj_count.min(4096));

    for idx in 0..obj_count {
        let (obj_type, expected_size, header_len) =
            decode_object_header(&bytes[cursor..payload_end])
                .with_context(|| format!("Failed to decode Git PACK object #{idx} header"))?;
        cursor += header_len;

        if expected_size > MAX_OBJECT_BYTES {
            bail!(
                "Git PACK object #{idx} declared size {expected_size} exceeds safety limit {MAX_OBJECT_BYTES}"
            );
        }

        let (data, consumed_in) =
            decompress_zlib_object(&bytes[cursor..payload_end], expected_size as usize)
                .with_context(|| format!("Failed to decompress Git PACK object #{idx}"))?;
        cursor += consumed_in;

        objects.push(GitPackObject { obj_type, data });
    }

    if cursor != payload_end {
        bail!(
            "Git PACK trailing bytes mismatch: consumed {cursor} bytes before trailer at {payload_end}"
        );
    }

    Ok(GitPackBundle {
        version,
        objects,
        checksum: expected_checksum,
    })
}

fn encode_object_header(obj_type: GitObjectType, mut size: u64, out: &mut Vec<u8>) {
    let mut first = ((obj_type as u8) << 4) | ((size & 0x0F) as u8);
    size >>= 4;
    if size > 0 {
        first |= 0x80;
    }
    out.push(first);

    while size > 0 {
        let mut byte = (size & 0x7F) as u8;
        size >>= 7;
        if size > 0 {
            byte |= 0x80;
        }
        out.push(byte);
    }
}

fn decode_object_header(slice: &[u8]) -> Result<(GitObjectType, u64, usize)> {
    let Some(&first) = slice.first() else {
        bail!("Unexpected EOF while reading Git PACK object header");
    };
    let type_code = (first >> 4) & 0x07;
    let obj_type = GitObjectType::from_type_code(type_code)?;
    let mut size = u64::from(first & 0x0F);
    let mut shift = 4u32;
    let mut pos = 1usize;
    let mut has_more = (first & 0x80) != 0;

    while has_more {
        let Some(&b) = slice.get(pos) else {
            bail!("Unexpected EOF inside variable-length Git PACK object size header");
        };
        if shift >= 64 {
            bail!("Git PACK object size header overflow");
        }
        size |= u64::from(b & 0x7F) << shift;
        shift += 7;
        pos += 1;
        has_more = (b & 0x80) != 0;
    }

    Ok((obj_type, size, pos))
}

fn decompress_zlib_object(input: &[u8], expected_size: usize) -> Result<(Vec<u8>, usize)> {
    let mut decompressor = Decompress::new(true);
    let mut out = Vec::with_capacity(expected_size.min(1024 * 1024));
    let mut chunk = [0u8; 8192];

    loop {
        let in_before = decompressor.total_in() as usize;
        let out_before = decompressor.total_out() as usize;

        if in_before > input.len() {
            bail!("Zlib stream overran Git PACK payload boundary");
        }

        let status = decompressor
            .decompress(&input[in_before..], &mut chunk, FlushDecompress::None)
            .context("Corrupted zlib stream in Git PACK object")?;

        let produced = (decompressor.total_out() as usize).saturating_sub(out_before);
        if produced > 0 {
            if out.len() + produced > expected_size {
                bail!("Decompressed Git PACK object exceeds declared header size {expected_size}");
            }
            out.extend_from_slice(&chunk[..produced]);
        }

        match status {
            Status::StreamEnd => {
                if out.len() != expected_size {
                    bail!(
                        "Decompressed Git PACK object size {} does not match header size {expected_size}",
                        out.len()
                    );
                }
                return Ok((out, decompressor.total_in() as usize));
            }
            Status::Ok => {
                let consumed = (decompressor.total_in() as usize).saturating_sub(in_before);
                if consumed == 0 && produced == 0 {
                    bail!("Truncated zlib stream in Git PACK object");
                }
            }
            Status::BufError => {
                bail!("Truncated or invalid zlib stream in Git PACK object (BufError)");
            }
        }
    }
}

// ===========================================================================
// Project Bundle Pack / Unpack (OBJ_BLOB = 3, matching `source-pack.js`)
// ===========================================================================

/// Packs a deterministic map of relative project file paths -> bytes into a content-addressed
/// Git `PACK` v2 binary buffer using `OBJ_BLOB = 3` objects (index manifest blob + deduplicated
/// content blobs) with canonical epoch `timestamp_unix = 0` for byte-reproducible output.
pub fn pack_project_files(files: &BTreeMap<String, Vec<u8>>, message: &str) -> Result<Vec<u8>> {
    pack_project_files_with_timestamp(files, message, 0)
}

/// Packs a deterministic map of relative project file paths -> bytes into a content-addressed
/// Git `PACK` v2 binary buffer with an explicit `timestamp_unix` embedded in `PackManifestIndex`.
pub fn pack_project_files_with_timestamp(
    files: &BTreeMap<String, Vec<u8>>,
    message: &str,
    timestamp_unix: u64,
) -> Result<Vec<u8>> {
    Ok(pack_project_files_with_summary(files, message, timestamp_unix)?.0)
}

/// Packs `files` once and returns `(pack_bytes, GitPackSummary)` without decompressing the pack.
pub(crate) fn pack_project_files_with_summary(
    files: &BTreeMap<String, Vec<u8>>,
    message: &str,
    timestamp_unix: u64,
) -> Result<(Vec<u8>, GitPackSummary)> {
    let mut entries = Vec::with_capacity(files.len());
    let mut blob_objects: Vec<GitPackObject> = Vec::new();
    let mut seen_oids: HashMap<[u8; 20], usize> = HashMap::new();

    for (rel_path, content) in files {
        validate_pack_rel_path(rel_path)?;
        let oid = git_object_id(GitObjectType::Blob, content);
        let oid_hex = hex::encode(oid);
        entries.push(PackManifestEntry {
            path: rel_path.clone(),
            oid: oid_hex,
            size: content.len(),
        });
        if let std::collections::hash_map::Entry::Vacant(entry) = seen_oids.entry(oid) {
            entry.insert(blob_objects.len());
            blob_objects.push(GitPackObject::blob(content.clone()));
        }
    }

    let index = PackManifestIndex {
        format: PACK_MANIFEST_FORMAT.to_string(),
        message: message.to_string(),
        timestamp_unix,
        files: entries,
    };
    let index_bytes = serde_json::to_vec(&index)?;

    let mut all_objects = Vec::with_capacity(1 + blob_objects.len());
    all_objects.push(GitPackObject::blob(index_bytes));
    all_objects.extend(blob_objects);

    let object_count = all_objects.len();
    let file_count = files.len();
    let pack_bytes = write_git_pack(&all_objects)?;
    let pack_checksum_sha1 = hex::encode(&pack_bytes[pack_bytes.len() - 20..]);
    let summary = GitPackSummary {
        pack_checksum_sha1,
        object_count,
        file_count,
        pack_bytes: pack_bytes.len(),
    };
    Ok((pack_bytes, summary))
}

/// Unpacks and cryptographically verifies a project `.pack` bundle produced by
/// [`pack_project_files`] (verifying pack SHA-1 checksum, manifest format, safe relative paths,
/// and every file's Git blob SHA-1 OID + byte size).
pub fn unpack_project_files(pack_bytes: &[u8]) -> Result<UnpackedProjectBundle> {
    let bundle = read_git_pack(pack_bytes)?;
    let object_count = bundle.objects.len();
    let Some(first) = bundle.objects.first() else {
        bail!("Git PACK project bundle is empty (missing manifest blob)");
    };
    if first.obj_type != GitObjectType::Blob {
        bail!("Git PACK project bundle manifest object must be OBJ_BLOB");
    }

    let manifest: PackManifestIndex = serde_json::from_slice(&first.data)
        .context("Failed to parse Viva Git PACK manifest index blob")?;
    if manifest.format != PACK_MANIFEST_FORMAT {
        bail!(
            "Unsupported Git PACK manifest format '{}', expected '{PACK_MANIFEST_FORMAT}'",
            manifest.format
        );
    }

    let mut blobs_by_oid: HashMap<String, &[u8]> = HashMap::new();
    for obj in &bundle.objects[1..] {
        if obj.obj_type == GitObjectType::Blob {
            blobs_by_oid.insert(obj.oid_hex(), obj.data.as_slice());
        }
    }

    let mut files = BTreeMap::new();
    for entry in &manifest.files {
        validate_pack_rel_path(&entry.path)?;
        let Some(&payload) = blobs_by_oid.get(&entry.oid) else {
            bail!(
                "Git PACK bundle missing blob OID '{}' referenced by '{}'",
                entry.oid,
                entry.path
            );
        };
        if payload.len() != entry.size {
            bail!(
                "Git PACK blob size mismatch for '{}': manifest says {}, blob has {}",
                entry.path,
                entry.size,
                payload.len()
            );
        }
        files.insert(entry.path.clone(), payload.to_vec());
    }

    Ok(UnpackedProjectBundle {
        pack_checksum_sha1: bundle.checksum_hex(),
        manifest,
        files,
        object_count,
    })
}

pub(crate) fn collect_dir_files_recursive(
    root: &Path,
    subdir: &Path,
    out: &mut BTreeMap<String, Vec<u8>>,
) -> Result<()> {
    if !subdir.exists() {
        return Ok(());
    }
    let mut entries: Vec<_> = std::fs::read_dir(subdir)?.filter_map(|e| e.ok()).collect();
    entries.sort_by_key(|e| e.file_name());

    for entry in entries {
        let path = entry.path();
        if path.is_dir() {
            collect_dir_files_recursive(root, &path, out)?;
        } else if path.is_file() {
            let rel = path
                .strip_prefix(root)
                .with_context(|| format!("Failed to strip prefix for {}", path.display()))?;
            let rel_str = rel
                .components()
                .map(|c| c.as_os_str().to_string_lossy().into_owned())
                .collect::<Vec<_>>()
                .join("/");
            validate_pack_rel_path(&rel_str)?;
            out.insert(rel_str, std::fs::read(&path)?);
        }
    }
    Ok(())
}

pub(crate) fn validate_pack_rel_path(rel_path: &str) -> Result<()> {
    if rel_path.is_empty()
        || rel_path.starts_with('/')
        || rel_path.starts_with('\\')
        || rel_path.contains('\0')
        || rel_path.contains('\\')
        || rel_path
            .split('/')
            .any(|seg| seg.is_empty() || seg == "." || seg == "..")
    {
        bail!("Unsafe relative path in Git PACK bundle: '{rel_path}'");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ProjectWorkspace;
    use std::fs;

    fn unique_temp_dir(prefix: &str) -> std::path::PathBuf {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir = std::env::temp_dir().join(format!(
            "viva-gitpack-{prefix}-{}-{nanos}",
            std::process::id()
        ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn test_fips_180_4_sha1_vectors_and_git_blob_oid() {
        assert_eq!(sha1_hex(b""), "da39a3ee5e6b4b0d3255bfef95601890afd80709");
        assert_eq!(sha1_hex(b"abc"), "a9993e364706816aba3e25717850c26c9cd0d89d");
        assert_eq!(
            sha1_hex(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
            "84983e441c3bd26ebaae4aa1f95129e5e54670f1"
        );
        // Verify incremental chunked update produces identical digest.
        let mut h = Sha1Hasher::new();
        h.update(b"abcdbcdecdefdefg");
        h.update(b"efghfghighijhijkijkljklmklmnlmnomnopnopq");
        assert_eq!(
            hex::encode(h.finalize()),
            "84983e441c3bd26ebaae4aa1f95129e5e54670f1"
        );

        // Exact `git hash-object` OID for blob "hello\n".
        assert_eq!(
            hex::encode(git_object_id(GitObjectType::Blob, b"hello\n")),
            "ce013625030ba8dba906f756967f9e9ca394464a"
        );
    }

    #[test]
    fn test_git_pack_v2_binary_roundtrip_and_sha1_tamper_detection() {
        let large_blob = vec![b'V'; 70_000];
        let objects = vec![
            GitPackObject::blob(b"".to_vec()),
            GitPackObject::blob(b"short".to_vec()),
            GitPackObject::blob(
                b"Timeline-as-HTML Protocol v2 payload with varint size > 16".to_vec(),
            ),
            GitPackObject::blob(large_blob.clone()),
        ];

        let pack = write_git_pack(&objects).expect("pack write failed");
        assert_eq!(&pack[0..4], b"PACK");
        assert_eq!(u32::from_be_bytes([pack[4], pack[5], pack[6], pack[7]]), 2);
        assert_eq!(
            u32::from_be_bytes([pack[8], pack[9], pack[10], pack[11]]),
            4
        );
        // First object header: OBJ_BLOB (3) with size 0 -> (3 << 4) | 0 = 0x30.
        assert_eq!(pack[12], 0x30);

        // Verify trailing 20-byte SHA-1 matches exact pack prefix.
        let expected_sha1 = sha1_digest(&pack[..pack.len() - 20]);
        assert_eq!(&pack[pack.len() - 20..], &expected_sha1);

        let decoded = read_git_pack(&pack).expect("pack read failed");
        assert_eq!(decoded.version, 2);
        assert_eq!(decoded.checksum, expected_sha1);
        assert_eq!(decoded.objects, objects);

        // Flip 1 bit in compressed payload -> MUST fail SHA-1 verification!
        let mut tampered_payload = pack.clone();
        tampered_payload[20] ^= 0x01;
        let err = read_git_pack(&tampered_payload).unwrap_err().to_string();
        assert!(err.contains("checksum mismatch"), "Unexpected error: {err}");

        // Flip 1 bit in trailer -> MUST fail SHA-1 verification!
        let mut tampered_trailer = pack.clone();
        let last = tampered_trailer.len() - 1;
        tampered_trailer[last] ^= 0x80;
        let err2 = read_git_pack(&tampered_trailer).unwrap_err().to_string();
        assert!(
            err2.contains("checksum mismatch"),
            "Unexpected error: {err2}"
        );

        // Reject unsafe path traversal during pack.
        let mut evil = BTreeMap::new();
        evil.insert("../escape.html".to_string(), b"nope".to_vec());
        assert!(pack_project_files(&evil, "evil").is_err());
    }

    #[test]
    fn test_workspace_git_pack_export_import_roundtrip() {
        let src_dir = unique_temp_dir("src-ws");
        let dst_dir = unique_temp_dir("dst-ws");

        let ws_src = ProjectWorkspace::init_or_open(&src_dir, "Pack Roundtrip Project").unwrap();
        // Add a component manifest + duplicate content file to test blob deduplication.
        let comp_dir = src_dir.join("source/components/hero");
        fs::create_dir_all(&comp_dir).unwrap();
        fs::write(
            comp_dir.join("manifest.json"),
            r#"{"id":"hero","version":1}"#,
        )
        .unwrap();
        fs::write(
            comp_dir.join("manifest-copy.json"),
            r#"{"id":"hero","version":1}"#,
        )
        .unwrap();

        let pack_file = src_dir.join("snapshot.pack");
        let summary = ws_src
            .export_git_pack_file(&pack_file, "Snapshot v1")
            .unwrap();
        assert_eq!(summary.pack_checksum_sha1.len(), 40);
        // 4 files (flova.html, landscape-main.html, manifest.json, manifest-copy.json)
        // Deduplicated to 3 unique content blobs + 1 manifest index blob = 4 Git objects.
        assert_eq!(summary.file_count, 4);
        assert_eq!(summary.object_count, 4);

        let ws_dst = ProjectWorkspace {
            root: dst_dir.clone(),
        };
        let import_report = ws_dst.import_git_pack_file(&pack_file).unwrap();
        assert_eq!(import_report.pack_checksum_sha1, summary.pack_checksum_sha1);
        assert_eq!(import_report.message, "Snapshot v1");
        assert_eq!(import_report.restored_files.len(), 4);

        // Verify byte-for-byte identity of restored timeline & manifest.
        let orig_tl =
            fs::read_to_string(src_dir.join("source/timelines/landscape-main.html")).unwrap();
        let restored_tl =
            fs::read_to_string(dst_dir.join("source/timelines/landscape-main.html")).unwrap();
        assert_eq!(orig_tl, restored_tl);

        let restored_doc = ws_dst.load_active_timeline().unwrap();
        assert_eq!(restored_doc.title, "Pack Roundtrip Project");

        let _ = fs::remove_dir_all(&src_dir);
        let _ = fs::remove_dir_all(&dst_dir);
    }

    #[test]
    fn test_export_git_pack_is_byte_deterministic_across_seconds() {
        let dir = unique_temp_dir("deterministic");
        let ws = ProjectWorkspace::init_or_open(&dir, "Deterministic Pack Project").unwrap();

        let pack_first = ws.export_git_pack("Release checkpoint").unwrap();
        std::thread::sleep(std::time::Duration::from_millis(1100));
        let pack_second = ws.export_git_pack("Release checkpoint").unwrap();

        assert_eq!(
            pack_first, pack_second,
            "Consecutive export_git_pack calls on unchanged source/ must be byte-identical"
        );

        let unpacked = unpack_project_files(&pack_first).unwrap();
        assert_eq!(unpacked.manifest.timestamp_unix, 0);
        assert!(unpacked.object_count >= 2);

        // Explicit timestamp variant still embeds custom unix timestamp when requested.
        let mut files = BTreeMap::new();
        files.insert("source/a.txt".to_string(), b"hello".to_vec());
        let stamped = pack_project_files_with_timestamp(&files, "custom", 1_700_000_000).unwrap();
        let unpacked_stamped = unpack_project_files(&stamped).unwrap();
        assert_eq!(unpacked_stamped.manifest.timestamp_unix, 1_700_000_000);
        assert_eq!(unpacked_stamped.object_count, 2);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_export_git_pack_roundtrips_design_md_when_present() {
        let src_dir = unique_temp_dir("src-design-pack");
        let dst_dir = unique_temp_dir("dst-design-pack");

        let ws_src = ProjectWorkspace::init_or_open(&src_dir, "Blueprint Pack Project").unwrap();
        let blueprint =
            "# 剪辑设计蓝图 — Blueprint Pack Project\n\n## 2. 硬性创作约束\n- 禁止花哨转场\n";
        crate::write_design_doc_atomic(&src_dir, blueprint).unwrap();

        let pack = ws_src.export_git_pack("Include DESIGN.md").unwrap();
        let ws_dst = ProjectWorkspace {
            root: dst_dir.clone(),
        };
        let report = ws_dst.import_git_pack(&pack).unwrap();
        assert!(
            report.restored_files.iter().any(|p| p == "DESIGN.md"),
            "expected DESIGN.md in restored pack files: {:?}",
            report.restored_files
        );
        assert_eq!(
            fs::read_to_string(dst_dir.join("DESIGN.md")).unwrap(),
            blueprint
        );

        let _ = fs::remove_dir_all(&src_dir);
        let _ = fs::remove_dir_all(&dst_dir);
    }
}
